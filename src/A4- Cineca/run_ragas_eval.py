#!/usr/bin/env python3
"""Build and optionally run Ragas evaluations for A4 RAG outputs.

The script is intentionally separate from training: it reads generated JSONL
files, reconstructs the retrieved contexts from the official dataset, and saves
Ragas-ready datasets plus aggregate metric outputs.
"""

import argparse
import json
import os
import re
from pathlib import Path

import torch
from datasets import Dataset, load_from_disk


GROUP_NAME = "Better_Than_C-3PO"
DEFAULT_RUNS = {
    "qwen3_1_7b_prefinetune": "output/json/Better_Than_C-3PO-all-test-qwen3-1.7b-prefinetune-rag.jsonl",
    "qwen3_1_7b_finetuned": "output/json/Better_Than_C-3PO-all-test-qwen3-1.7b-finetuned.jsonl",
}


def get_ground_truth_string(row):
    short_answer = row.get("short_answer")
    if isinstance(short_answer, list):
        return short_answer[0] if short_answer else row.get("answer", "")
    return short_answer or row.get("answer", "")


def read_jsonl(path):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def parse_contexts_from_prompt(prompt):
    if not prompt:
        return []
    match = re.search(r"Information:\s*(.*?)\n\s*Question:", prompt, flags=re.DOTALL)
    if not match:
        return []
    block = match.group(1).strip()
    parts = re.split(r"\n\s*\d+\.\s+", "\n" + block)
    return [part.strip() for part in parts if part.strip()]


def contexts_from_indices(dataset_row, retrieved_indices):
    contexts = []
    candidates = list(dataset_row["candidate_chunks"])
    for idx in retrieved_indices or []:
        try:
            idx = int(idx)
        except (TypeError, ValueError):
            continue
        if idx < 0 or idx >= len(candidates):
            raise ValueError(
                f"Invalid retrieved index {idx} for query_id={dataset_row['query_id']}"
            )
        contexts.append(candidates[idx])
    return contexts


def build_ragas_records(dataset, predictions_path, split_name, limit=None):
    by_qid = {str(row["query_id"]): row for row in dataset[split_name]}
    records = []

    for pred in read_jsonl(predictions_path):
        qid = str(pred["query_id"])
        if qid not in by_qid:
            raise ValueError(f"query_id={qid} from {predictions_path} not found in {split_name}")

        dataset_row = by_qid[qid]
        contexts = contexts_from_indices(dataset_row, pred.get("retrieved_chunks"))
        if not contexts:
            contexts = parse_contexts_from_prompt(pred.get("augmented_prompt", ""))
        if not contexts:
            raise ValueError(f"Could not recover contexts for query_id={qid}")

        ground_truth = get_ground_truth_string(dataset_row)
        answer = str(pred.get("generated_answer", "")).strip()
        question = str(dataset_row["query"])

        # Keep both old and newer Ragas naming conventions where useful.
        records.append(
            {
                "query_id": qid,
                "question": question,
                "answer": answer,
                "ground_truth": ground_truth,
                "reference": ground_truth,
                "contexts": contexts,
                "retrieved_contexts": contexts,
            }
        )
        if limit and len(records) >= limit:
            break

    return records


def metric_from_ragas(name):
    import ragas.metrics as ragas_metrics

    candidates = {
        "faithfulness": ["faithfulness", "Faithfulness"],
        "response_relevancy": ["answer_relevancy", "response_relevancy", "ResponseRelevancy"],
        "context_precision": ["context_precision", "ContextPrecision"],
        "context_recall": ["context_recall", "ContextRecall"],
        "noise_sensitivity": ["noise_sensitivity", "NoiseSensitivity"],
        "factual_correctness": ["factual_correctness", "FactualCorrectness"],
        "semantic_similarity": ["answer_similarity", "semantic_similarity", "SemanticSimilarity"],
        "exact_match": ["exact_match", "ExactMatch"],
    }
    if name not in candidates:
        raise ValueError(f"Unknown metric '{name}'. Known: {', '.join(sorted(candidates))}")

    for attr in candidates[name]:
        metric = getattr(ragas_metrics, attr, None)
        if metric is None:
            continue
        return metric() if isinstance(metric, type) else metric

    raise ImportError(
        f"Metric '{name}' is not available in this installed Ragas version. "
        "Run `python -c \"import ragas, ragas.metrics as m; print(ragas.__version__); print(dir(m))\"`."
    )


def build_local_ragas_llm(model_name, device, batch_size):
    from langchain_huggingface import HuggingFacePipeline
    from ragas.llms import LangchainLLMWrapper
    from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline

    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    tokenizer = AutoTokenizer.from_pretrained(model_name, padding_side="left")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.bfloat16 if device == "cuda" else torch.float32,
        device_map="auto" if device == "cuda" else None,
        attn_implementation="sdpa",
    )
    if device != "cuda":
        model.to(device)

    text_generation = pipeline(
        "text-generation",
        model=model,
        tokenizer=tokenizer,
        max_new_tokens=256,
        do_sample=False,
        return_full_text=False,
    )
    return LangchainLLMWrapper(HuggingFacePipeline(pipeline=text_generation, batch_size=batch_size))


def build_local_ragas_embeddings(model_name, device):
    from langchain_huggingface import HuggingFaceEmbeddings
    from ragas.embeddings import LangchainEmbeddingsWrapper

    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    embeddings = HuggingFaceEmbeddings(
        model_name=model_name,
        model_kwargs={"device": device},
        encode_kwargs={"normalize_embeddings": True},
    )
    return LangchainEmbeddingsWrapper(embeddings)


def save_records(records, output_path):
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(f"[*] Saved Ragas dataset: {output_path} ({len(records)} rows)")


def save_result(result, output_path):
    output_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        data = result.to_pandas().to_dict(orient="records")
    except Exception:
        try:
            data = dict(result)
        except Exception:
            data = {"result": str(result)}

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    print(f"[*] Saved Ragas result: {output_path}")


def parse_run_arg(value):
    if "=" not in value:
        raise argparse.ArgumentTypeError("Use NAME=PATH for --run")
    name, path = value.split("=", 1)
    if not name.strip() or not path.strip():
        raise argparse.ArgumentTypeError("Use NAME=PATH for --run")
    return name.strip(), path.strip()


def main():
    root_dir = Path(__file__).resolve().parents[1]

    parser = argparse.ArgumentParser(description="Prepare/run Ragas evals for generated RAG JSONL outputs.")
    parser.add_argument("--dataset", default=str(root_dir / "data" / "hw2_dataset"))
    parser.add_argument("--split", default="test", choices=["test", "dev", "train"])
    parser.add_argument("--run", action="append", type=parse_run_arg, help="Run as NAME=PATH. Can be repeated.")
    parser.add_argument("--limit", type=int, default=None, help="Evaluate only the first N predictions.")
    parser.add_argument("--prepare-only", action="store_true", help="Only write Ragas-ready JSONL datasets.")
    parser.add_argument("--output-dir", default=str(root_dir / "output" / "results" / "ragas"))
    parser.add_argument(
        "--metrics",
        default="faithfulness,response_relevancy,context_precision,context_recall",
        help=(
            "Comma-separated Ragas metric names. Default matches the homework "
            "RAG tuple metrics: faithfulness, answer relevance, context precision, context recall."
        ),
    )
    parser.add_argument("--judge-model", default=None, help="Local HF model for LLM-based Ragas metrics.")
    parser.add_argument("--embedding-model", default=None, help="Local HF embedding model for embedding metrics.")
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu", "mps"])
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--raise-exceptions", action="store_true")
    args = parser.parse_args()

    dataset = load_from_disk(args.dataset)
    output_dir = Path(args.output_dir)

    runs = dict(args.run or [])
    if not runs:
        runs = {name: str(root_dir / rel_path) for name, rel_path in DEFAULT_RUNS.items()}

    prepared = {}
    for run_name, predictions_path in runs.items():
        predictions_path = Path(predictions_path)
        if not predictions_path.exists():
            raise SystemExit(f"[!] Missing predictions for {run_name}: {predictions_path}")
        records = build_ragas_records(dataset, predictions_path, args.split, limit=args.limit)
        dataset_path = output_dir / f"{run_name}_{args.split}_ragas_dataset.jsonl"
        save_records(records, dataset_path)
        prepared[run_name] = records

    if args.prepare_only:
        print("[*] prepare-only mode: skipping ragas.evaluate().")
        return

    try:
        from ragas import evaluate
    except ImportError as exc:
        raise SystemExit(
            "[!] Ragas is not installed in this environment.\n"
            "Install it before evaluation, for example:\n"
            "  pip install ragas langchain-huggingface sentence-transformers\n"
            "Then rerun this script, or use --prepare-only for dataset export."
        ) from exc

    metric_names = [m.strip() for m in args.metrics.split(",") if m.strip()]
    metrics = [metric_from_ragas(name) for name in metric_names]
    print(f"[*] Ragas metrics: {', '.join(metric_names)}")

    ragas_llm = (
        build_local_ragas_llm(args.judge_model, args.device, args.batch_size)
        if args.judge_model
        else None
    )
    ragas_embeddings = (
        build_local_ragas_embeddings(args.embedding_model, args.device)
        if args.embedding_model
        else None
    )

    for run_name, records in prepared.items():
        hf_dataset = Dataset.from_list(records)
        print(f"[*] Running Ragas for {run_name} ({len(records)} rows)...")
        result = evaluate(
            hf_dataset,
            metrics=metrics,
            llm=ragas_llm,
            embeddings=ragas_embeddings,
            batch_size=args.batch_size,
            show_progress=True,
            raise_exceptions=args.raise_exceptions,
        )
        save_result(result, output_dir / f"{run_name}_{args.split}_ragas_results.json")


if __name__ == "__main__":
    main()

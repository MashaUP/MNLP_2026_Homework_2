#!/usr/bin/env python3
"""
ragas_evaluation.py - Alternative evaluation with RAGAS (requirement A2) for HW2 RAG outputs.

Pipeline:
  1. Load the HW2 dataset (query, short_answer as ground truth, candidate_chunks).
  2. Build RAGAS records (question / answer / contexts / reference) from prediction JSONLs.
  3. Configure an OPEN-WEIGHT judge LLM + embeddings (commercial models are not allowed).
  4. Run ragas.evaluate and save per-row + aggregate scores.

Contexts are rebuilt from retrieved_chunks indices over candidate_chunks. If the prompt
carries a 'Wikidata: ...' line (A3 enrichment), it is appended as an extra context, since
that text is not in candidate_chunks. Reference = short_answer.

Config values below are local defaults; each is overridable via a RAGAS_* env var so the
SLURM script can drive the run (same style as the other project scripts).

Local:  python ragas_evaluation.py
SLURM:  RAGAS_* are exported by the .slurm.sh wrapper
"""

import json
import os
import re
from pathlib import Path


def _env(name, default):
    value = os.environ.get(name)
    return value if value not in (None, "") else default


# ---------------- config (defaults, overridable via RAGAS_* env) ----------------
PROJECT_DIR = Path(_env("PROJECT_DIR", Path(__file__).resolve().parent))
DATASET_PATH = Path(_env("RAGAS_DATASET_PATH", PROJECT_DIR / "data" / "hw2_dataset"))
JSON_DIR = Path(_env("RAGAS_JSON_DIR", PROJECT_DIR / "output" / "json"))
OUT_DIR = Path(_env("RAGAS_OUTPUT_DIR", PROJECT_DIR / "output" / "results" / "ragas"))
SPLIT = _env("RAGAS_SPLIT", "test")
GROUP = _env("RAGAS_GROUP", "Better_Than_C-3PO")

# Names match the actual files on disk (see the notebook's output/json scan).
# A4 RAGAS is already computed in main.ipynb; the four A4 entries are kept here so the
# same script can re-run them if needed, but the new value is RAGAS for B1/A1/A3.
DEFAULT_RUNS = {
    "qwen06b_rag":              JSON_DIR / f"{GROUP}-all-test-qwen-rag.jsonl",
    "smollm2_rag":              JSON_DIR / f"{GROUP}-all-test-smollm2-rag.jsonl",
    "smollm2_fewshot":          JSON_DIR / f"{GROUP}-all-test-smollm2-fewshot.jsonl",
    "smollm2_wikidata":         JSON_DIR / f"{GROUP}-all-test-smollm2-wikidata.jsonl",
    "qwen17b_prefinetune":      JSON_DIR / f"{GROUP}-all-test-qwen3-1.7b-prefinetune-rag.jsonl",
    "qwen17b_ft_gold_answer":   JSON_DIR / f"{GROUP}-all-test-qwen3-1.7b-gold-answer.jsonl",
    "qwen17b_ft_gold_thinking": JSON_DIR / f"{GROUP}-all-test-qwen3-1.7b-gold-thinking.jsonl",
    "qwen17b_ft_teacher_only":  JSON_DIR / f"{GROUP}-all-test-qwen3-1.7b-qwen3-1.7b-teacher-only.jsonl",
}


def _parse_runs_env(value):
    runs = {}
    for item in value.split(","):
        item = item.strip()
        if not item:
            continue
        if "=" not in item:
            raise ValueError(f"Malformed RAGAS_RUNS near '{item}': use name=path")
        name, path = item.split("=", 1)
        runs[name.strip()] = Path(path.strip())
    return runs


_runs_env = os.environ.get("RAGAS_RUNS", "").strip()
RUNS = _parse_runs_env(_runs_env) if _runs_env else DEFAULT_RUNS

# Default subset: the 200 judge-subset ids (lets RAGAS scores align item-by-item with
# llm_judge_a / annotators). Set RAGAS_SUBSET_FILE=none to evaluate the whole split.
_subset_env = _env("RAGAS_SUBSET_FILE", str(JSON_DIR / f"{GROUP}-judge-subset-qwen3-rag.jsonl"))
SUBSET_FILE = None if _subset_env.lower() in ("", "none") else Path(_subset_env)

METRICS = [m.strip() for m in _env(
    "RAGAS_METRICS", "faithfulness,response_relevancy,context_precision").split(",") if m.strip()]

# Open-weight judge + embeddings (no commercial models, per the assignment).
JUDGE_MODEL = _env("RAGAS_JUDGE_MODEL", "Qwen/Qwen2.5-7B-Instruct")
EMBEDDING_MODEL = _env("RAGAS_EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
DEVICE = _env("RAGAS_DEVICE", "auto")          # "cuda" / "cpu" / "auto"
JUDGE_BATCH = int(_env("RAGAS_BATCH_SIZE", "8"))
LIMIT = int(_env("RAGAS_LIMIT", "0"))          # 0 = no limit; >0 = smoke test (first N per run)
RAISE_EXCEPTIONS = _env("RAGAS_RAISE_EXCEPTIONS", "0") == "1"


# ---------------- record building (no heavy deps) ----------------

def read_jsonl(path):
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_subset_ids(path):
    if not path:
        return None
    return {str(json.loads(line)["query_id"]) for line in open(path, encoding="utf-8") if line.strip()}


def ground_truth_for(row):
    sa = row.get("short_answer")
    if isinstance(sa, list):
        return sa[0] if sa else row.get("answer", "")
    return sa or row.get("answer", "")


def contexts_from_indices(row, retrieved_indices):
    candidates = list(row["candidate_chunks"])
    out = []
    for idx in retrieved_indices or []:
        try:
            idx = int(idx)
        except (TypeError, ValueError):
            continue
        if 0 <= idx < len(candidates):
            out.append(candidates[idx])
        else:
            raise ValueError(f"Out-of-range chunk index {idx} for query_id={row['query_id']}")
    return out


def wikidata_line(prompt):
    if not prompt:
        return None
    m = re.search(r"^Wikidata:.*$", prompt, flags=re.MULTILINE)
    return m.group(0).strip() if m else None


def build_records(dataset, predictions_path, split_name, subset_ids=None, limit=0):
    by_qid = {str(row["query_id"]): row for row in dataset[split_name]}
    records = []
    for pred in read_jsonl(predictions_path):
        qid = str(pred["query_id"])
        if subset_ids is not None and qid not in subset_ids:
            continue
        if qid not in by_qid:
            raise ValueError(f"query_id={qid} from {predictions_path} not found in split '{split_name}'")
        row = by_qid[qid]

        contexts = contexts_from_indices(row, pred.get("retrieved_chunks"))
        wd = wikidata_line(pred.get("augmented_prompt", ""))
        if wd:
            contexts = contexts + [wd]  # A3 extra context
        if not contexts:
            raise ValueError(f"No contexts recovered for query_id={qid}")

        gt = ground_truth_for(row)
        answer = str(pred.get("generated_answer", "")).strip()
        question = str(row["query"])
        records.append({
            "query_id": qid,
            "question": question,
            "answer": answer,
            "contexts": contexts,
            "reference": gt,
            # aliases for RAGAS version compatibility
            "user_input": question,
            "response": answer,
            "retrieved_contexts": contexts,
            "ground_truth": gt,
        })
        if limit and len(records) >= limit:
            break
    return records


# ---------------- judge / embeddings (lazy heavy imports) ----------------

def resolve_device(device):
    if device != "auto":
        return device
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"


def build_judge(model_name, device, batch_size):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
    from langchain_huggingface import HuggingFacePipeline
    from ragas.llms import LangchainLLMWrapper

    device = resolve_device(device)
    tok = AutoTokenizer.from_pretrained(model_name, padding_side="left")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.bfloat16 if device == "cuda" else torch.float32,
        device_map="auto" if device == "cuda" else None,
        attn_implementation="sdpa",
    )
    if device != "cuda":
        model.to(device)
    # Some faithfulness prompts contain several NLI statements. A 256-token
    # cap can truncate the final JSON object mid-statement and make the RAGAS
    # Pydantic parser fail, so reserve enough room for a complete response.
    gen = pipeline("text-generation", model=model, tokenizer=tok,
                   max_new_tokens=512, do_sample=False, return_full_text=False)
    return LangchainLLMWrapper(HuggingFacePipeline(pipeline=gen, batch_size=batch_size))


def build_embeddings(model_name, device):
    from langchain_huggingface import HuggingFaceEmbeddings
    from ragas.embeddings import LangchainEmbeddingsWrapper

    device = resolve_device(device)
    emb = HuggingFaceEmbeddings(
        model_name=model_name,
        model_kwargs={"device": device},
        encode_kwargs={"normalize_embeddings": True},
    )
    return LangchainEmbeddingsWrapper(emb)


def resolve_metrics(names):
    import ragas.metrics as M
    aliases = {
        "faithfulness": ["faithfulness", "Faithfulness"],
        "response_relevancy": ["answer_relevancy", "response_relevancy", "ResponseRelevancy"],
        "context_precision": ["context_precision", "ContextPrecision",
                              "LLMContextPrecisionWithoutReference"],
        "context_recall": ["context_recall", "ContextRecall"],
        "semantic_similarity": ["answer_similarity", "semantic_similarity", "SemanticSimilarity"],
    }
    resolved = []
    for name in names:
        for attr in aliases.get(name, [name]):
            metric = getattr(M, attr, None)
            if metric is not None:
                resolved.append(metric() if isinstance(metric, type) else metric)
                break
        else:
            raise ImportError(f"Metric '{name}' is not available in this RAGAS version.")
    return resolved


# ---------------- saving ----------------

def save_results(run_name, result, out_dir, split):
    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        df = result.to_pandas()
        per_row = out_dir / f"{run_name}_{split}_ragas_per_row.csv"
        df.to_csv(per_row, index=False)
        agg = {c: float(df[c].mean()) for c in df.columns
               if df[c].dtype.kind in "fi" and c not in ("query_id",)}
    except Exception:
        agg = dict(result) if hasattr(result, "__iter__") else {"result": str(result)}
    agg_path = out_dir / f"{run_name}_{split}_ragas_results.json"
    with open(agg_path, "w", encoding="utf-8") as f:
        json.dump(agg, f, indent=2, ensure_ascii=False)
    print(f"[*] {run_name}: saved aggregate {agg_path}  ->  {agg}")


# ---------------- main ----------------

def main():
    from datasets import load_from_disk, Dataset
    from ragas import evaluate

    print(f"[*] PROJECT_DIR = {PROJECT_DIR}")
    print(f"[*] dataset = {DATASET_PATH} | split = {SPLIT} | output = {OUT_DIR}")
    dataset = load_from_disk(str(DATASET_PATH))
    subset_ids = load_subset_ids(SUBSET_FILE)
    if subset_ids:
        print(f"[*] Restricting evaluation to {len(subset_ids)} query_ids ({SUBSET_FILE.name})")
    if LIMIT:
        print(f"[*] SMOKE TEST: at most {LIMIT} records per run")

    # Build all records first so missing files / data errors surface before the judge loads.
    prepared = {}
    for run_name, path in RUNS.items():
        path = Path(path)
        if not path.exists():
            print(f"[!] skipping {run_name}: missing file {path}")
            continue
        records = build_records(dataset, path, SPLIT, subset_ids=subset_ids, limit=LIMIT)
        print(f"[*] {run_name}: {len(records)} records ready")
        prepared[run_name] = records

    if not prepared:
        raise SystemExit("[!] No valid runs. Check the paths in RUNS / RAGAS_RUNS.")

    judge = build_judge(JUDGE_MODEL, DEVICE, JUDGE_BATCH)
    embeddings = build_embeddings(EMBEDDING_MODEL, DEVICE)
    metrics = resolve_metrics(METRICS)
    print(f"[*] Metrics: {METRICS} | judge: {JUDGE_MODEL} | embeddings: {EMBEDDING_MODEL}")

    for run_name, records in prepared.items():
        print(f"[*] Running RAGAS on {run_name} ({len(records)} records)...")
        result = evaluate(
            Dataset.from_list(records),
            metrics=metrics,
            llm=judge,
            embeddings=embeddings,
            batch_size=JUDGE_BATCH,
            show_progress=True,
            raise_exceptions=RAISE_EXCEPTIONS,
        )
        save_results(run_name, result, OUT_DIR, SPLIT)

    print("[*] DONE.")


if __name__ == "__main__":
    main()

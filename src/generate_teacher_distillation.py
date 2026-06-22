#!/usr/bin/env python3
"""Generate teacher answers for distillation with a large local model.

The output is JSONL and is intentionally not consumed by the trainer yet. This
lets us inspect/filter DeepSeek teacher labels before mixing them with the
official short answers.
"""

import argparse
import json
import os
import random
import re
from pathlib import Path

from datasets import load_from_disk
from tqdm import tqdm
import torch
from transformers import AutoTokenizer


GROUP_NAME = "Better_Than_C-3PO"
DEFAULT_TEACHER_MODEL = "cyankiwi/Qwen3.5-397B-A17B-AWQ-4bit"
NO_ANSWER_TARGET = "Not present in the provided documents."


def patch_tokenizer_compatibility():
    """Patch newer HF tokenizers for older vLLM tokenizer helpers."""
    from transformers import PreTrainedTokenizerBase

    if not hasattr(PreTrainedTokenizerBase, "all_special_tokens_extended"):
        PreTrainedTokenizerBase.all_special_tokens_extended = property(
            lambda self: self.all_special_tokens
        )


def read_rankings(path):
    rankings = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            data = json.loads(line)
            if "query_id" in data:
                rankings[str(data["query_id"])] = (
                    data.get("retrieved_chunks")
                    or data.get("ranked_indices")
                    or data.get("indices")
                    or []
                )
            else:
                for qid, indices in data.items():
                    rankings[str(qid)] = indices
    return rankings


def get_ground_truth_string(row):
    short_answer = row.get("short_answer")
    if isinstance(short_answer, list):
        return short_answer[0] if short_answer else row.get("answer", "")
    return short_answer or row.get("answer", "")


def normalize_answer(text):
    import string

    text = str(text).lower()
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    text = "".join(ch for ch in text if ch not in set(string.punctuation))
    return " ".join(text.split())


def edge_reorder(items):
    items = list(items)
    if len(items) < 3:
        return items
    return [items[0], items[2], items[1]] + items[3:]


def chunks_from_retriever_indices(candidates, ranked_indices, gold_chunk, gold_idx=None):
    chunks = []
    seen = {gold_chunk}
    for idx in ranked_indices:
        try:
            idx = int(idx)
        except (TypeError, ValueError):
            continue
        if idx < 0 or idx >= len(candidates):
            continue
        if gold_idx is not None and idx == gold_idx:
            continue
        chunk = candidates[idx]
        if chunk in seen:
            continue
        chunks.append(chunk)
        seen.add(chunk)
    return chunks


def build_teacher_prompt(query, chunks, answer_is_present=True):
    chunks = list(chunks) + [""] * (3 - len(chunks))
    presence_rule = (
        "- The answer is present in the information. Reasoning must show a short grounded path from the relevant document evidence to the answer. Answer must be conversational, contain the exact answer, and add one useful detail."
        if answer_is_present
        else f"- The answer is not present in the information. Reasoning must state that the retrieved documents do not support an answer. Answer must be exactly: {NO_ANSWER_TARGET}"
    )
    return """Read the information below and answer the question.

Rules:
- Return exactly two lines, and no other text:
Reasoning: <2 or 3 short grounded steps that connect the documents to the answer>
Answer: <one conversational sentence containing the exact answer>
- For present answers, Answer must be 10 to 28 words.
- Reasoning must be concise and based only on the provided documents.
- Do not restate the question.
- Do not repeat the answer or the same fact.
- Include only information supported by the provided documents.
- Do not output <think> tags.
{presence_rule}

Information:
1. {chunk_1}
2. {chunk_2}
3. {chunk_3}

Question: {query}
Output:""".format(
        presence_rule=presence_rule,
        chunk_1=chunks[0],
        chunk_2=chunks[1],
        chunk_3=chunks[2],
        query=query,
    )


def strip_teacher_markup(text):
    text = str(text).strip()
    if "</think>" in text.lower():
        text = re.split(r"</think>", text, maxsplit=1, flags=re.IGNORECASE)[-1].strip()
    elif text.lower().startswith("<think"):
        return ""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE).strip()
    text = re.sub(r"</?think>", "", text, flags=re.IGNORECASE).strip()
    text = re.sub(r"^assistant\s*", "", text, flags=re.IGNORECASE).strip()
    return text


def clean_text_field(text):
    text = str(text).strip()
    text = re.split(r"(?i)\s+(?:Reasoning|Evidence|Answer)\s*:", text, maxsplit=1)[0].strip()
    text = re.split(r"\n\s*\n", text, maxsplit=1)[0].strip()
    text = re.sub(r"\s*\n\s*", " ", text).strip()
    text = re.sub(r"^(evidence|final answer|answer)\s*:\s*", "", text, flags=re.IGNORECASE).strip()
    text = text.strip()
    if len(text) >= 2 and text[0] == text[-1] and text[0] in {'"', "'"}:
        text = text[1:-1].strip()
    return text


def extract_teacher_field(text, label):
    pattern = rf"(?ims)^\s*{re.escape(label)}\s*:\s*(.*?)(?=^\s*(?:Reasoning|Evidence|Answer)\s*:|\Z)"
    match = re.search(pattern, text)
    if not match:
        return ""
    return clean_text_field(match.group(1))


def parse_teacher_output(text):
    text = strip_teacher_markup(text)
    reasoning = extract_teacher_field(text, "Reasoning") or extract_teacher_field(text, "Evidence")
    answer = extract_teacher_field(text, "Answer")
    if not answer:
        answer = clean_teacher_answer(text)
    if not reasoning:
        reasoning = ""
    return reasoning, answer


def clean_teacher_answer(text):
    text = strip_teacher_markup(text)
    labeled_answer = extract_teacher_field(text, "Answer")
    if labeled_answer:
        return labeled_answer
    text = re.sub(r"^(final answer|answer)\s*:\s*", "", text, flags=re.IGNORECASE).strip()
    text = re.split(r"\n\s*\n", text, maxsplit=1)[0].strip()
    text = re.sub(r"\s*\n\s*", " ", text).strip()
    sentence_match = re.match(r"^(.+?[.!?])(?:\s|$)", text)
    if sentence_match:
        text = sentence_match.group(1).strip()
    return clean_text_field(text)


def has_repeated_ngram(text, n=5):
    words = normalize_answer(text).split()
    if len(words) < n * 2:
        return False
    seen = set()
    for idx in range(len(words) - n + 1):
        ngram = tuple(words[idx : idx + n])
        if ngram in seen:
            return True
        seen.add(ngram)
    return False


def teacher_invalid_reason(raw_answer, clean_answer):
    raw = str(raw_answer).strip()
    clean = str(clean_answer).strip()
    if not clean:
        if raw.lower().startswith("<think"):
            return "incomplete_think_block"
        return "empty_answer"
    if clean.lower().startswith("<think") or "</think>" in clean.lower():
        return "think_tag_in_clean_answer"
    if clean != NO_ANSWER_TARGET and len(clean.split()) > 40:
        return "too_long"
    if clean != NO_ANSWER_TARGET and has_repeated_ngram(clean):
        return "repeated_text"
    return ""


def teacher_answer_contains_gold(teacher_answer, gold_answer):
    teacher_norm = normalize_answer(teacher_answer)
    gold_norm = normalize_answer(gold_answer)
    if not gold_norm:
        return False
    return teacher_norm == gold_norm or gold_norm in teacher_norm


def build_examples(rows, rankings, split_name, include_no_answer_prob, seed, limit, num_shards, shard_index):
    examples = []
    rng_global = random.Random(seed)
    if num_shards < 1:
        raise SystemExit("[!] --num-shards must be >= 1")
    if shard_index < 0 or shard_index >= num_shards:
        raise SystemExit("[!] --shard-index must satisfy 0 <= shard_index < num_shards")

    for row_index, row in enumerate(rows):
        if row_index % num_shards != shard_index:
            continue
        qid = str(row["query_id"])
        gold_answer = get_ground_truth_string(row).strip()
        if not gold_answer:
            continue
        ranked_indices = rankings.get(qid)
        if not ranked_indices:
            raise SystemExit(f"[!] Missing retriever rankings for {split_name} query_id={qid}")

        candidates = list(row["candidate_chunks"])
        gold_chunk = row["answer"]
        gold_idx = row.get("answer_pos")
        negatives = chunks_from_retriever_indices(candidates, ranked_indices, gold_chunk, gold_idx)
        if len(negatives) < 2:
            raise SystemExit(f"[!] Need at least 2 negatives for query_id={qid}; got {len(negatives)}")

        rng = random.Random(f"{seed}:{split_name}:{qid}")
        layouts = [
            [gold_chunk, negatives[0], negatives[1]],
            [negatives[0], negatives[1], gold_chunk],
            [negatives[0], gold_chunk, negatives[1]],
        ]
        chunks = edge_reorder(rng.choice(layouts))
        examples.append(
            {
                "query_id": qid,
                "split": split_name,
                "kind": "gold_context",
                "query": row["query"],
                "contexts": chunks,
                "gold_answer": gold_answer,
                "gold_chunk": gold_chunk,
                "prompt": build_teacher_prompt(row["query"], chunks, answer_is_present=True),
            }
        )

        if len(negatives) >= 3 and rng_global.random() < include_no_answer_prob:
            no_answer_chunks = edge_reorder(negatives[:3])
            examples.append(
                {
                    "query_id": qid,
                    "split": split_name,
                    "kind": "negative_only",
                    "query": row["query"],
                    "contexts": no_answer_chunks,
                    "gold_answer": NO_ANSWER_TARGET,
                    "gold_chunk": "",
                    "prompt": build_teacher_prompt(row["query"], no_answer_chunks, answer_is_present=False),
                }
            )

        if limit and len(examples) >= limit:
            return examples[:limit]

    return examples


def format_prompts(tokenizer, examples):
    prompts = []
    for example in examples:
        messages = [{"role": "user", "content": example["prompt"]}]
        try:
            prompts.append(
                tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                )
            )
        except ValueError:
            prompts.append(example["prompt"])
    return prompts


def generate_with_transformers_bnb(args, prompts):
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig

    if not torch.cuda.is_available():
        raise SystemExit("[!] CUDA is required for 4-bit teacher generation.")

    quantization_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(
        args.teacher_model,
        padding_side="left",
        trust_remote_code=args.trust_remote_code,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.teacher_model,
        quantization_config=quantization_config,
        device_map={"": 0},
        torch_dtype=torch.bfloat16,
        attn_implementation=args.attn_implementation,
        trust_remote_code=args.trust_remote_code,
    )
    model.eval()

    generator_kwargs = {
        "max_new_tokens": args.max_new_tokens,
        "do_sample": args.temperature > 0,
        "pad_token_id": tokenizer.pad_token_id,
        "eos_token_id": tokenizer.eos_token_id,
    }
    if args.temperature > 0:
        generator_kwargs.update({"temperature": args.temperature, "top_p": args.top_p})

    for start in tqdm(range(0, len(prompts), args.batch_size), desc="Generating teacher labels"):
        batch_prompts = prompts[start:start + args.batch_size]
        inputs = tokenizer(
            batch_prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=args.max_model_len,
        ).to(model.device)

        with torch.inference_mode():
            outputs = model.generate(**inputs, **generator_kwargs)

        batch_answers = []
        prompt_len = inputs["input_ids"].shape[1]
        for row_idx, output_ids in enumerate(outputs):
            generated_ids = output_ids[prompt_len:]
            batch_answers.append(tokenizer.decode(generated_ids, skip_special_tokens=True))
        yield batch_answers


def generate_with_transformers_accelerate(args, prompts):
    from transformers import AutoModelForCausalLM

    if not torch.cuda.is_available():
        raise SystemExit("[!] CUDA is required for Transformers+Accelerate teacher generation.")

    try:
        from transformers import modeling_rope_utils

        if "default" not in modeling_rope_utils.ROPE_INIT_FUNCTIONS:
            default_rope_fn = getattr(
                modeling_rope_utils,
                "_compute_default_rope_parameters",
                None,
            )
            if default_rope_fn is None:
                def default_rope_fn(config=None, device=None, seq_len=None, **rope_kwargs):
                    if config is None:
                        base = rope_kwargs["base"]
                        dim = rope_kwargs["dim"]
                    else:
                        base = getattr(config, "rope_theta", 10000.0)
                        partial_rotary_factor = getattr(config, "partial_rotary_factor", 1.0)
                        head_dim = getattr(
                            config,
                            "head_dim",
                            config.hidden_size // config.num_attention_heads,
                        )
                        dim = int(head_dim * partial_rotary_factor)
                    inv_freq = 1.0 / (
                        base
                        ** (
                            torch.arange(0, dim, 2, dtype=torch.int64, device=device).float()
                            / dim
                        )
                    )
                    return inv_freq, 1.0

            modeling_rope_utils.ROPE_INIT_FUNCTIONS["default"] = default_rope_fn

        if not hasattr(torch.nn.Module, "compute_default_rope_parameters"):
            def compute_default_rope_parameters(self, config=None, device=None, seq_len=None, **rope_kwargs):
                rope_config = config or getattr(self, "config", None)
                return modeling_rope_utils.ROPE_INIT_FUNCTIONS["default"](
                    rope_config,
                    device=device,
                    seq_len=seq_len,
                    **rope_kwargs,
                )

            torch.nn.Module.compute_default_rope_parameters = compute_default_rope_parameters
    except Exception as exc:
        print(f"[!] Could not patch Transformers RoPE compatibility: {exc}", flush=True)

    dtype_map = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "auto": "auto",
    }
    tokenizer_kwargs = {
        "padding_side": "left",
        "trust_remote_code": args.trust_remote_code,
        "local_files_only": True,
    }
    try:
        tokenizer = AutoTokenizer.from_pretrained(
            args.teacher_model,
            fix_mistral_regex=True,
            **tokenizer_kwargs,
        )
    except TypeError:
        tokenizer = AutoTokenizer.from_pretrained(args.teacher_model, **tokenizer_kwargs)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model_kwargs = {
        "device_map": args.device_map,
        "torch_dtype": dtype_map[args.dtype],
        "trust_remote_code": args.trust_remote_code,
        "local_files_only": True,
        "low_cpu_mem_usage": True,
    }
    if torch.cuda.device_count() > 0:
        max_memory = {}
        for device_idx in range(torch.cuda.device_count()):
            _, total_bytes = torch.cuda.mem_get_info(device_idx)
            usable_gib = max(1, int((total_bytes / 1024**3) * args.gpu_memory_utilization))
            if args.device_map == "balanced_low_0" and device_idx == 0:
                usable_gib = max(1, min(usable_gib, args.gpu0_memory_gib))
            max_memory[device_idx] = f"{usable_gib}GiB"
        max_memory["cpu"] = args.cpu_memory
        model_kwargs["max_memory"] = max_memory
        print(f"[*] Transformers max_memory={max_memory}", flush=True)
    if args.attn_implementation:
        model_kwargs["attn_implementation"] = args.attn_implementation

    model = AutoModelForCausalLM.from_pretrained(args.teacher_model, **model_kwargs)
    model.eval()

    generator_kwargs = {
        "max_new_tokens": args.max_new_tokens,
        "do_sample": args.temperature > 0,
        "pad_token_id": tokenizer.pad_token_id,
        "eos_token_id": tokenizer.eos_token_id,
    }
    if args.temperature > 0:
        generator_kwargs.update({"temperature": args.temperature, "top_p": args.top_p})

    for start in tqdm(range(0, len(prompts), args.batch_size), desc="Generating teacher labels"):
        batch_prompts = prompts[start:start + args.batch_size]
        inputs = tokenizer(
            batch_prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=args.max_model_len,
        )
        first_device = next(model.parameters()).device
        inputs = {key: value.to(first_device) for key, value in inputs.items()}

        with torch.inference_mode():
            outputs = model.generate(**inputs, **generator_kwargs)

        prompt_len = inputs["input_ids"].shape[1]
        yield [
            tokenizer.decode(output_ids[prompt_len:], skip_special_tokens=True)
            for output_ids in outputs
        ]


def generate_with_vllm(args, prompts):
    patch_tokenizer_compatibility()
    from vllm import LLM, SamplingParams

    sampling_params = SamplingParams(
        temperature=args.temperature,
        top_p=args.top_p,
        max_tokens=args.max_new_tokens,
        seed=args.seed,
    )
    llm = LLM(
        model=args.teacher_model,
        dtype=args.dtype,
        quantization=None if args.quantization == "auto" else args.quantization,
        tensor_parallel_size=args.tensor_parallel_size,
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_memory_utilization,
        trust_remote_code=args.trust_remote_code,
    )

    for start in tqdm(range(0, len(prompts), args.batch_size), desc="Generating teacher labels"):
        batch_prompts = prompts[start:start + args.batch_size]
        outputs = llm.generate(batch_prompts, sampling_params=sampling_params, use_tqdm=False)
        yield [output.outputs[0].text if output.outputs else "" for output in outputs]


def main():
    root_dir = Path(__file__).resolve().parents[1]

    parser = argparse.ArgumentParser(description="Generate DeepSeek teacher JSONL labels for distillation.")
    parser.add_argument("--dataset", default=str(root_dir / "data" / "hw2_dataset"))
    parser.add_argument("--split", default="train", choices=["train", "dev"])
    parser.add_argument("--rankings", default=str(root_dir / "output" / "json" / f"{GROUP_NAME}-train-all-MiniLM-L6-v2-mnrl.jsonl"))
    parser.add_argument("--teacher-model", default=DEFAULT_TEACHER_MODEL)
    parser.add_argument("--output", default=str(root_dir / "output" / "json" / f"{GROUP_NAME}-train-qwen3.5-397b-a17b-awq-teacher-final.jsonl"))
    parser.add_argument("--backend", default="vllm", choices=["transformers-bnb-4bit", "transformers-accelerate", "vllm"])
    parser.add_argument("--tensor-parallel-size", type=int, default=1)
    parser.add_argument("--device-map", default="auto")
    parser.add_argument("--gpu0-memory-gib", type=int, default=24)
    parser.add_argument("--cpu-memory", default="192GiB")
    parser.add_argument("--dtype", default="float16", choices=["bfloat16", "float16", "auto"])
    parser.add_argument("--quantization", default="auto", choices=["auto", "awq", "awq_marlin", "gptq", "compressed-tensors"])
    parser.add_argument("--max-model-len", type=int, default=4096)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--attn-implementation", default="sdpa", choices=["sdpa", "eager", "flash_attention_2"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--include-no-answer-prob", type=float, default=0.0)
    parser.add_argument("--trust-remote-code", action="store_true")
    args = parser.parse_args()

    dataset = load_from_disk(args.dataset)
    rows = list(dataset[args.split])
    rankings = read_rankings(args.rankings)
    examples = build_examples(
        rows,
        rankings,
        args.split,
        args.include_no_answer_prob,
        args.seed,
        args.limit,
        args.num_shards,
        args.shard_index,
    )
    print(
        f"[*] Built {len(examples)} teacher prompts from {args.split} "
        f"(shard {args.shard_index + 1}/{args.num_shards})."
    )

    patch_tokenizer_compatibility()
    tokenizer_for_template = AutoTokenizer.from_pretrained(
        args.teacher_model,
        trust_remote_code=args.trust_remote_code,
    )
    prompts = format_prompts(tokenizer_for_template, examples)
    print(
        f"[*] Teacher runtime: backend={args.backend}, batch_size={args.batch_size}, "
        f"max_model_len={args.max_model_len}, max_new_tokens={args.max_new_tokens}."
    )

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if args.backend == "transformers-bnb-4bit":
        answer_batches = generate_with_transformers_bnb(args, prompts)
    elif args.backend == "transformers-accelerate":
        answer_batches = generate_with_transformers_accelerate(args, prompts)
    else:
        answer_batches = generate_with_vllm(args, prompts)

    written = 0
    with open(output_path, "w", encoding="utf-8") as f:
        for start, batch_answers in zip(range(0, len(prompts), args.batch_size), answer_batches):
            batch_examples = examples[start:start + args.batch_size]

            for example, raw_answer in zip(batch_examples, batch_answers):
                clean_answer = clean_teacher_answer(raw_answer)
                invalid_reason = teacher_invalid_reason(raw_answer, clean_answer)
                contains_gold = (
                    clean_answer == NO_ANSWER_TARGET
                    if example["kind"] == "negative_only"
                    else teacher_answer_contains_gold(clean_answer, example["gold_answer"])
                )
                record = {
                    **example,
                    "teacher_model": args.teacher_model,
                    "teacher_shard_index": args.shard_index,
                    "teacher_num_shards": args.num_shards,
                    "teacher_answer_raw": raw_answer,
                    "teacher_answer": clean_answer,
                    "teacher_valid": not invalid_reason,
                    "teacher_invalid_reason": invalid_reason,
                    "teacher_contains_gold": contains_gold,
                }
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
                written += 1

    print(f"[*] Saved {written} teacher labels to: {output_path}")
    print("[*] Next step: inspect/filter this JSONL before mixing it into SFT.")


if __name__ == "__main__":
    main()

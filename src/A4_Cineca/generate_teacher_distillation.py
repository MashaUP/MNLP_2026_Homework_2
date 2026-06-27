#!/usr/bin/env python3
"""Generate teacher labels through a llama.cpp OpenAI-compatible server.

This is the final teacher-generation path used for the project:
dataset + retriever rankings -> teacher prompts -> llama.cpp HTTP server ->
JSONL labels with reasoning, answers, validity flags, and resume support.
"""

import argparse
import json
import os
import random
import re
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from datasets import load_from_disk
from tqdm import tqdm


GROUP_NAME = "Better_Than_C-3PO"
NO_ANSWER_TARGET = "Not present in the provided documents."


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


def split_concatenated_answer_text(text):
    text = str(text)
    text = re.sub(r"([a-z])([A-Z])", r"\1 \2", text)
    text = re.sub(r"([A-Za-z])(\d)", r"\1 \2", text)
    text = re.sub(r"(\d)([A-Za-z])", r"\1 \2", text)
    return text


def content_tokens(text):
    stopwords = {
        "a", "an", "the", "and", "or", "of", "in", "on", "at", "to", "for",
        "by", "with", "from", "as", "is", "are", "was", "were", "be", "been",
        "being", "this", "that", "these", "those", "it", "its", "into",
    }
    norm = normalize_answer(split_concatenated_answer_text(text))
    return [tok for tok in norm.split() if tok not in stopwords]


def compact_answer_text(text):
    return "".join(ch for ch in normalize_answer(text) if ch.isalnum())


def is_compact_subsequence(needle, haystack):
    if not needle:
        return False
    haystack_iter = iter(haystack)
    return all(ch in haystack_iter for ch in needle)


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
    # The teacher target has two fields because KD trains Qwen on both the
    # reasoning trajectory and the final answer. The final answer must still
    # contain the exact gold string so automatic metrics remain meaningful.
    presence_rule = (
        "- The answer is present in the information. Reasoning must show how to get from the retrieved documents to the answer. Answer must be conversational, contain the exact answer, and add one useful detail."
        if answer_is_present
        else f"- The answer is not present in the information. Reasoning must state that the retrieved documents do not support an answer. Answer must be exactly: {NO_ANSWER_TARGET}"
    )
    return """Read the information below and answer the question.

Rules:
- Return exactly two lines, and no other text:
Reasoning: <briefly summarize document 1, document 2, and document 3; then identify which document evidence answers the question and derive the final answer>
Answer: <one conversational sentence containing the exact answer>
- For present answers, Answer must be 10 to 28 words.
- Answer must focus only on the requested answer and one directly supporting detail; do not add unrelated extra facts.
- Answer must not start with "The answer is".
- Reasoning must be concise, grounded, and based only on the provided documents.
- Reasoning must not be just the final answer repeated.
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
    if len(text) >= 2 and text[0] == text[-1] and text[0] in {'"', "'"}:
        text = text[1:-1].strip()
    return text


def extract_teacher_field(text, label):
    pattern = rf"(?ims)^\s*{re.escape(label)}\s*:\s*(.*?)(?=^\s*(?:Reasoning|Evidence|Answer)\s*:|\Z)"
    match = re.search(pattern, text)
    if not match:
        return ""
    return clean_text_field(match.group(1))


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


def parse_teacher_output(text):
    text = strip_teacher_markup(text)
    reasoning = extract_teacher_field(text, "Reasoning") or extract_teacher_field(text, "Evidence")
    answer = extract_teacher_field(text, "Answer")
    if not answer:
        answer = clean_teacher_answer(text)
    return reasoning or "", answer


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
    gold_norm = normalize_answer(split_concatenated_answer_text(gold_answer))
    if not gold_norm:
        return False
    if teacher_norm == gold_norm or gold_norm in teacher_norm:
        return True

    teacher_compact = compact_answer_text(teacher_answer)
    gold_compact = compact_answer_text(gold_answer)
    split_gold_compact = compact_answer_text(split_concatenated_answer_text(gold_answer))
    if gold_compact and gold_compact in teacher_compact:
        return True
    if split_gold_compact and split_gold_compact in teacher_compact:
        return True
    if gold_compact and is_compact_subsequence(gold_compact, teacher_compact):
        return True

    gold_tokens = content_tokens(gold_answer)
    if not gold_tokens:
        return False
    teacher_tokens = set(content_tokens(teacher_answer))
    matched = sum(1 for token in gold_tokens if token in teacher_tokens)
    if len(gold_tokens) <= 2:
        return matched == len(gold_tokens)
    return matched / len(gold_tokens) >= 0.75


def build_examples(rows, rankings, split_name, include_no_answer_prob, seed, limit, num_shards, shard_index):
    examples = []
    rng_global = random.Random(seed)
    if num_shards < 1:
        raise SystemExit("[!] --num-shards must be >= 1")
    if shard_index < 0 or shard_index >= num_shards:
        raise SystemExit("[!] --shard-index must satisfy 0 <= shard_index < num_shards")

    for row_index, row in enumerate(rows):
        # Sharding is deterministic by dataset row index. This lets multiple
        # Slurm nodes generate disjoint JSONL files and safely resume/merge.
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
        # Match run_a4_train.py exactly: after edge_reorder(), the gold chunk
        # appears in positions 1, 2, or 3 without breaking teacher references
        # such as "Document 3 supports the answer".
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
            # Negative-only examples intentionally remove the gold chunk. They
            # teach the student to say the answer is absent when retrieval fails.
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


def post_json(url, payload, timeout):
    data = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def wait_for_server(base_url, timeout_s):
    deadline = time.time() + timeout_s
    health_urls = [f"{base_url}/health", f"{base_url}/v1/models"]
    last_error = None
    while time.time() < deadline:
        for url in health_urls:
            try:
                with urllib.request.urlopen(url, timeout=5) as response:
                    if 200 <= response.status < 500:
                        print(f"[*] OpenAI-compatible server is reachable at {url}", flush=True)
                        return
            except Exception as exc:
                last_error = exc
        time.sleep(5)
    raise SystemExit(f"[!] OpenAI-compatible server did not become ready within {timeout_s}s: {last_error}")


def compact_response_debug(response, max_chars=4000):
    text = json.dumps(response, ensure_ascii=False)
    if len(text) <= max_chars:
        return text
    return text[:max_chars] + "...[truncated]"


def extract_text_from_response(response):
    choices = response.get("choices") or []
    if not choices:
        return ""
    choice = choices[0]
    message = choice.get("message") or {}
    content = message.get("content")
    if isinstance(content, list):
        parts = []
        for part in content:
            if isinstance(part, dict):
                parts.append(part.get("text") or part.get("content") or "")
            else:
                parts.append(str(part))
        content = "".join(parts)
    return (
        content
        or message.get("reasoning_content")
        or message.get("reasoning")
        or choice.get("text")
        or choice.get("content")
        or ""
    )


def build_retry_prompt(example, reason, attempt):
    gold_hint = ""
    if example["kind"] != "negative_only":
        gold_hint = f"\n- The Answer line must contain this exact answer string: {example['gold_answer']}"
    return (
        f"{example['prompt']}\n\n"
        f"Your previous output was rejected ({reason}). Regenerate it from scratch.\n"
        "Requirements:\n"
        "- Return exactly two lines: Reasoning: ... and Answer: ...\n"
        "- Reasoning must contain 2 or 3 grounded steps: evidence, connection to the question, conclusion.\n"
        "- Answer must be a natural sentence and must not contain the words Reasoning:, Evidence:, or Answer:.\n"
        "- Answer must not start with \"The answer is\".\n"
        "- Do not output <think> tags."
        f"{gold_hint}\n"
        f"Retry attempt: {attempt}\n"
        "Output:"
    )


def answer_looks_complete(answer):
    answer = str(answer).strip()
    if not answer:
        return False
    if re.search(r"(?i)^(?:the\s+)?answer\s+is\b", answer):
        return False
    if re.search(r"(?i)\b(?:reasoning|evidence|answer)\s*:", answer):
        return False
    return bool(re.search(r'[.!?]"?$', answer))


def validate_output(args, example, raw_answer, error):
    teacher_reasoning, clean_answer = parse_teacher_output(raw_answer)
    invalid_reason = teacher_invalid_reason(raw_answer, clean_answer)
    if not invalid_reason and args.require_reasoning and not teacher_reasoning.strip():
        invalid_reason = "missing_reasoning"
    if not invalid_reason and args.require_complete_answer and not answer_looks_complete(clean_answer):
        invalid_reason = "incomplete_teacher_answer"
    if error and not invalid_reason:
        invalid_reason = "request_error"
    contains_gold = (
        clean_answer == NO_ANSWER_TARGET
        if example["kind"] == "negative_only"
        else teacher_answer_contains_gold(clean_answer, example["gold_answer"])
    )
    if not invalid_reason and args.require_gold_in_answer and not contains_gold:
        invalid_reason = "teacher_missing_gold"
    return teacher_reasoning, clean_answer, invalid_reason, contains_gold


def existing_record_is_acceptable(args, record):
    if not bool(record.get("teacher_valid")):
        return False
    if str(record.get("teacher_invalid_reason", "")).strip():
        return False
    if args.require_reasoning and not str(record.get("teacher_reasoning", "")).strip():
        return False
    teacher_answer = str(record.get("teacher_answer", "")).strip()
    if args.require_complete_answer and not answer_looks_complete(teacher_answer):
        return False
    if args.require_gold_in_answer:
        kind = str(record.get("kind", ""))
        if kind == "negative_only":
            contains_gold = teacher_answer == NO_ANSWER_TARGET
        else:
            contains_gold = teacher_answer_contains_gold(teacher_answer, str(record.get("gold_answer", "")))
        if not contains_gold:
            return False
    return True


def generate_one(args, example, prompt=None):
    prompt = prompt or example["prompt"]
    if args.endpoint == "completions":
        payload = {
            "model": args.model,
            "prompt": prompt,
            "temperature": args.temperature,
            "top_p": args.top_p,
            "max_tokens": args.max_new_tokens,
            "stream": False,
        }
        url = f"{args.server_url.rstrip('/')}/v1/completions"
    else:
        payload = {
            "model": args.model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": args.temperature,
            "top_p": args.top_p,
            "max_tokens": args.max_new_tokens,
            "stream": False,
        }
        url = f"{args.server_url.rstrip('/')}/v1/chat/completions"

    if args.stop:
        payload["stop"] = args.stop

    response = post_json(url, payload, timeout=args.request_timeout)
    raw_answer = extract_text_from_response(response)
    response_debug = compact_response_debug(response) if not raw_answer.strip() else ""
    return raw_answer, response_debug


def generate_with_retries(args, example):
    best = None
    prompt = example["prompt"]
    attempts_used = 0
    for attempt in range(1, args.max_attempts + 1):
        attempts_used = attempt
        try:
            raw_answer, response_debug = generate_one(args, example, prompt=prompt)
            error = ""
        except (urllib.error.URLError, TimeoutError, KeyError, IndexError) as exc:
            raw_answer = ""
            response_debug = ""
            error = str(exc)

        teacher_reasoning, clean_answer, invalid_reason, contains_gold = validate_output(
            args, example, raw_answer, error
        )
        current = {
            "raw_answer": raw_answer,
            "response_debug": response_debug,
            "error": error,
            "teacher_reasoning": teacher_reasoning,
            "clean_answer": clean_answer,
            "invalid_reason": invalid_reason,
            "contains_gold": contains_gold,
            "attempts": attempt,
        }
        if best is None or (best["invalid_reason"] and not invalid_reason):
            best = current
        if not invalid_reason:
            return current
        prompt = build_retry_prompt(example, invalid_reason, attempt + 1)

    if best is not None:
        best["attempts"] = attempts_used
    return best


def main():
    root_dir = Path(__file__).resolve().parents[1]

    parser = argparse.ArgumentParser(description="Generate teacher JSONL labels via llama.cpp server.")
    parser.add_argument("--dataset", default=str(root_dir / "data" / "hw2_dataset"))
    parser.add_argument("--split", default="train", choices=["train", "dev"])
    parser.add_argument("--rankings", default=str(root_dir / "output" / "json" / f"{GROUP_NAME}-train-all-MiniLM-L6-v2-mnrl.jsonl"))
    parser.add_argument("--model", required=True, help="Model name exposed by llama.cpp server.")
    parser.add_argument("--teacher-backend", default="llamacpp")
    parser.add_argument("--server-url", default="http://127.0.0.1:30000")
    parser.add_argument("--endpoint", default="completions", choices=["chat", "completions"])
    parser.add_argument("--output", required=True)
    parser.add_argument("--max-new-tokens", type=int, default=192)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--stop", action="append", default=None)
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument("--request-timeout", type=int, default=300)
    parser.add_argument("--server-timeout", type=int, default=1800)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--include-no-answer-prob", type=float, default=0.0)
    parser.add_argument("--progress-interval", type=int, default=10)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--resume-keep-valid-only", action="store_true")
    parser.add_argument("--require-reasoning", action="store_true")
    parser.add_argument("--require-complete-answer", action="store_true")
    parser.add_argument("--require-gold-in-answer", action="store_true")
    parser.add_argument("--max-attempts", type=int, default=1)
    args = parser.parse_args()

    wait_for_server(args.server_url, args.server_timeout)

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
        f"(shard {args.shard_index + 1}/{args.num_shards}).",
        flush=True,
    )
    print(
        f"[*] Teacher runtime: backend={args.teacher_backend}, endpoint={args.endpoint}, "
        f"concurrency={args.concurrency}, max_new_tokens={args.max_new_tokens}.",
        flush=True,
    )

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    existing_keys = set()
    if args.resume and output_path.exists():
        kept_records = []
        discarded_records = 0
        with open(output_path, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    discarded_records += 1
                    continue
                if args.resume_keep_valid_only and not existing_record_is_acceptable(args, record):
                    discarded_records += 1
                    continue
                kept_records.append(record)
                existing_keys.add((str(record.get("query_id")), str(record.get("kind"))))
        if args.resume_keep_valid_only:
            with open(output_path, "w", encoding="utf-8", buffering=1) as f:
                for record in kept_records:
                    f.write(json.dumps(record, ensure_ascii=False) + "\n")
            print(
                f"[*] Resume valid-only: kept {len(kept_records)} existing rows and "
                f"discarded {discarded_records} invalid/incomplete rows for retry.",
                flush=True,
            )
        if existing_keys:
            before = len(examples)
            examples = [
                example
                for example in examples
                if (str(example["query_id"]), str(example["kind"])) not in existing_keys
            ]
            print(
                f"[*] Resume enabled: skipped {before - len(examples)} existing rows; "
                f"{len(examples)} rows remaining for shard {args.shard_index + 1}/{args.num_shards}.",
                flush=True,
            )

    written = 0
    started_at = time.time()
    is_tty = os.isatty(2)
    open_mode = "a" if args.resume else "w"

    with open(output_path, open_mode, encoding="utf-8", buffering=1) as f:
        with ThreadPoolExecutor(max_workers=args.concurrency) as executor:
            future_to_example = {
                executor.submit(generate_with_retries, args, example): example
                for example in examples
            }
            progress = tqdm(
                as_completed(future_to_example),
                total=len(future_to_example),
                desc=f"Shard {args.shard_index + 1}/{args.num_shards}",
                unit="row",
                dynamic_ncols=True,
                mininterval=1.0,
                file=None,
            )
            for future in progress:
                example = future_to_example[future]
                result = future.result()
                invalid_reason = result["invalid_reason"]
                record = {
                    **example,
                    "teacher_model": args.model,
                    "teacher_backend": args.teacher_backend,
                    "teacher_shard_index": args.shard_index,
                    "teacher_num_shards": args.num_shards,
                    "teacher_answer_raw": result["raw_answer"],
                    "teacher_reasoning": result["teacher_reasoning"],
                    "teacher_evidence": result["teacher_reasoning"],
                    "teacher_answer": result["clean_answer"],
                    "teacher_valid": not invalid_reason,
                    "teacher_invalid_reason": invalid_reason,
                    "teacher_request_error": result["error"],
                    "teacher_response_debug": result["response_debug"],
                    "teacher_contains_gold": result["contains_gold"],
                    "teacher_generation_attempts": result["attempts"],
                }
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
                f.flush()
                written += 1
                progress.set_postfix(valid=not invalid_reason, invalid=invalid_reason or "-")
                if not is_tty and args.progress_interval > 0 and (
                    written == 1 or written == len(future_to_example) or written % args.progress_interval == 0
                ):
                    elapsed = max(time.time() - started_at, 1e-6)
                    rate = written / elapsed
                    remaining = (len(future_to_example) - written) / rate if rate > 0 else 0.0
                    print(
                        "[PROGRESS] "
                        f"shard={args.shard_index + 1}/{args.num_shards} "
                        f"rows={written}/{len(future_to_example)} "
                        f"rate={rate:.2f} rows/s "
                        f"eta={remaining / 60:.1f} min "
                        f"last_valid={not invalid_reason} "
                        f"last_invalid_reason={invalid_reason or '-'}",
                        flush=True,
                    )

    print(f"[*] Saved {written} teacher labels to: {output_path}", flush=True)


if __name__ == "__main__":
    main()

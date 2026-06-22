#!/usr/bin/env python3
"""Generate teacher labels through an OpenAI-compatible local server."""

import argparse
import json
import os
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from datasets import load_from_disk
from tqdm import tqdm

from generate_teacher_distillation import (
    build_examples,
    parse_teacher_output,
    teacher_answer_contains_gold,
    teacher_invalid_reason,
    read_rankings,
    NO_ANSWER_TARGET,
    GROUP_NAME,
)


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


def generate_one(args, example):
    if args.endpoint == "completions":
        payload = {
            "model": args.model,
            "prompt": example["prompt"],
            "temperature": args.temperature,
            "top_p": args.top_p,
            "max_tokens": args.max_new_tokens,
            "stream": False,
        }
        url = f"{args.server_url.rstrip('/')}/v1/completions"
    else:
        payload = {
            "model": args.model,
            "messages": [{"role": "user", "content": example["prompt"]}],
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


def main():
    root_dir = Path(__file__).resolve().parents[1]

    parser = argparse.ArgumentParser(description="Generate teacher JSONL labels via an OpenAI-compatible local server.")
    parser.add_argument("--dataset", default=str(root_dir / "data" / "hw2_dataset"))
    parser.add_argument("--split", default="train", choices=["train", "dev"])
    parser.add_argument("--rankings", default=str(root_dir / "output" / "json" / f"{GROUP_NAME}-train-all-MiniLM-L6-v2-mnrl.jsonl"))
    parser.add_argument("--model", required=True, help="Model name/path exposed by SGLang.")
    parser.add_argument("--teacher-backend", default="openai-server")
    parser.add_argument("--server-url", default="http://127.0.0.1:30000")
    parser.add_argument("--endpoint", default="chat", choices=["chat", "completions"])
    parser.add_argument("--output", required=True)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--stop", action="append", default=None)
    parser.add_argument("--concurrency", type=int, default=16)
    parser.add_argument("--request-timeout", type=int, default=300)
    parser.add_argument("--server-timeout", type=int, default=1800)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--include-no-answer-prob", type=float, default=0.0)
    parser.add_argument("--progress-interval", type=int, default=10)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--require-reasoning", action="store_true")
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

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    existing_keys = set()
    if args.resume and output_path.exists():
        with open(output_path, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    continue
                existing_keys.add((str(record.get("query_id")), str(record.get("kind"))))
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
    with open(output_path, open_mode, encoding="utf-8") as f:
        with ThreadPoolExecutor(max_workers=args.concurrency) as executor:
            future_to_example = {
                executor.submit(generate_one, args, example): example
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
                try:
                    raw_answer, response_debug = future.result()
                except (urllib.error.URLError, TimeoutError, KeyError, IndexError) as exc:
                    raw_answer = ""
                    response_debug = ""
                    error = str(exc)
                else:
                    error = ""

                teacher_reasoning, clean_answer = parse_teacher_output(raw_answer)
                invalid_reason = teacher_invalid_reason(raw_answer, clean_answer)
                if not invalid_reason and args.require_reasoning and not teacher_reasoning.strip():
                    invalid_reason = "missing_reasoning"
                if error and not invalid_reason:
                    invalid_reason = "request_error"
                contains_gold = (
                    clean_answer == NO_ANSWER_TARGET
                    if example["kind"] == "negative_only"
                    else teacher_answer_contains_gold(clean_answer, example["gold_answer"])
                )
                record = {
                    **example,
                    "teacher_model": args.model,
                    "teacher_backend": args.teacher_backend,
                    "teacher_shard_index": args.shard_index,
                    "teacher_num_shards": args.num_shards,
                    "teacher_answer_raw": raw_answer,
                    "teacher_reasoning": teacher_reasoning,
                    "teacher_evidence": teacher_reasoning,
                    "teacher_answer": clean_answer,
                    "teacher_valid": not invalid_reason,
                    "teacher_invalid_reason": invalid_reason,
                    "teacher_request_error": error,
                    "teacher_response_debug": response_debug,
                    "teacher_contains_gold": contains_gold,
                }
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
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

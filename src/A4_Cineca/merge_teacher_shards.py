#!/usr/bin/env python3
"""Merge teacher distillation shard JSONL files and check duplicates."""

import argparse
import glob
import json
from collections import Counter
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description="Merge teacher JSONL shards.")
    parser.add_argument("--pattern", required=True, help="Glob pattern for shard JSONL files.")
    parser.add_argument("--output", required=True, help="Merged output JSONL path.")
    parser.add_argument("--expected-rows", type=int, default=None)
    args = parser.parse_args()

    shard_paths = sorted(glob.glob(args.pattern))
    if not shard_paths:
        raise SystemExit(f"[!] No shard files matched pattern: {args.pattern}")

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    seen = set()
    duplicate_ids = []
    counts = Counter()

    with open(output_path, "w", encoding="utf-8") as out:
        for shard_path in shard_paths:
            with open(shard_path, "r", encoding="utf-8") as shard:
                for line in shard:
                    if not line.strip():
                        continue
                    record = json.loads(line)
                    key = (record.get("query_id"), record.get("kind"))
                    if key in seen:
                        duplicate_ids.append(key)
                    seen.add(key)
                    counts["rows"] += 1
                    counts[f"valid={record.get('teacher_valid')}"] += 1
                    counts[f"contains_gold={record.get('teacher_contains_gold')}"] += 1
                    invalid_reason = record.get("teacher_invalid_reason") or ""
                    if invalid_reason:
                        counts[f"invalid_reason={invalid_reason}"] += 1
                    out.write(json.dumps(record, ensure_ascii=False) + "\n")

    if duplicate_ids:
        preview = ", ".join(f"{qid}:{kind}" for qid, kind in duplicate_ids[:10])
        raise SystemExit(f"[!] Found {len(duplicate_ids)} duplicate records. First: {preview}")
    if args.expected_rows is not None and counts["rows"] != args.expected_rows:
        raise SystemExit(f"[!] Expected {args.expected_rows} rows, got {counts['rows']}")

    print(f"[*] Merged {len(shard_paths)} shards into {output_path}")
    for key, value in counts.items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()

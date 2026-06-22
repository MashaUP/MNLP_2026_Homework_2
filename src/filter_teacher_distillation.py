#!/usr/bin/env python3
"""Filter teacher distillation labels into train targets.

Policy:
- use the teacher answer when teacher_valid is true;
- fallback to the official gold answer when teacher_valid is false;
- keep teacher_contains_gold metadata so suspicious teacher labels can be
  reviewed later without blocking the distillation run.
"""

import argparse
import json
import re
from collections import Counter
from pathlib import Path


INCOMPLETE_ABBREVIATION_RE = re.compile(
    r"\b(?:Mr|Mrs|Ms|Dr|Prof|St|Sr|Jr|Mt|No|Fig|Vol|Inc|Ltd|Co)\.$"
)


def teacher_answer_is_complete(answer):
    answer = str(answer).strip()
    if not answer:
        return False, "empty_teacher_answer"
    if not re.search(r'[.!?]"?$', answer):
        return False, "incomplete_teacher_answer"
    if INCOMPLETE_ABBREVIATION_RE.search(answer):
        return False, "incomplete_teacher_answer"
    return True, ""


def make_thinking_target(reasoning, final_answer):
    reasoning = str(reasoning).strip()
    final_answer = str(final_answer).strip()
    if not reasoning:
        reasoning = final_answer
    return f"<think>\nReasoning: {reasoning}\n</think>\n\n{final_answer}"


def ensure_gold_in_final_answer(final_answer, gold_answer, contains_gold):
    final_answer = str(final_answer).strip()
    gold_answer = str(gold_answer).strip()
    if contains_gold or not gold_answer or final_answer == gold_answer:
        return final_answer
    return f"{gold_answer}: {final_answer}"


def main():
    parser = argparse.ArgumentParser(description="Create filtered teacher targets for SFT.")
    parser.add_argument("--input", required=True, help="Merged teacher JSONL.")
    parser.add_argument("--output", required=True, help="Filtered target JSONL.")
    parser.add_argument("--review-output", default=None, help="Optional JSONL with valid teacher answers that do not contain gold.")
    parser.add_argument(
        "--thinking-evidence",
        action="store_true",
        help="Use teacher reasoning in <think> tokens and keep a rich final answer containing the gold answer.",
    )
    args = parser.parse_args()

    input_path = Path(args.input)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    review_path = Path(args.review_output) if args.review_output else None
    if review_path:
        review_path.parent.mkdir(parents=True, exist_ok=True)

    counts = Counter()
    seen_query_ids = set()

    with open(input_path, "r", encoding="utf-8") as inp, open(output_path, "w", encoding="utf-8") as out:
        review_file = open(review_path, "w", encoding="utf-8") if review_path else None
        try:
            for line in inp:
                if not line.strip():
                    continue
                record = json.loads(line)
                qid = str(record["query_id"])
                if qid in seen_query_ids:
                    raise SystemExit(f"[!] Duplicate query_id in teacher file: {qid}")
                seen_query_ids.add(qid)

                teacher_valid = bool(record.get("teacher_valid"))
                teacher_answer = str(record.get("teacher_answer", "")).strip()
                teacher_reasoning = str(record.get("teacher_reasoning") or record.get("teacher_evidence") or "").strip()
                gold_answer = str(record.get("gold_answer", "")).strip()
                contains_gold = bool(record.get("teacher_contains_gold"))
                complete_teacher, filter_reject_reason = teacher_answer_is_complete(teacher_answer)

                if teacher_valid and complete_teacher:
                    if args.thinking_evidence:
                        evidence = teacher_reasoning or teacher_answer
                        final_answer = ensure_gold_in_final_answer(teacher_answer, gold_answer, contains_gold)
                        target = make_thinking_target(evidence, final_answer)
                        target_source = "teacher_reasoning_rich_final"
                    else:
                        evidence = ""
                        final_answer = teacher_answer
                        target = teacher_answer
                        target_source = "teacher"
                else:
                    evidence = ""
                    final_answer = gold_answer
                    target = make_thinking_target(gold_answer, gold_answer) if args.thinking_evidence else gold_answer
                    target_source = "gold_fallback"
                    if teacher_valid and filter_reject_reason:
                        counts[f"filter_reject_reason={filter_reject_reason}"] += 1

                filtered = {
                    "query_id": qid,
                    "target": target,
                    "final_answer": final_answer,
                    "evidence": evidence,
                    "target_source": target_source,
                    "gold_answer": gold_answer,
                    "teacher_answer": teacher_answer,
                    "teacher_valid": teacher_valid,
                    "teacher_contains_gold": contains_gold,
                    "teacher_invalid_reason": record.get("teacher_invalid_reason", ""),
                    "filter_reject_reason": filter_reject_reason,
                }
                out.write(json.dumps(filtered, ensure_ascii=False) + "\n")

                counts["rows"] += 1
                counts[f"target_source={target_source}"] += 1
                counts[f"teacher_valid={teacher_valid}"] += 1
                counts[f"teacher_contains_gold={contains_gold}"] += 1
                if teacher_valid and not contains_gold:
                    counts["review_teacher_valid_but_no_gold"] += 1
                    if review_file:
                        review_file.write(json.dumps(record, ensure_ascii=False) + "\n")
        finally:
            if review_file:
                review_file.close()

    print(f"[*] Saved filtered targets to: {output_path}")
    if review_path:
        print(f"[*] Saved review set to: {review_path}")
    for key, value in counts.items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()

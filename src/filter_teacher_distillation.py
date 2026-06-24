#!/usr/bin/env python3
"""Filter teacher distillation labels into train targets.

Policy:
- use the teacher answer when teacher_valid is true;
- optionally fallback to the official gold answer when teacher_valid is false;
- keep teacher_contains_gold metadata so suspicious teacher labels can be
  reviewed later without blocking the distillation run.
"""

import argparse
import json
import re
from collections import Counter
from pathlib import Path

from generate_teacher_distillation import teacher_answer_contains_gold


INCOMPLETE_ABBREVIATION_RE = re.compile(
    r"\b(?:Mr|Mrs|Ms|Dr|Prof|St|Sr|Jr|Mt|No|Fig|Vol|Inc|Ltd|Co)\.$"
)
PROMPT_LEAK_RE = re.compile(
    r"(?i)(?:read the information below|question\s*:|output\s*:|rules\s*:)"
)
TEMPLATE_ANSWER_RE = re.compile(r"(?i)^(?:the\s+)?answer\s+is\b")


def teacher_answer_is_complete(answer):
    answer = str(answer).strip()
    if not answer:
        return False, "empty_teacher_answer"
    if TEMPLATE_ANSWER_RE.search(answer):
        return False, "template_answer_prefix"
    if re.search(r"(?i)\b(?:reasoning|evidence|answer)\s*:", answer):
        return False, "leaked_structure_marker"
    if PROMPT_LEAK_RE.search(answer):
        return False, "prompt_leak"
    if not re.search(r'[.!?]"?$', answer):
        return False, "incomplete_teacher_answer"
    if INCOMPLETE_ABBREVIATION_RE.search(answer):
        return False, "incomplete_teacher_answer"
    return True, ""


def text_has_prompt_leak(text):
    return bool(PROMPT_LEAK_RE.search(str(text)))


def strip_structure_markers(text):
    text = str(text).strip()
    text = re.sub(r"(?im)^\s*(?:reasoning|evidence|answer)\s*:\s*", "", text).strip()
    text = re.sub(r"(?i)\s+(?:reasoning|evidence|answer)\s*:\s*.*$", "", text).strip()
    return text


def normalize_for_overlap(text):
    text = str(text).lower()
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return " ".join(text.split())


def reasoning_is_distinct(reasoning, final_answer):
    reasoning_norm = normalize_for_overlap(reasoning)
    answer_norm = normalize_for_overlap(final_answer)
    if not reasoning_norm:
        return False
    if reasoning_norm == answer_norm:
        return False
    if answer_norm and answer_norm in reasoning_norm and len(reasoning_norm.split()) <= len(answer_norm.split()) + 8:
        return False
    return True


def flexible_literal_pattern(text):
    escaped = re.escape(str(text).strip())
    return re.sub(r"\\\s+", r"\\s+", escaped)


def gold_is_demoted_in_answer(final_answer, gold_answer):
    final_answer = str(final_answer).strip()
    gold_answer = str(gold_answer).strip()
    if not final_answer or not gold_answer:
        return False

    gold_pattern = flexible_literal_pattern(gold_answer)
    demotion_patterns = [
        rf"(?i)\b(?:with|while|although|but)\s+{gold_pattern}\s+(?:being|as|is|was)?[^.!?]*\b(?:second|runner[-\s]?up|behind|not)\b",
        rf"(?i)\b(?:second|runner[-\s]?up|behind|not)\b[^.!?]*{gold_pattern}",
    ]
    return any(re.search(pattern, final_answer) for pattern in demotion_patterns)


def make_thinking_target(reasoning, final_answer):
    reasoning = strip_structure_markers(reasoning)
    final_answer = strip_structure_markers(final_answer)
    if not reasoning:
        reasoning = final_answer
    return f"<think>\n{reasoning}\n</think>\n\n{final_answer}"


def make_gold_fallback_target(gold_answer, thinking_evidence):
    gold_answer = str(gold_answer).strip()
    if not thinking_evidence:
        return gold_answer, gold_answer, ""
    final_answer = gold_answer
    evidence = f"The retrieved documents support this short answer, {gold_answer}."
    return make_thinking_target(evidence, final_answer), final_answer, evidence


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
    parser.add_argument(
        "--allow-teacher-without-gold",
        action="store_true",
        help="Keep valid teacher answers even when they do not contain the gold answer string.",
    )
    parser.add_argument(
        "--no-gold-fallback",
        action="store_true",
        help="Skip invalid/missing gold_context teacher rows instead of writing gold fallback targets.",
    )
    args = parser.parse_args()

    input_path = Path(args.input)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    review_path = Path(args.review_output) if args.review_output else None
    if review_path:
        review_path.parent.mkdir(parents=True, exist_ok=True)

    counts = Counter()
    seen_keys = set()

    with open(input_path, "r", encoding="utf-8") as inp, open(output_path, "w", encoding="utf-8") as out:
        review_file = open(review_path, "w", encoding="utf-8") if review_path else None
        try:
            for line in inp:
                if not line.strip():
                    continue
                record = json.loads(line)
                qid = str(record["query_id"])
                kind = str(record.get("kind", "gold_context"))
                key = (qid, kind)
                if key in seen_keys:
                    raise SystemExit(f"[!] Duplicate query_id/kind in teacher file: {qid}/{kind}")
                seen_keys.add(key)

                teacher_valid = bool(record.get("teacher_valid"))
                teacher_answer = strip_structure_markers(record.get("teacher_answer", ""))
                teacher_reasoning = strip_structure_markers(record.get("teacher_reasoning") or record.get("teacher_evidence") or "")
                gold_answer = str(record.get("gold_answer", "")).strip()
                contains_gold = teacher_answer_contains_gold(teacher_answer, gold_answer)
                complete_teacher, filter_reject_reason = teacher_answer_is_complete(teacher_answer)

                if kind == "negative_only":
                    use_teacher = teacher_valid and teacher_answer == gold_answer
                else:
                    use_teacher = teacher_valid and complete_teacher and (contains_gold or args.allow_teacher_without_gold)

                if use_teacher and args.thinking_evidence and not reasoning_is_distinct(teacher_reasoning, teacher_answer):
                    use_teacher = False
                    filter_reject_reason = "reasoning_copies_answer"
                if use_teacher and args.thinking_evidence and text_has_prompt_leak(teacher_reasoning):
                    use_teacher = False
                    filter_reject_reason = "prompt_leak"
                if use_teacher and kind != "negative_only" and gold_is_demoted_in_answer(teacher_answer, gold_answer):
                    use_teacher = False
                    filter_reject_reason = "gold_demoted_in_answer"

                if use_teacher:
                    if args.thinking_evidence:
                        evidence = teacher_reasoning or teacher_answer
                        final_answer = (
                            teacher_answer
                            if kind == "negative_only"
                            else ensure_gold_in_final_answer(teacher_answer, gold_answer, contains_gold)
                        )
                        target = make_thinking_target(evidence, final_answer)
                        target_source = (
                            "teacher_reasoning_no_answer"
                            if kind == "negative_only"
                            else "teacher_reasoning_rich_final"
                        )
                    else:
                        evidence = ""
                        final_answer = teacher_answer
                        target = teacher_answer
                        target_source = "teacher"
                else:
                    if kind == "negative_only":
                        counts["skipped_negative_only"] += 1
                        if teacher_valid and filter_reject_reason:
                            counts[f"filter_reject_reason={filter_reject_reason}"] += 1
                        if teacher_valid and complete_teacher and teacher_answer != gold_answer:
                            counts["filter_reject_reason=negative_supported_answer"] += 1
                        continue
                    if args.no_gold_fallback:
                        counts["skipped_gold_context"] += 1
                        if teacher_valid and filter_reject_reason:
                            counts[f"filter_reject_reason={filter_reject_reason}"] += 1
                        if teacher_valid and complete_teacher and not contains_gold:
                            counts["filter_reject_reason=teacher_missing_gold"] += 1
                        continue
                    evidence = ""
                    target, final_answer, evidence = make_gold_fallback_target(gold_answer, args.thinking_evidence)
                    target_source = "gold_fallback"
                    if teacher_valid and filter_reject_reason:
                        counts[f"filter_reject_reason={filter_reject_reason}"] += 1
                    if teacher_valid and complete_teacher and not contains_gold:
                        counts["filter_reject_reason=teacher_missing_gold"] += 1

                filtered = {
                    "query_id": qid,
                    "query": record.get("query"),
                    "kind": kind,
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

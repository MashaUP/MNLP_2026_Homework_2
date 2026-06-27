================================================================================
README - JSONL FILES MAPPING
Group Name: Better_Than_C-3PO
================================================================================
All files start with "Better_Than_C-3PO-". Test-set files use the "-all-test-"
infix and blind-set files use the "-blind-" infix, following the convention
[group_name]-all-test-[model]-[variant].jsonl / [group_name]-blind-[model]-[variant].jsonl.
As required, we submit only the RAG outputs of [B1] (baseline and Oracle are
visible in the code but not exported), plus our additional-requirement outputs.

--- Base Requirement [B1] - RAG outputs ---

[all-test/blind]-qwen-rag.jsonl: RAG answers of Qwen3-0.6B (top_k=3).

[all-test/blind]-smollm2-rag.jsonl: RAG answers of SmolLM2-360M-Instruct (top_k=3).

--- Additional Requirements [A1, A3] - SmolLM2 prompting strategies ---

[all-test/blind]-smollm2-fewshot.jsonl: [A1] SmolLM2 with dynamic few-shot
demonstrations selected per query (TF-IDF), layered on top of the RAG prompt.

[all-test/blind]-smollm2-wikidata.jsonl: [A3] SmolLM2 RAG with the context
enriched by structured facts retrieved from Wikidata.

[all-test/blind]-wikidata-info.jsonl: [A3] auxiliary file with the raw Wikidata
facts fetched per query (companion to the file above, not a model output).

--- Additional Requirement [A4] - Qwen3-1.7B fine-tuning (CINECA) ---

[all-test/blind]-qwen3-1.7b-prefinetune-rag.jsonl: RAG answers of the untuned
Qwen3-1.7B base model (A4 comparison baseline).

[all-test/blind]-qwen3-1.7b-finetuned-rag.jsonl: RAG answers of Qwen3-1.7B
fine-tuned with a LoRA adapter.

--- Evaluation subset ---

[group_name]-judge-subset-[model].jsonl: the 200-sample subset of the best RAG
model with the LLM-judge score (llm_judge_a) and the two human annotations
(annotator_1, annotator_2).

inference-times.json: recorded inference times for the efficiency analysis.
================================================================================
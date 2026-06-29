================================================================================
README - JSONL FILES MAPPING
Group Name: Better_Than_C-3PO
================================================================================
All files start with "Better_Than_C-3PO-". The token [all-test/blind] indicates
that two files exist for each system: one on the full test set (2000 queries)
and one on the blind set (1322 queries). Every prediction file follows the schema
{query_id, retrieved_chunks, augmented_prompt, generated_answer}; some A4 files
additionally carry {query, gold_answer} used only for offline analysis.

--- [B1] Base Retrieval-Augmented Generation (required) ---
[all-test/blind]-qwen-rag.jsonl: RAG outputs of Qwen3-0.6B (model 1), top_k=3.
[all-test/blind]-smollm2-rag.jsonl: RAG outputs of SmolLM2-360M-Instruct (model 2), top_k=3.

--- [B2] LLM-as-a-Judge subset (required) ---
judge-subset-qwen3-rag.jsonl: 200-query subset for the best RAG model (Qwen3-0.6B), with
  one LLM-judge verdict (llm_judge_a) and two human annotations (annotator_1, annotator_2).

--- [A1] Dynamic Few-Shot Prompting ---
[all-test/blind]-smollm2-fewshot.jsonl: SmolLM2 RAG with TF-IDF-selected few-shot demonstrations.

--- [A3] Wikidata Knowledge-Graph Enrichment ---
[all-test/blind]-smollm2-wikidata.jsonl: SmolLM2 RAG with Wikidata facts injected into the context.
[all-test/blind]-wikidata-info.jsonl: Auxiliary file with the Wikidata facts retrieved per query
  (schema {query_id, wikidata_info}); not a prediction file, included for reproducibility.

--- [A4] LoRA Fine-Tuning of Qwen3-1.7B (CINECA) ---
[all-test/blind]-qwen3-1_7b-prefinetune-rag.jsonl: Qwen3-1.7B RAG before fine-tuning (baseline).
[all-test/blind]-qwen3-1_7b-gold-answer.jsonl: LoRA fine-tuned on gold short answers.
[all-test/blind]-qwen3-1_7b-gold-thinking.jsonl: LoRA fine-tuned on gold answer + reasoning trace.
[all-test/blind]-qwen3-1_7b-qwen3-1_7b-teacher-only.jsonl: LoRA fine-tuned via knowledge
  distillation (teacher-only targets).
blind-qwen3-1_7b-finetuned.jsonl: Final selected LoRA fine-tuned Qwen3-1.7B (gold-answer recipe),
  used as the primary A4 blind submission.

--- Auxiliary (not submission predictions) ---
output/results/ragas/*.json: RAGAS evaluation outputs (faithfulness, answer_relevancy,
  context_precision, context_recall) per system; reported in the paper only.
inference-times.json: Recorded inference times per configuration (efficiency analysis).
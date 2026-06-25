========================================================================
MNLP 2026 - Homework 2 Submission Directory
Group Name: Better_Than_C-3PO
========================================================================

This folder contains all the JSONL output files representing our RAG systems 
and evaluation subsets, complying with the formatting and naming directives 
of Homework 2.

DIRECTORY STRUCTURE & FILE DESCRIPTIONS:

1. Qwen3 RAG Results (Base requirement B1):
   - Better_Than_C-3PO-all-test-qwen-rag.jsonl
     Augmented prompt generations for the Qwen3-0.6B model on the complete 2,000-sample test set.
   - Better_Than_C-3PO-blind-qwen-rag.jsonl
     Augmented prompt generations for the Qwen3-0.6B model on the 1,322-sample blind set.

2. SmolLM2 RAG Results (Base requirement B1):
   - Better_Than_C-3PO-all-test-smollm2-rag.jsonl
     Augmented prompt generations for the SmolLM2-360M-Instruct model on the complete 2,000-sample test set.
   - Better_Than_C-3PO-blind-smollm2-rag.jsonl
     Augmented prompt generations for the SmolLM2-360M-Instruct model on the 1,322-sample blind set.

3. SmolLM2 Few-Shot RAG Results (Additional requirement A1):
   - Better_Than_C-3PO-all-test-smollm2-fewshot.jsonl
     Generations using the optimized Multi-Turn Chat-Template Dynamic Few-Shot prompting strategy on the test set.
   - Better_Than_C-3PO-blind-smollm2-fewshot.jsonl
     Generations using the optimized Multi-Turn Chat-Template Dynamic Few-Shot prompting strategy on the blind set.

4. SmolLM2 Wikidata Enriched RAG Results (Additional requirement A3):
   - Better_Than_C-3PO-all-test-smollm2-wikidata.jsonl
     Generations utilizing Wikidata entities/properties to enrich retrieved contexts on the test set.
   - Better_Than_C-3PO-blind-smollm2-wikidata.jsonl
     Generations utilizing Wikidata entities/properties to enrich retrieved contexts on the blind set.

5. SmolLM2 Fine-Tuned RAG Results (Additional requirement A4):
   - Better_Than_C-3PO-all-test-smollm2-finetuned.jsonl
     Generations using the LoRA SFT fine-tuned SmolLM2-360M-Instruct model on the test set.
   - Better_Than_C-3PO-blind-smollm2-finetuned.jsonl
     Generations using the LoRA SFT fine-tuned SmolLM2-360M-Instruct model on the blind set.

6. LLM-as-a-Judge & Human Annotation Subsets (Base requirement B2):
   - Better_Than_C-3PO-judge-subset-qwen3-rag.jsonl
     Subset of 200 samples from the best performing RAG system (Qwen3) annotated by LLM-as-a-judge A (RewardBert) and two human annotators.
   - Better_Than_C-3PO-judge-subset-smollm2-rag.jsonl
     Subset of 200 samples from the SmolLM2 RAG system annotated by LLM-as-a-judge A (RewardBert) and two human annotators.

========================================================================

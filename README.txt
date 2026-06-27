README - MNLP 2026 Homework 2
Group: Better_Than_C-3PO (Andrea, Luca)

This folder collects the output of our retrieval-augmented question answering
pipeline. Everything was produced by main.ipynb, which builds on the retriever
we trained for HW1 (all-MiniLM-L6-v2 with MNRL) and reuses its chunk rankings.

All prediction files are in JSONL, so each line is a self-contained JSON object
describing one query. A line always has four fields: query_id, which is the
identifier coming from the dataset; retrieved_chunks, the indices of the top-k
chunks our retriever returned; augmented_prompt, the full prompt we fed to the
small language model; and generated_answer, the text the model produced. The
only file that adds more fields is the judge subset, which also carries
llm_judge_a (the automatic judge score, 1 if correct and 0 otherwise) together
with annotator_1 and annotator_2, the two human scores we used to measure
agreement.

The file names follow the convention from the assignment. Files with all-test
in the name cover the full test split (2000 queries), files with blind cover the
blind split (1322 queries), and the judge-subset file is the 200-sample slice we
used for the manual evaluation. The middle part of the name tells you which
model and which variant produced the file.

For the base requirement we ran two models in the RAG setting. The qwen-rag
files come from Qwen3-0.6B and the smollm2-rag files come from
SmolLM2-360M-Instruct, both zero-shot with the top-3 retrieved chunks in the
prompt. We also ran the baseline and oracle settings for both models, but since
only the RAG outputs are requested for submission those two settings live only
in the notebook, where they are generated and evaluated.

The judge-subset file (judge-subset-qwen3-rag) is the 200 examples drawn from
the best RAG model. It is what we used for Cohen's Kappa between the two
annotators and between each annotator and the judge, and for the qualitative
error analysis.

The remaining files come from the additional requirements. The smollm2-fewshot
files are A1, where we replaced the zero-shot prompt with few-shot examples. The
smollm2-wikidata files are A3, where we add Wikidata facts to the context when
we can match an entity for the question; the facts themselves are cached in the
wikidata-info files, which are auxiliary and not predictions. Finally, A4 was
fine-tuned on CINECA: the qwen3-1.7b-finetuned-rag files are the LoRA model and
the qwen3-1.7b-prefinetune-rag files are the same model before training, kept so
the comparison is reproducible.

To reproduce any of this, open main.ipynb, run the setup cells, and then go
through B1, B2 and the additional sections in order. The paths default to the
local data/ and output/ folders, so no extra configuration is needed.

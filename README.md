# Small models, good evidence

**How far can a language model under 2 billion parameters go on question answering, if you hand it the right passages? Three models, five experiments and 200 hand-labelled answers.**

![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![Transformers](https://img.shields.io/badge/%F0%9F%A4%97_Transformers-FFD21E)
![Trained on](https://img.shields.io/badge/trained_on-CINECA_Leonardo-005A9C)
[![License: MIT](https://img.shields.io/badge/License-MIT-lightgrey)](LICENSE)

![Exact match by step](docs/img/exact-match-by-step.png)

Without context both small models answer fewer than 1 question in 100 word for word. Three retrieved passages bring Qwen3-0.6B to 26%, and a LoRA adapter trained on short answers brings Qwen3-1.7B to 47%. Forcing the right passage in first position adds only 2 to 3 points: the retriever is already good, reading is the bottleneck.

> **Part 2 of 2.** The passages come from the best retriever of [Dense_Retrieval_For_Question_Answering](https://github.com/MashaUP/Dense_Retrieval_For_Question_Answering) (MiniLM fine-tuned with in-batch negatives, MRR 0.733).

## The pipeline

```mermaid
flowchart LR
    Q[Question] --> R["Retriever<br/>fine-tuned MiniLM, part 1"]
    R -->|top 3 passages| P[Prompt]
    W[(Wikidata)] -.->|facts, when the entity matches| P
    F[Similar solved questions] -.->|few-shot| P
    P --> M["Small language model<br/>SmolLM2-360M, Qwen3-0.6B, Qwen3-1.7B"]
    M --> A[Short answer]
    T["Teacher: MiMo-V2-Flash"] -.->|distillation| L[LoRA adapters]
    G[Gold answers] --> L
    L --> M
    A --> E["Evaluation<br/>EM, METEOR, BERTScore, RAGAS, LLM judge, two humans"]
```

## What we learned

**The best adapter depends on who reads the score.** Both come from the same Qwen3-1.7B, with the same passages:

| Qwen3-1.7B + RAG | Exact match | Contains the answer | METEOR | Faithfulness | Relevancy |
|:--|--:|--:|--:|--:|--:|
| Before fine-tuning | 30.7 | 34.1 | 35.2 | 72.2 | 44.2 |
| LoRA on gold answers | **47.3** | 53.1 | **51.9** | 77.1 | 48.9 |
| LoRA distilled from a teacher | 0.0 | **54.7** | 36.2 | **83.1** | **79.8** |

The distilled model explains its answers, so it never matches the gold string: exact match says 0, yet in this table it is the one that contains the right answer most often.

**A 3B judge is a rough signal, not a referee.** Two of us labelled the same 200 answers and agree with κ = 0.80. Qwen2.5-3B agrees with us at κ = 0.29 and is systematically stricter; an encoder-based reward model does no better (0.287).

**More context is not always better.** Few-shot examples cost 29% more time than plain RAG on SmolLM2 and change nothing (EM 19.4 against 19.1). Wikidata facts help where they apply (EM from 40.0 to 46.7), but they apply to 15 questions out of 2,000.

<details>
<summary><b>All the scores of the base models</b></summary>

| System (test set, 2,000 questions) | EM | subEM | METEOR |
|:--|--:|--:|--:|
| SmolLM2-360M, no context | 0.65 | 5.00 | 6.69 |
| SmolLM2-360M, RAG | 19.05 | 28.30 | 28.85 |
| SmolLM2-360M, RAG + few-shot | 19.40 | 27.10 | 27.44 |
| SmolLM2-360M, RAG + Wikidata | 18.30 | 27.10 | 28.01 |
| SmolLM2-360M, right passage forced first | 20.70 | 30.15 | 30.49 |
| Qwen3-0.6B, no context | 0.70 | 3.30 | 5.30 |
| Qwen3-0.6B, RAG | 26.25 | 33.70 | 34.67 |
| Qwen3-0.6B, right passage forced first | 29.40 | 37.80 | 38.51 |

The adapter submitted for the blind set (`...-blind-qwen3-1.7b-finetuned.jsonl`, same gold-answer recipe) scores EM 49.3, subEM 55.8 and METEOR 53.9 on the test set.

</details>

## Find your way around

| Path | Content |
|:--|:--|
| [`Better_Than_C-3PO-Report.pdf`](Better_Than_C-3PO-Report.pdf) | The report: start here |
| [`src/main.ipynb`](src/main.ipynb) | Base models, evaluation, few-shot, judges, Wikidata, plots. [`src/main.py`](src/main.py) is the same pipeline as a script for the cluster |
| [`src/A4_Cineca/`](src/A4_Cineca) | Fine-tuning: teacher data generation and filtering, LoRA training, comparison, RAGAS |
| [`src/A4_Cineca/qwen_rag_gui.py`](src/A4_Cineca/qwen_rag_gui.py) | A small window to question the fine-tuned model by hand |
| [`data/`](data) | Passage rankings from part 1 and the 200 human annotations |
| [`output/json/`](output/json) | Every prediction, as `{query_id, retrieved_chunks, augmented_prompt, generated_answer}` |
| [`output/results/`](output/results) | Scores, kappa, RAGAS |

`all-test` files hold the 2,000 test questions, `blind` files the 1,322 questions without public answers.

## Run it again

Use Python 3.12, the version of the original runs: `qa-metrics` does not install on 3.13.

```bash
pip install -r requirements.txt
cd src        # paths are relative to src/
```

Then open `main.ipynb` and run it from top to bottom: the base models fit on a single GPU. Training and RAGAS ran on the Leonardo cluster at CINECA through the `.slurm.sh` scripts: account, partition and paths inside them are ours and must be changed. The LoRA weights are not in the repository.

The Wikidata experiment calls a public endpoint that asks for a contact in the `User-Agent`: put yours before running it.

## Limits

- The Wikidata gain is measured on 15 questions: read it as a hint.
- The teacher struggled on part of the data, so the distilled adapter saw 3,605 training questions out of 6,800.
- A third adapter, trained to refuse when the passage is missing, learned to refuse too often. The code is here, the results are in the appendix of the report.

## Authors

[Luca Zualdi](https://github.com/Zunza5) and [Andrea Masciarelli](https://github.com/MashaUP), group *Better Than C-3PO*, for the Multilingual Natural Language Processing course at Sapienza University of Rome, 2026. We thank CINECA for the computing time.

Code under the [MIT license](LICENSE). The base models and the dataset keep their own licenses.

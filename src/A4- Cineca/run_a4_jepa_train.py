"""Experimental Qwen3 RAG fine-tuning with LLM-JEPA and SIGReg.

This file is intentionally independent from run_a4_train.py. It consumes the
already filtered KD labels, reconstructs the same RAG prompts, and optimizes:

    L = L_CE + lambda_jepa * ((1 - sigreg_mix) * L_JEPA
                              + sigreg_mix * L_SIGReg)

The JEPA predictor follows LLM-JEPA: the same causal LLM processes optional
predictor tokens appended to the source view. The default is k=0 because this
is the best configuration reported for Qwen3-1.7B on GSM8K in the paper; with
k=0 the predictor is the identity and the final source token is used directly.
"""

from __future__ import annotations

import json
import math
import os
import random
import re
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from datasets import load_from_disk
from peft import LoraConfig, TaskType, get_peft_model
from torch.utils.data import Dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    Trainer,
    TrainerCallback,
    TrainingArguments,
)
from transformers.trainer_utils import get_last_checkpoint

try:
    import lejepa
except ImportError as exc:
    raise SystemExit(
        "[!] Missing dependency 'lejepa'. On a CINECA login node run:\n"
        "    source .venv/bin/activate\n"
        "    uv pip install lejepa\n"
    ) from exc


MODEL_NAME = os.environ.get("A4_JEPA_MODEL", "Qwen/Qwen3-1.7B")
SMOKE_TEST = os.environ.get("A4_JEPA_SMOKE", "0") == "1"
DEFAULT_ADAPTER_NAME = "qwen3-1.7b-rag-lora-jepa-sigreg"
ADAPTER_NAME = os.environ.get(
    "A4_JEPA_ADAPTER_NAME",
    f"{DEFAULT_ADAPTER_NAME}-smoke" if SMOKE_TEST else DEFAULT_ADAPTER_NAME,
)
GROUP_NAME = "Better_Than_C-3PO"
NO_ANSWER_TARGET = "Not present in the provided documents."
SEED = int(os.environ.get("A4_JEPA_SEED", "42"))
K_PREDICTORS = int(os.environ.get("A4_JEPA_K", "0"))
JEPA_LAMBDA = float(os.environ.get("A4_JEPA_LAMBDA", "1.0"))
SIGREG_MIX = float(os.environ.get("A4_JEPA_SIGREG_MIX", "0.01"))
SIGREG_SLICES = int(os.environ.get("A4_JEPA_SIGREG_SLICES", "1024"))
SIGREG_POINTS = int(os.environ.get("A4_JEPA_SIGREG_POINTS", "17"))
MAX_LENGTH = int(os.environ.get("A4_JEPA_MAX_LENGTH", "2048"))
VIEW_MAX_LENGTH = int(os.environ.get("A4_JEPA_VIEW_MAX_LENGTH", "2048"))
COT_MAX_LENGTH = int(os.environ.get("A4_JEPA_COT_MAX_LENGTH", "512"))
NUM_EPOCHS = float(os.environ.get("A4_JEPA_NUM_EPOCHS", "2"))
TRAIN_BATCH_SIZE = int(os.environ.get("A4_JEPA_TRAIN_BATCH_SIZE", "4"))
EVAL_BATCH_SIZE = int(os.environ.get("A4_JEPA_EVAL_BATCH_SIZE", str(TRAIN_BATCH_SIZE)))
GRAD_ACCUM = int(os.environ.get("A4_JEPA_GRAD_ACCUM", "1"))
LEARNING_RATE = float(os.environ.get("A4_JEPA_LEARNING_RATE", "2e-4"))
EVAL_FRACTION = float(os.environ.get("A4_JEPA_EVAL_FRACTION", "0.1"))
EARLY_STOPPING_PATIENCE = int(os.environ.get("A4_JEPA_EARLY_STOPPING_PATIENCE", "10"))
LAYOUT_SEED = int(os.environ.get("A4_JEPA_LAYOUT_SEED", "42"))
NO_ANSWER_AUG_PROB = float(os.environ.get("A4_JEPA_NO_ANSWER_AUG_PROB", "0.25"))
MAX_STEPS = int(os.environ.get("A4_JEPA_MAX_STEPS", "2" if SMOKE_TEST else "-1"))
SMOKE_TRAIN_EXAMPLES = int(os.environ.get("A4_JEPA_SMOKE_TRAIN_EXAMPLES", "32"))
SMOKE_DEV_EXAMPLES = int(os.environ.get("A4_JEPA_SMOKE_DEV_EXAMPLES", "16"))

if K_PREDICTORS < 0 or K_PREDICTORS > 10:
    raise SystemExit("[!] A4_JEPA_K must be between 0 and 10.")
if not 0.0 <= SIGREG_MIX <= 1.0:
    raise SystemExit("[!] A4_JEPA_SIGREG_MIX must be in [0, 1].")
if not 0.0 <= NO_ANSWER_AUG_PROB <= 1.0:
    raise SystemExit("[!] A4_JEPA_NO_ANSWER_AUG_PROB must be in [0, 1].")


def find_project_dir() -> Path:
    override = os.environ.get("PROJECT_DIR")
    candidates = [
        Path(override).expanduser() if override else None,
        Path(__file__).resolve().parents[2],
        Path.cwd(),
    ]
    for candidate in candidates:
        if candidate and (candidate / "data" / "hw2_dataset").exists():
            return candidate.resolve()
    checked = ", ".join(str(p) for p in candidates if p)
    raise SystemExit(f"[!] Could not locate data/hw2_dataset. Checked: {checked}")


PROJECT_DIR = find_project_dir()
DATASET_PATH = PROJECT_DIR / "data" / "hw2_dataset"
OUTPUT_DIR = PROJECT_DIR / "output"
MODELS_DIR = OUTPUT_DIR / "models"
JSON_DIR = OUTPUT_DIR / "json"
SCRATCH = os.environ.get("SCRATCH")
TEACHER_JSON_DIR = (
    Path(SCRATCH) / "mnlp_hw2" / "output" / "json" if SCRATCH else JSON_DIR
)
TRAIN_TEACHER_PATH = Path(
    os.environ.get(
        "A4_JEPA_TRAIN_TEACHER_PATH",
        TEACHER_JSON_DIR
        / f"{GROUP_NAME}-train-mimo-v2-flash-Q4_K_M-llamacpp-teacher-filtered-teacher-only-thinking.jsonl",
    )
)
DEV_TEACHER_PATH = Path(
    os.environ.get(
        "A4_JEPA_DEV_TEACHER_PATH",
        TEACHER_JSON_DIR
        / f"{GROUP_NAME}-dev-mimo-v2-flash-Q4_K_M-llamacpp-teacher-filtered-teacher-only-thinking.jsonl",
    )
)
TRAIN_RANKINGS_PATH = Path(
    os.environ.get(
        "A4_JEPA_TRAIN_RANKINGS_PATH",
        JSON_DIR / f"{GROUP_NAME}-train-all-MiniLM-L6-v2-mnrl.jsonl",
    )
)
DEV_RANKINGS_PATH = Path(
    os.environ.get(
        "A4_JEPA_DEV_RANKINGS_PATH",
        JSON_DIR / f"{GROUP_NAME}-dev-all-MiniLM-L6-v2-mnrl.jsonl",
    )
)
CHECKPOINT_DIR = MODELS_DIR / f"{ADAPTER_NAME}-checkpoints"
ADAPTER_DIR = MODELS_DIR / ADAPTER_NAME


random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)


def is_main_process() -> bool:
    return not dist.is_available() or not dist.is_initialized() or dist.get_rank() == 0


def log(message: str) -> None:
    if is_main_process():
        print(message, flush=True)


def require_file(path: Path, label: str) -> None:
    if not path.is_file():
        raise SystemExit(f"[!] Missing {label}: {path}")


def load_rankings(path: Path) -> dict[str, list[int]]:
    require_file(path, "retriever rankings")
    rankings: dict[str, list[int]] = {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            record = json.loads(line)
            if "query_id" in record:
                query_id = str(record["query_id"])
                values = record.get("retrieved_chunks") or record.get("ranked_indices") or record.get("indices") or []
                rankings[query_id] = [int(value) for value in values]
            else:
                for query_id, values in record.items():
                    rankings[str(query_id)] = [int(value) for value in values]
    return rankings


def load_teacher_records(path: Path) -> dict[tuple[str, str], dict[str, Any]]:
    require_file(path, "filtered KD labels")
    records: dict[tuple[str, str], dict[str, Any]] = {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            record = json.loads(line)
            kind = str(record.get("kind", "gold_context"))
            key = (str(record["query_id"]), kind)
            if key in records:
                raise SystemExit(f"[!] Duplicate teacher record: query_id={key[0]}, kind={kind}")
            records[key] = record
    return records


def extract_cot(target: str) -> str:
    match = re.search(r"<think>\s*(.*?)\s*</think>", target, flags=re.DOTALL | re.IGNORECASE)
    return match.group(1).strip() if match else ""


def edge_reorder(items: list[str]) -> list[str]:
    return [items[0], items[2], items[1]] if len(items) >= 3 else list(items)


def retriever_negatives(row: dict[str, Any], ranked_indices: list[int]) -> list[str]:
    candidates = list(row["candidate_chunks"])
    gold_chunk = str(row["answer"])
    gold_idx = row.get("answer_pos")
    negatives: list[str] = []
    seen = {gold_chunk}
    for raw_idx in ranked_indices:
        idx = int(raw_idx)
        if idx < 0 or idx >= len(candidates):
            continue
        if gold_idx is not None and idx == int(gold_idx):
            continue
        chunk = str(candidates[idx])
        if chunk in seen:
            continue
        negatives.append(chunk)
        seen.add(chunk)
    return negatives


def build_rag_prompt(query: str, chunks: list[str]) -> str:
    chunks = list(chunks) + [""] * (3 - len(chunks))
    return f"""You are a precise question answering assistant. Read the information below and answer the question with a very short phrase, name, date, or number. Do not write full sentences. Do not repeat the question. Provide only the direct answer. If the answer is not present in the information, reply exactly: {NO_ANSWER_TARGET}

Information:
1. {chunks[0]}
2. {chunks[1]}
3. {chunks[2]}

Question: {query}
Answer:"""


def apply_chat_template(tokenizer, messages, *, add_generation_prompt: bool) -> str:
    try:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
            enable_thinking=True,
        )
    except TypeError:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
        )


def build_examples(
    rows: list[dict[str, Any]],
    rankings: dict[str, list[int]],
    teacher_records: dict[tuple[str, str], dict[str, Any]],
    split: str,
) -> list[dict[str, str]]:
    examples: list[dict[str, str]] = []
    skipped = Counter()

    for row in rows:
        query_id = str(row["query_id"])
        rng = random.Random(f"{LAYOUT_SEED}:{split}:{query_id}")
        ranked = rankings.get(query_id)
        if not ranked:
            skipped["missing_rankings"] += 1
            continue
        negatives = retriever_negatives(row, ranked)
        if len(negatives) < 3:
            skipped["insufficient_negatives"] += 1
            continue

        gold_record = teacher_records.get((query_id, "gold_context"))
        if gold_record:
            target = str(gold_record.get("target", "")).strip()
            cot = extract_cot(target)
            if target and cot:
                layouts = [
                    [str(row["answer"]), negatives[0], negatives[1]],
                    [negatives[0], negatives[1], str(row["answer"])],
                    [negatives[0], str(row["answer"]), negatives[1]],
                ]
                chunks = edge_reorder(layouts[rng.randrange(len(layouts))])
                examples.append(
                    {
                        "query_id": query_id,
                        "kind": "gold_context",
                        "query": str(row["query"]),
                        "chunks": chunks,
                        "rag_prompt": build_rag_prompt(str(row["query"]), chunks),
                        "target": target,
                        "cot": cot,
                    }
                )
            else:
                skipped["gold_missing_cot"] += 1

        negative_record = teacher_records.get((query_id, "negative_only"))
        # Reproduce the final KD RNG sequence exactly. Its disabled position
        # augmentation still evaluated rng.random() before the no-answer test,
        # so consume the same draw even though no extra position is generated.
        if split == "train":
            rng.random()

        # The following draw selects 25% of eligible teacher no-answer labels.
        # Dev has no augmentation.
        use_negative = (
            split == "train"
            and gold_record is not None
            and negative_record is not None
            and rng.random() < NO_ANSWER_AUG_PROB
        )
        if use_negative:
            target = str(negative_record.get("target", "")).strip()
            cot = extract_cot(target)
            if target and cot:
                examples.append(
                    {
                        "query_id": query_id,
                        "kind": "negative_only",
                        "query": str(row["query"]),
                        "chunks": edge_reorder(negatives[:3]),
                        "rag_prompt": build_rag_prompt(str(row["query"]), edge_reorder(negatives[:3])),
                        "target": target,
                        "cot": cot,
                    }
                )
            else:
                skipped["negative_missing_cot"] += 1

    counts = Counter(example["kind"] for example in examples)
    log(f"[*] Built {len(examples)} {split} JEPA examples: {dict(counts)}")
    if skipped:
        log(f"[*] Skipped {split} rows: {dict(skipped)}")
    if not examples:
        raise SystemExit(f"[!] No usable {split} JEPA examples were built.")
    return examples


class TokenizedExamples(Dataset):
    def __init__(self, examples: list[dict[str, Any]], tokenizer) -> None:
        self.items = [self._tokenize(example, tokenizer) for example in examples]

    @staticmethod
    def _balanced_slice(token_ids: list[int], length: int) -> list[int]:
        if len(token_ids) <= length:
            return token_ids
        if length <= 1:
            return token_ids[:length]
        head = (length + 1) // 2
        return token_ids[:head] + token_ids[-(length - head):]

    @classmethod
    def _fit_rag_prompt(cls, example: dict[str, Any], tokenizer, token_budget: int) -> str:
        """Fit all three documents into a source-token budget.

        The budget is shared across chunks. Short chunks donate their unused
        allocation to longer chunks, and every truncated chunk retains both
        its beginning and end instead of dropping an entire RAG position.
        """
        query = str(example["query"])
        chunks = [str(chunk) for chunk in example["chunks"]]

        def rendered_length(candidate_chunks: list[str]) -> int:
            prompt = build_rag_prompt(query, candidate_chunks)
            text = apply_chat_template(
                tokenizer,
                [{"role": "user", "content": prompt}],
                add_generation_prompt=True,
            )
            if K_PREDICTORS:
                text += "".join(
                    f"<|jepa_predictor_{idx}|>" for idx in range(1, K_PREDICTORS + 1)
                )
            return len(tokenizer(text, add_special_tokens=False)["input_ids"])

        if rendered_length(chunks) <= token_budget:
            return build_rag_prompt(query, chunks)

        chunk_tokens = [tokenizer(chunk, add_special_tokens=False)["input_ids"] for chunk in chunks]
        overhead = rendered_length(["", "", ""])
        available = max(3, token_budget - overhead - 8)

        for _ in range(8):
            allocations = [0] * len(chunk_tokens)
            remaining = available
            active = {idx for idx, ids in enumerate(chunk_tokens) if ids}
            while remaining > 0 and active:
                share = max(1, remaining // len(active))
                progressed = False
                for idx in list(active):
                    capacity = len(chunk_tokens[idx]) - allocations[idx]
                    take = min(capacity, share, remaining)
                    allocations[idx] += take
                    remaining -= take
                    progressed = progressed or take > 0
                    if allocations[idx] >= len(chunk_tokens[idx]):
                        active.remove(idx)
                    if remaining == 0:
                        break
                if not progressed:
                    break

            fitted_chunks = [
                tokenizer.decode(
                    cls._balanced_slice(ids, allocation),
                    skip_special_tokens=True,
                    clean_up_tokenization_spaces=False,
                )
                for ids, allocation in zip(chunk_tokens, allocations)
            ]
            fitted_length = rendered_length(fitted_chunks)
            if fitted_length <= token_budget:
                return build_rag_prompt(query, fitted_chunks)
            available = max(3, available - (fitted_length - token_budget) - 4)

        raise ValueError(
            f"Could not fit three RAG chunks into {token_budget} source tokens "
            f"for query_id={example['query_id']}"
        )

    @classmethod
    def _tokenize(cls, example: dict[str, Any], tokenizer) -> dict[str, list[int]]:
        # Reserve space for the complete KD continuation first, then shrink the
        # three documents proportionally if the combined sequence is too long.
        target_text = apply_chat_template(
            tokenizer,
            [{"role": "assistant", "content": example["target"]}],
            add_generation_prompt=False,
        )
        target_reserve = len(tokenizer(target_text, add_special_tokens=False)["input_ids"])
        source_budget = min(VIEW_MAX_LENGTH, max(128, MAX_LENGTH - target_reserve))
        rag_prompt = cls._fit_rag_prompt(example, tokenizer, source_budget)

        user_messages = [{"role": "user", "content": rag_prompt}]
        full_messages = user_messages + [{"role": "assistant", "content": example["target"]}]
        cot_messages = [{"role": "assistant", "content": example["cot"]}]

        prompt_text = apply_chat_template(tokenizer, user_messages, add_generation_prompt=True)
        full_text = apply_chat_template(tokenizer, full_messages, add_generation_prompt=False)
        source_text = prompt_text
        if K_PREDICTORS:
            source_text += "".join(f"<|jepa_predictor_{idx}|>" for idx in range(1, K_PREDICTORS + 1))
        cot_text = apply_chat_template(tokenizer, cot_messages, add_generation_prompt=False)

        # Tokenize before truncation so the assistant continuation can never be
        # removed by a long RAG prompt. The original A4 tokenizer truncated the
        # concatenated sequence from the right, which can leave every label at
        # -100 when the three retrieved documents fill the context window.
        full = tokenizer(full_text, truncation=False, add_special_tokens=False)
        prompt = tokenizer(prompt_text, truncation=False, add_special_tokens=False)
        source = tokenizer(source_text, truncation=False, add_special_tokens=False)
        cot = tokenizer(cot_text, truncation=True, max_length=COT_MAX_LENGTH, add_special_tokens=False)

        full_ids = list(full["input_ids"])
        prompt_length = min(len(prompt["input_ids"]), len(full_ids))
        prompt_ids = full_ids[:prompt_length]
        continuation_ids = full_ids[prompt_length:]
        if not continuation_ids:
            raise ValueError(f"Assistant target was truncated completely for query_id={example['query_id']}")

        # Keep both the beginning and end if an unusually long teacher target
        # alone exceeds the context. This preserves its reasoning setup, final
        # answer, and EOS while reserving at least one source token.
        max_continuation = max(1, MAX_LENGTH - 1)
        if len(continuation_ids) > max_continuation:
            head = max_continuation // 2
            continuation_ids = continuation_ids[:head] + continuation_ids[-(max_continuation - head):]

        prompt_budget = MAX_LENGTH - len(continuation_ids)
        if len(prompt_ids) > prompt_budget:
            # The tail contains the question and the final retrieved document.
            # Source-view truncation below follows the same convention.
            prompt_ids = prompt_ids[-prompt_budget:]

        input_ids = prompt_ids + continuation_ids
        labels = [-100] * len(prompt_ids) + continuation_ids
        attention_mask = [1] * len(input_ids)

        source_ids = list(source["input_ids"])
        if len(source_ids) > VIEW_MAX_LENGTH:
            source_ids = source_ids[-VIEW_MAX_LENGTH:]
        source_attention_mask = [1] * len(source_ids)
        
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
            "source_input_ids": source_ids,
            "source_attention_mask": source_attention_mask,
            "cot_input_ids": cot["input_ids"],
            "cot_attention_mask": cot["attention_mask"],
        }

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int) -> dict[str, list[int]]:
        return self.items[index]


class JEPACollator:
    def __init__(self, tokenizer, pad_to_multiple_of: int = 8) -> None:
        self.tokenizer = tokenizer
        self.pad_to_multiple_of = pad_to_multiple_of

    def _pad(self, features: list[dict[str, list[int]]], prefix: str = "") -> dict[str, torch.Tensor]:
        ids_key = f"{prefix}input_ids"
        mask_key = f"{prefix}attention_mask"
        return self.tokenizer.pad(
            {
                "input_ids": [feature[ids_key] for feature in features],
                "attention_mask": [feature[mask_key] for feature in features],
            },
            padding=True,
            pad_to_multiple_of=self.pad_to_multiple_of,
            return_tensors="pt",
        )

    def __call__(self, features: list[dict[str, list[int]]]) -> dict[str, torch.Tensor]:
        full = self._pad(features)
        max_length = full["input_ids"].shape[1]
        labels = torch.full((len(features), max_length), -100, dtype=torch.long)
        for row, feature in enumerate(features):
            labels[row, : len(feature["labels"])] = torch.tensor(feature["labels"], dtype=torch.long)
        source = self._pad(features, "source_")
        cot = self._pad(features, "cot_")
        return {
            "input_ids": full["input_ids"],
            "attention_mask": full["attention_mask"],
            "labels": labels,
            "source_input_ids": source["input_ids"],
            "source_attention_mask": source["attention_mask"],
            "cot_input_ids": cot["input_ids"],
            "cot_attention_mask": cot["attention_mask"],
        }


def pad_to_same_length(
    input_ids_a: torch.Tensor,
    attention_a: torch.Tensor,
    input_ids_b: torch.Tensor,
    attention_b: torch.Tensor,
    pad_token_id: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    target_length = max(input_ids_a.shape[1], input_ids_b.shape[1])

    def right_pad(tensor: torch.Tensor, value: int) -> torch.Tensor:
        return F.pad(tensor, (0, target_length - tensor.shape[1]), value=value)

    return (
        right_pad(input_ids_a, pad_token_id),
        right_pad(attention_a, 0),
        right_pad(input_ids_b, pad_token_id),
        right_pad(attention_b, 0),
    )


class JEPAWithSIGRegTrainer(Trainer):
    def __init__(self, *args, pad_token_id: int, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.pad_token_id = int(pad_token_id)
        self.sigreg = lejepa.multivariate.SlicingUnivariateTest(
            # Current GitHub API uses n_points (the README previously showed
            # num_points, which is not accepted by the installed revision).
            univariate_test=lejepa.univariate.EppsPulley(n_points=SIGREG_POINTS),
            num_slices=SIGREG_SLICES,
        )
        self._last_component_log_step = -1

    @staticmethod
    def _last_embedding(hidden_states: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        indices = attention_mask.long().sum(dim=1).sub(1).clamp_min(0)
        rows = torch.arange(hidden_states.shape[0], device=hidden_states.device)
        return hidden_states[rows, indices]

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        source_ids = inputs.pop("source_input_ids")
        source_mask = inputs.pop("source_attention_mask")
        cot_ids = inputs.pop("cot_input_ids")
        cot_mask = inputs.pop("cot_attention_mask")

        lm_outputs = model(**inputs, use_cache=False)
        lm_loss = lm_outputs.loss

        source_ids, source_mask, cot_ids, cot_mask = pad_to_same_length(
            source_ids,
            source_mask,
            cot_ids,
            cot_mask,
            self.pad_token_id,
        )
        view_ids = torch.cat([source_ids, cot_ids], dim=0)
        view_mask = torch.cat([source_mask, cot_mask], dim=0)
        view_outputs = model(
            input_ids=view_ids,
            attention_mask=view_mask,
            output_hidden_states=True,
            use_cache=False,
            return_dict=True,
        )
        hidden = view_outputs.hidden_states[-1]
        batch_size = source_ids.shape[0]
        source_embedding = self._last_embedding(hidden[:batch_size], source_mask)
        cot_embedding = self._last_embedding(hidden[batch_size:], cot_mask)

        jepa_loss = 1.0 - F.cosine_similarity(source_embedding, cot_embedding, dim=-1).mean()
        # EppsPulley from the official LeJEPA package already performs its own
        # differentiable DDP all-reduce and world-size scaling. Passing manually
        # all-gathered embeddings here would count every sample four times.
        source_for_sigreg = source_embedding.float()
        cot_for_sigreg = cot_embedding.float()
        self.sigreg = self.sigreg.to(source_for_sigreg.device)
        sigreg_loss = 0.5 * (
            self.sigreg(source_for_sigreg) + self.sigreg(cot_for_sigreg)
        )
        latent_loss = (1.0 - SIGREG_MIX) * jepa_loss + SIGREG_MIX * sigreg_loss
        total_loss = lm_loss + JEPA_LAMBDA * latent_loss

        if (
            model.training
            and self.state.global_step % max(1, self.args.logging_steps) == 0
            and self.state.global_step != self._last_component_log_step
            and self.is_world_process_zero()
        ):
            print(
                "[JEPA] "
                f"step={self.state.global_step} lm={lm_loss.detach().float().item():.6f} "
                f"jepa={jepa_loss.detach().float().item():.6f} "
                f"sigreg={sigreg_loss.detach().float().item():.6f} "
                f"total={total_loss.detach().float().item():.6f}",
                flush=True,
            )
            self._last_component_log_step = self.state.global_step

        return (total_loss, lm_outputs) if return_outputs else total_loss


class StatelessEarlyStoppingCallback(TrainerCallback):
    def __init__(self, patience: int) -> None:
        self.patience = int(patience)
        self.best: float | None = None
        self.bad_evals = 0

    def on_evaluate(self, args, state, control, metrics=None, **kwargs):
        value = (metrics or {}).get(args.metric_for_best_model or "eval_loss")
        if value is None:
            return control
        if self.best is None or value < self.best:
            self.best = float(value)
            self.bad_evals = 0
        else:
            self.bad_evals += 1
            if is_main_process():
                print(
                    f"[*] JEPA early stopping: eval_loss={value:.6f}, best={self.best:.6f}, "
                    f"bad_evals={self.bad_evals}/{self.patience}",
                    flush=True,
                )
            if self.bad_evals >= self.patience:
                control.should_training_stop = True
        return control


def main() -> None:
    if not torch.cuda.is_available():
        raise SystemExit("[!] CUDA is required for this JEPA experiment.")

    for path, label in [
        (TRAIN_TEACHER_PATH, "train KD labels"),
        (DEV_TEACHER_PATH, "dev KD labels"),
        (TRAIN_RANKINGS_PATH, "train rankings"),
        (DEV_RANKINGS_PATH, "dev rankings"),
    ]:
        require_file(path, label)

    log(f"[*] Project: {PROJECT_DIR}")
    log(f"[*] Model: {MODEL_NAME}")
    log(f"[*] Adapter: {ADAPTER_DIR}")
    log(f"[*] LLM-JEPA: k={K_PREDICTORS}, lambda={JEPA_LAMBDA}")
    log(f"[*] No-answer augmentation probability: {NO_ANSWER_AUG_PROB}")
    log(
        f"[*] SIGReg: mix={SIGREG_MIX}, slices={SIGREG_SLICES}, "
        f"Epps-Pulley points={SIGREG_POINTS}"
    )
    log(f"[*] Distributed world size: {os.environ.get('WORLD_SIZE', '1')}")

    dataset = load_from_disk(str(DATASET_PATH))
    train_rows = list(dataset["train"])
    dev_rows = list(dataset["dev"])
    train_examples = build_examples(
        train_rows,
        load_rankings(TRAIN_RANKINGS_PATH),
        load_teacher_records(TRAIN_TEACHER_PATH),
        "train",
    )
    dev_examples = build_examples(
        dev_rows,
        load_rankings(DEV_RANKINGS_PATH),
        load_teacher_records(DEV_TEACHER_PATH),
        "dev",
    )
    if SMOKE_TEST:
        train_examples = train_examples[:SMOKE_TRAIN_EXAMPLES]
        dev_examples = dev_examples[:SMOKE_DEV_EXAMPLES]
        log(
            f"[*] SMOKE TEST enabled: train={len(train_examples)}, "
            f"dev={len(dev_examples)}, max_steps={MAX_STEPS}"
        )

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, padding_side="right")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    predictor_tokens = [f"<|jepa_predictor_{idx}|>" for idx in range(1, K_PREDICTORS + 1)]
    added_tokens = tokenizer.add_special_tokens({"additional_special_tokens": predictor_tokens}) if predictor_tokens else 0

    train_dataset = TokenizedExamples(train_examples, tokenizer)
    eval_dataset = TokenizedExamples(dev_examples, tokenizer)
    steps_per_epoch = max(
        1,
        math.ceil(
            len(train_dataset)
            / max(1, TRAIN_BATCH_SIZE * GRAD_ACCUM * int(os.environ.get("WORLD_SIZE", "1")))
        ),
    )
    eval_steps = 1 if SMOKE_TEST else max(1, round(steps_per_epoch * EVAL_FRACTION))
    log(
        f"[*] Schedule: train={len(train_dataset)}, dev={len(eval_dataset)}, "
        f"epochs={NUM_EPOCHS}, steps/epoch~{steps_per_epoch}, eval every {eval_steps} steps"
    )

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        use_cache=False,
        low_cpu_mem_usage=True,
    )
    if added_tokens:
        model.resize_token_embeddings(len(tokenizer))
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    model = get_peft_model(
        model,
        LoraConfig(
            r=8,
            lora_alpha=16,
            lora_dropout=0.05,
            bias="none",
            task_type=TaskType.CAUSAL_LM,
            target_modules=[
                "q_proj",
                "k_proj",
                "v_proj",
                "o_proj",
                "gate_proj",
                "up_proj",
                "down_proj",
            ],
        ),
    )
    if is_main_process():
        model.print_trainable_parameters()

    training_args = TrainingArguments(
        output_dir=str(CHECKPOINT_DIR),
        per_device_train_batch_size=TRAIN_BATCH_SIZE,
        per_device_eval_batch_size=EVAL_BATCH_SIZE,
        gradient_accumulation_steps=GRAD_ACCUM,
        learning_rate=LEARNING_RATE,
        num_train_epochs=NUM_EPOCHS,
        max_steps=MAX_STEPS,
        bf16=True,
        fp16=False,
        optim="adamw_torch",
        logging_steps=10,
        eval_strategy="steps",
        eval_steps=eval_steps,
        save_strategy="steps",
        save_steps=eval_steps,
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        report_to="none",
        remove_unused_columns=False,
        ddp_find_unused_parameters=False,
        seed=SEED,
        data_seed=SEED,
    )
    trainer = JEPAWithSIGRegTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=JEPACollator(tokenizer),
        pad_token_id=tokenizer.pad_token_id,
        callbacks=[StatelessEarlyStoppingCallback(EARLY_STOPPING_PATIENCE)],
    )

    last_checkpoint = get_last_checkpoint(str(CHECKPOINT_DIR)) if CHECKPOINT_DIR.is_dir() else None
    log(f"[*] Resume checkpoint: {last_checkpoint or '<none>'}")
    trainer.train(resume_from_checkpoint=last_checkpoint)
    trainer.save_model(str(ADAPTER_DIR))

    if trainer.is_world_process_zero():
        tokenizer.save_pretrained(str(ADAPTER_DIR))
        metadata = {
            "method": "LLM-JEPA + SIGReg",
            "smoke_test": SMOKE_TEST,
            "model": MODEL_NAME,
            "adapter": ADAPTER_NAME,
            "k_predictors": K_PREDICTORS,
            "k_selection": "Best Qwen3-1.7B GSM8K configuration reported in LLM-JEPA",
            "jepa_lambda": JEPA_LAMBDA,
            "sigreg_mix": SIGREG_MIX,
            "sigreg_slices": SIGREG_SLICES,
            "sigreg_points": SIGREG_POINTS,
            "no_answer_aug_prob": NO_ANSWER_AUG_PROB,
            "train_examples": len(train_dataset),
            "dev_examples": len(eval_dataset),
            "train_teacher_path": str(TRAIN_TEACHER_PATH),
            "dev_teacher_path": str(DEV_TEACHER_PATH),
        }
        ADAPTER_DIR.mkdir(parents=True, exist_ok=True)
        with (ADAPTER_DIR / "jepa_config.json").open("w", encoding="utf-8") as handle:
            json.dump(metadata, handle, indent=2)
        log(f"[*] Saved JEPA adapter and metadata to: {ADAPTER_DIR}")


if __name__ == "__main__":
    main()

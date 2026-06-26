import os
import gc
import json
import re
import time
import random
import sys
import numpy as np
import torch
from datasets import load_from_disk, Dataset
from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer, TrainingArguments, Trainer, DataCollatorForSeq2Seq, TrainerCallback
from transformers.trainer_utils import get_last_checkpoint
from peft import LoraConfig, get_peft_model, TaskType, PeftModel
from nltk.translate.meteor_score import meteor_score
from nltk.tokenize import word_tokenize
from bert_score import score
from tqdm import tqdm

MODEL_NAME = "Qwen/Qwen3-1.7B"
MODEL_SLUG = "qwen3-1.7b"
MODEL_STEM = "qwen3_1_7b"
MODEL_METRIC_KEY_BASE = "Qwen3_1_7B_PreFineTune"
MODEL_METRIC_KEY_FT = "Qwen3_1_7B_Finetuned"
MODEL_LABEL_BASE = "Qwen3-1.7B Pre-Fine-Tune"
MODEL_LABEL_FT = "Qwen3-1.7B Fine-Tuned"

# One script trains the three A4 variants used in the report. The tag controls
# the supervision source and whether Qwen's thinking template is enabled:
# - gold: official short answer only, no thinking supervision.
# - gold-thinking: official short answer with thinking mode enabled plus
#   negative-only augmentation, but no teacher reasoning labels.
# - kd: teacher-generated reasoning + final answer; rows missing teacher labels
#   are skipped so the adapter is not silently trained as a gold-answer model.
RUN_TYPE = os.environ.get("A4_RUN_TYPE", "kd").strip().lower().replace("_", "-")
RUN_TYPE_CONFIGS = {
    "gold": {
        "adapter_name": "qwen3-1.7b-rag-lora",
        "teacher_distillation_path": "",
        "dev_teacher_distillation_path": "",
        "skip_missing_teacher_targets": False,
        "train_enable_thinking": False,
        "no_answer_aug_prob": 0.0,
    },
    "gold-thinking": {
        "adapter_name": "qwen3-1.7b-rag-lora-gold-thinking",
        "teacher_distillation_path": "",
        "dev_teacher_distillation_path": "",
        "skip_missing_teacher_targets": False,
        "train_enable_thinking": True,
        "no_answer_aug_prob": 0.25,
    },
    "kd": {
        "adapter_name": "qwen3-1.7b-rag-lora-teacher-only",
        "teacher_distillation_path": None,
        "dev_teacher_distillation_path": None,
        "skip_missing_teacher_targets": True,
        "train_enable_thinking": True,
        "no_answer_aug_prob": 0.0,
    },
}
if RUN_TYPE not in RUN_TYPE_CONFIGS:
    raise SystemExit(
        f"[!] Unknown A4_RUN_TYPE={RUN_TYPE!r}. Use one of: "
        f"{', '.join(sorted(RUN_TYPE_CONFIGS))}."
    )
RUN_TYPE_CONFIG = RUN_TYPE_CONFIGS[RUN_TYPE]
ADAPTER_NAME = os.environ.get("A4_ADAPTER_NAME", RUN_TYPE_CONFIG["adapter_name"])

# Set random seeds
random.seed(42)
np.random.seed(42)
torch.manual_seed(42)

# ============================================================
# CINECA PREFLIGHT CHECKS (fail fast BEFORE burning GPU hours)
# Compute nodes have NO internet access (CINECA slides 9-10):
# everything needed at runtime must already be cached locally.
# Pre-download ONCE on a LOGIN node (which has internet):
#   python -c "import nltk; [nltk.download(p) for p in ['punkt','punkt_tab','wordnet','omw-1.4']]"
#   huggingface-cli download Qwen/Qwen3-1.7B
#   huggingface-cli download roberta-large
# and make sure HF_HOME / NLTK_DATA point to SCRATCH (see SLURM script).
# ============================================================
def preflight_checks():
    import nltk

    def nltk_resource_available(paths):
        for path in paths:
            try:
                nltk.data.find(path)
                return True
            except LookupError:
                continue
        return False

    # 1) NLTK corpora required by word_tokenize / meteor_score in the
    #    evaluation phase (which runs AFTER training).
    required_nltk = [
        (("tokenizers/punkt",), "punkt"),
        (("tokenizers/punkt_tab",), "punkt_tab"),  # required by nltk >= 3.8.2
        (("corpora/wordnet", "corpora/wordnet.zip"), "wordnet"),
        (("corpora/omw-1.4", "corpora/omw-1.4.zip"), "omw-1.4"),
    ]
    for resource_paths, pkg in required_nltk:
        if nltk_resource_available(resource_paths):
            continue
        # Attempt download (works on login nodes; fails offline on compute nodes)
        try:
            nltk.download(pkg, quiet=True)
            if not nltk_resource_available(resource_paths):
                raise LookupError
        except LookupError:
            raise SystemExit(
                f"[PREFLIGHT FAILED] NLTK resource '{pkg}' is missing and cannot be "
                f"downloaded (compute nodes are offline).\n"
                f"Fix: on a CINECA LOGIN node run:\n"
                f"  export NLTK_DATA=$SCRATCH/nltk_data\n"
                f"  python -c \"import nltk; nltk.download('{pkg}')\"\n"
                f"and keep NLTK_DATA exported in the SLURM script."
            )
    # 2) The Qwen3 model and BERTScore model must be resolvable offline.
    try:
        from transformers import AutoConfig
        from transformers import AutoTokenizer as _PreflightTokenizer
        AutoConfig.from_pretrained(MODEL_NAME)
        _PreflightTokenizer.from_pretrained(MODEL_NAME)
        AutoConfig.from_pretrained("roberta-large")
        _PreflightTokenizer.from_pretrained("roberta-large")
    except Exception as exc:
        raise SystemExit(
            f"[PREFLIGHT FAILED] '{MODEL_NAME}' or 'roberta-large' is not in the "
            f"local HuggingFace cache and cannot be downloaded offline ({exc}).\n"
            "Fix: on a CINECA LOGIN node run:\n"
            "  export HF_HOME=$SCRATCH/hf_cache\n"
            f"  huggingface-cli download {MODEL_NAME}\n"
            "  huggingface-cli download roberta-large\n"
            "and keep HF_HOME exported in the SLURM script."
        )
    print(f"[*] Preflight checks passed: NLTK data, {MODEL_NAME}, and roberta-large are available locally.")

preflight_checks()


class StatelessEarlyStoppingCallback(TrainerCallback):
    """Early stopping without Trainer callback-state serialization.

    Some Transformers builds can crash while saving checkpoints if the built-in
    EarlyStoppingCallback state is not present in trainer_state.json during a
    resumed run. This callback keeps the same eval-loss stopping behavior for
    the current run, while leaving checkpoint state serialization alone.
    """

    def __init__(self, patience, threshold=0.0):
        self.patience = int(patience)
        self.threshold = float(threshold)
        self.best_metric = None
        self.bad_evals = 0

    def on_evaluate(self, args, state, control, metrics=None, **kwargs):
        metrics = metrics or {}
        metric_name = args.metric_for_best_model or "eval_loss"
        metric_value = metrics.get(metric_name)
        if metric_value is None:
            return control

        if self.best_metric is None or metric_value < self.best_metric - self.threshold:
            self.best_metric = metric_value
            self.bad_evals = 0
            return control

        self.bad_evals += 1
        print(
            f"[*] Early stopping watch: {metric_name}={metric_value:.6g}, "
            f"best={self.best_metric:.6g}, bad_evals={self.bad_evals}/{self.patience}",
            flush=True,
        )
        if self.bad_evals >= self.patience:
            print("[*] Early stopping triggered.", flush=True)
            control.should_training_stop = True
        return control

NUM_TRAIN_EPOCHS = float(os.environ.get("A4_NUM_TRAIN_EPOCHS", "2"))
MAX_LENGTH = int(os.environ.get("A4_MAX_LENGTH", "1024"))
NO_ANSWER_TARGET = os.environ.get("A4_NO_ANSWER_TARGET", "Not present in the provided documents.")
TEACHER_LAYOUT_SEED = int(os.environ.get("A4_TEACHER_LAYOUT_SEED", "42"))
INFERENCE_ENABLE_THINKING = os.environ.get("A4_INFERENCE_ENABLE_THINKING", "0") == "1"
INFERENCE_MAX_NEW_TOKENS = int(
    os.environ.get("A4_INFERENCE_MAX_NEW_TOKENS", "256" if INFERENCE_ENABLE_THINKING else "50")
)
INFERENCE_BATCH_SIZE = int(os.environ.get("A4_INFERENCE_BATCH_SIZE", "64"))
TRAIN_BATCH_SIZE = int(os.environ.get("A4_TRAIN_BATCH_SIZE", "8"))
EVAL_BATCH_SIZE = int(os.environ.get("A4_EVAL_BATCH_SIZE", str(TRAIN_BATCH_SIZE)))
GRADIENT_ACCUMULATION_STEPS = int(os.environ.get("A4_GRADIENT_ACCUMULATION_STEPS", "2"))
EVAL_FRACTION_OF_EPOCH = float(os.environ.get("A4_EVAL_FRACTION_OF_EPOCH", "0.1"))
EARLY_STOPPING_PATIENCE = int(os.environ.get("A4_EARLY_STOPPING_PATIENCE", "3"))

# Paths and Config
current_dir = os.path.dirname(os.path.abspath(__file__))
root_dir = os.path.abspath(os.path.join(current_dir, ".."))
data_dir = os.path.join(root_dir, "data")
save_path = os.path.normpath(os.path.join(data_dir, "hw2_dataset"))
output_dir = os.path.join(root_dir, "output")
models_dir = os.path.join(output_dir, "models")
training_checkpoints_dir = os.path.join(models_dir, f"{MODEL_SLUG}-training-checkpoints-{ADAPTER_NAME}")
json_dir = os.path.join(output_dir, "json")
results_dir = os.path.join(output_dir, "results")
group_name = "Better_Than_C-3PO"
master_metrics_path = os.path.join(output_dir, f"{group_name}-all-metrics-report.txt")
train_retriever_path = os.environ.get(
    "A4_TRAIN_RETRIEVER_PATH",
    os.path.join(json_dir, f"{group_name}-train-all-MiniLM-L6-v2-mnrl.jsonl")
)
dev_retriever_path = os.environ.get(
    "A4_DEV_RETRIEVER_PATH",
    os.path.join(json_dir, f"{group_name}-dev-all-MiniLM-L6-v2-mnrl.jsonl")
)
retriever_model_path = os.environ.get(
    "A4_RETRIEVER_MODEL_PATH",
    os.path.join(models_dir, "minilm-all-nli-mnrl")
)
retriever_batch_size = int(os.environ.get("A4_RETRIEVER_BATCH_SIZE", "1024"))
retriever_max_length = int(os.environ.get("A4_RETRIEVER_MAX_LENGTH", "256"))

# Teacher labels are large, so on CINECA they live on SCRATCH. For local runs
# without SCRATCH, fall back to the project output/json directory.
scratch_dir = os.environ.get("SCRATCH")
teacher_json_dir = os.path.join(scratch_dir, "mnlp_hw2", "output", "json") if scratch_dir else json_dir
kd_train_teacher_path = os.path.join(
    teacher_json_dir,
    "Better_Than_C-3PO-train-mimo-v2-flash-Q4_K_M-llamacpp-teacher-filtered-teacher-only-thinking.jsonl",
)
kd_dev_teacher_path = os.path.join(
    teacher_json_dir,
    "Better_Than_C-3PO-dev-mimo-v2-flash-Q4_K_M-llamacpp-teacher-filtered-teacher-only-thinking.jsonl",
)

teacher_distillation_path = RUN_TYPE_CONFIG["teacher_distillation_path"]
dev_teacher_distillation_path = RUN_TYPE_CONFIG["dev_teacher_distillation_path"]
# None means "use the canonical KD teacher files"; empty string means "no
# teacher file", which is what the gold and gold-thinking baselines need.
if teacher_distillation_path is None:
    teacher_distillation_path = kd_train_teacher_path
if dev_teacher_distillation_path is None:
    dev_teacher_distillation_path = kd_dev_teacher_path
teacher_distillation_path = os.environ.get("A4_TEACHER_DISTILLATION_PATH", teacher_distillation_path).strip()
dev_teacher_distillation_path = os.environ.get("A4_DEV_TEACHER_DISTILLATION_PATH", dev_teacher_distillation_path).strip()
SKIP_MISSING_TEACHER_TARGETS = RUN_TYPE_CONFIG["skip_missing_teacher_targets"]
TRAIN_ENABLE_THINKING = RUN_TYPE_CONFIG["train_enable_thinking"]
NO_ANSWER_AUG_PROB = RUN_TYPE_CONFIG["no_answer_aug_prob"]

print(f"[*] Train run type: {RUN_TYPE}")
print(f"[*] Adapter name: {ADAPTER_NAME}")
print(f"[*] Teacher distillation path: {teacher_distillation_path or '<none>'}")
print(f"[*] Dev teacher distillation path: {dev_teacher_distillation_path or '<none>'}")
print(f"[*] Skip missing teacher targets: {SKIP_MISSING_TEACHER_TARGETS}")
print(f"[*] Train thinking enabled: {TRAIN_ENABLE_THINKING}")
print(f"[*] No-answer augmentation probability: {NO_ANSWER_AUG_PROB}")
print(f"[*] Gold chunk position is varied deterministically with layout seed: {TEACHER_LAYOUT_SEED}")

def progress_bar(iterable, desc, unit):
    return tqdm(
        iterable,
        desc=desc,
        unit=unit,
        file=sys.stdout,
        dynamic_ncols=False,
        mininterval=5.0,
        leave=True,
        disable=False
    )

os.makedirs(json_dir, exist_ok=True)
os.makedirs(results_dir, exist_ok=True)

print("[*] Loading dataset...")
final_dataset = load_from_disk(save_path)

def load_retriever_rankings(filepath, top_k=None):
    rankings = {}
    if not os.path.exists(filepath):
        return rankings
    with open(filepath, 'r', encoding='utf-8') as f:
        for line in f:
            if not line.strip():
                continue
            data = json.loads(line)

            # Native retriever format: {"query_id": [ranked_candidate_indices]}
            # Also accept generated-output JSONL: {"query_id": ..., "retrieved_chunks": [...]}
            if "query_id" in data:
                q_id = str(data["query_id"])
                ranked_indices = (
                    data.get("retrieved_chunks")
                    or data.get("ranked_indices")
                    or data.get("indices")
                    or []
                )
                rankings[q_id] = ranked_indices[:top_k] if top_k else ranked_indices
            else:
                for q_id, ranked_indices in data.items():
                    rankings[str(q_id)] = ranked_indices[:top_k] if top_k else ranked_indices
    return rankings

def chunks_from_retriever_indices(candidates, ranked_indices, gold_chunk, gold_idx=None):
    chunks = []
    seen = {gold_chunk}
    for idx in ranked_indices:
        try:
            idx = int(idx)
        except (TypeError, ValueError):
            continue
        if idx < 0 or idx >= len(candidates):
            continue
        if gold_idx is not None and idx == gold_idx:
            continue
        chunk = candidates[idx]
        if chunk in seen:
            continue
        chunks.append(chunk)
        seen.add(chunk)
    return chunks

def edge_reorder(items):
    items = list(items)
    if len(items) < 3:
        return items
    return [items[0], items[2], items[1]] + items[3:]

def resolve_retriever_model_dir(path):
    if os.path.isdir(os.path.join(path, "final")):
        path = os.path.join(path, "final")
    if not os.path.isdir(path) or not os.path.exists(os.path.join(path, "config.json")):
        raise SystemExit(
            f"[!] Retriever model not found at: {path}\n"
            "[!] Set A4_RETRIEVER_MODEL_PATH to the local MiniLM retriever directory."
        )
    return path

def mean_pool_embeddings(last_hidden_state, attention_mask):
    mask = attention_mask.unsqueeze(-1).expand(last_hidden_state.size()).float()
    summed = torch.sum(last_hidden_state * mask, dim=1)
    counts = torch.clamp(mask.sum(dim=1), min=1e-9)
    return summed / counts

def encode_retriever_texts(texts, tokenizer_obj, model_obj, batch_size, desc):
    all_embeddings = []
    batch_starts = range(0, len(texts), batch_size)
    use_cuda_autocast = model_obj.device.type == "cuda"
    for start in progress_bar(batch_starts, desc=desc, unit="batch"):
        batch_texts = texts[start:start + batch_size]
        inputs = tokenizer_obj(
            batch_texts,
            padding=True,
            truncation=True,
            max_length=retriever_max_length,
            return_tensors="pt"
        ).to(model_obj.device)

        with torch.inference_mode(), torch.autocast(
            device_type="cuda",
            dtype=torch.bfloat16,
            enabled=use_cuda_autocast
        ):
            outputs = model_obj(**inputs)
            embeddings = mean_pool_embeddings(outputs.last_hidden_state, inputs["attention_mask"])
            embeddings = torch.nn.functional.normalize(embeddings, p=2, dim=1)
        all_embeddings.append(embeddings.float().cpu())

    return torch.cat(all_embeddings, dim=0)

def generate_retriever_rankings(rows, output_path, split_name):
    retriever_dir = resolve_retriever_model_dir(retriever_model_path)
    print(f"[*] Generating {split_name} retriever rankings with: {retriever_dir}")
    print(f"[*] Saving generated {split_name} rankings to: {output_path}")

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    tokenizer_ret = AutoTokenizer.from_pretrained(retriever_dir)
    model_ret = AutoModel.from_pretrained(retriever_dir)
    if device == "cuda":
        torch.set_float32_matmul_precision("high")
        model_ret.to(device=device, dtype=torch.bfloat16)
    else:
        model_ret.to(device)
    model_ret.eval()
    print(
        f"[*] Retriever runtime: device={model_ret.device}, "
        f"dtype={next(model_ret.parameters()).dtype}, "
        f"batch_size={retriever_batch_size}, max_length={retriever_max_length}",
        flush=True
    )

    start_time = time.time()
    query_texts = []
    candidate_texts = []
    row_slices = []
    candidate_offset = 0

    for row in progress_bar(rows, desc=f"Preparing {split_name} retrieval inputs", unit="row"):
        query_id = str(row["query_id"])
        query = row["query"]
        candidates = list(row["candidate_chunks"])
        if not candidates:
            raise SystemExit(f"[!] No candidate_chunks found for {split_name} query_id={query_id}")

        query_texts.append(query)
        candidate_texts.extend(candidates)
        row_slices.append((query_id, candidate_offset, candidate_offset + len(candidates)))
        candidate_offset += len(candidates)

    print(
        f"[*] Encoding {len(query_texts)} {split_name} queries and "
        f"{len(candidate_texts)} candidate chunks with batch_size={retriever_batch_size}, "
        f"max_length={retriever_max_length}."
    )
    query_embeddings = encode_retriever_texts(
        query_texts,
        tokenizer_ret,
        model_ret,
        retriever_batch_size,
        desc=f"Encoding {split_name} queries"
    )
    candidate_embeddings = encode_retriever_texts(
        candidate_texts,
        tokenizer_ret,
        model_ret,
        retriever_batch_size,
        desc=f"Encoding {split_name} candidates"
    )

    with open(output_path, "w", encoding="utf-8") as f:
        for row_idx, (query_id, start, end) in enumerate(
            progress_bar(row_slices, desc=f"Ranking {split_name}", unit="query")
        ):
            scores = torch.matmul(candidate_embeddings[start:end], query_embeddings[row_idx])
            ranked_indices = torch.argsort(scores, descending=True).tolist()

            f.write(json.dumps({query_id: ranked_indices}) + "\n")

    elapsed = time.time() - start_time
    print(f"[*] Generated {split_name} retriever rankings in {elapsed:.2f} seconds.")

    del query_embeddings
    del candidate_embeddings
    del model_ret
    del tokenizer_ret
    gc.collect()
    torch.cuda.empty_cache()

def ensure_retriever_rankings(rows, output_path, split_name):
    expected_query_ids = {str(row["query_id"]) for row in rows}
    rankings = load_retriever_rankings(output_path)
    if expected_query_ids and expected_query_ids.issubset(set(rankings.keys())):
        print(f"[*] Loaded {split_name} retriever rankings from: {output_path}")
        return rankings

    if rankings:
        missing_count = len(expected_query_ids - set(rankings.keys()))
        print(
            f"[!] Existing {split_name} retriever file is incomplete "
            f"({missing_count} missing rows). Regenerating it."
        )
    else:
        print(f"[*] {split_name} retriever rankings not found; generating them now.")

    generate_retriever_rankings(rows, output_path, split_name)
    rankings = load_retriever_rankings(output_path)
    missing_query_ids = expected_query_ids - set(rankings.keys())
    if missing_query_ids:
        preview = ", ".join(sorted(missing_query_ids)[:10])
        raise SystemExit(
            f"[!] Generated {split_name} retriever file is still missing "
            f"{len(missing_query_ids)} rows. First missing query_id(s): {preview}"
        )
    return rankings

def get_ground_truth_string(row):
    sa = row.get('short_answer')
    if sa:
        if isinstance(sa, list):
            return sa[0] if len(sa) > 0 else row.get('answer', '')
        return sa
    return row.get('answer', '')

def normalize_answer(s):
    import re, string
    def remove_articles(text):
        return re.sub(r'\b(a|an|the)\b', ' ', text)
    def white_space_fix(text):
        return ' '.join(text.split())
    def remove_punc(text):
        exclude = set(string.punctuation)
        return ''.join(ch for ch in text if ch not in exclude)
    def lower(text):
        return text.lower()
    return white_space_fix(remove_articles(remove_punc(lower(str(s)))))

def exact_match_score(prediction, ground_truth):
    return int(normalize_answer(prediction) == normalize_answer(ground_truth))

def sub_em_score(prediction, ground_truth):
    pred_norm = normalize_answer(prediction)
    truth_norm = normalize_answer(ground_truth)
    if not truth_norm:
        return 0
    return int(truth_norm in pred_norm)

def calculate_meteor(prediction, ground_truth):
    pred_tokens = word_tokenize(normalize_answer(prediction))
    truth_tokens = word_tokenize(normalize_answer(ground_truth))
    if not pred_tokens or not truth_tokens:
        return 0.0
    try:
        return meteor_score([truth_tokens], pred_tokens)
    except Exception:
        return 0.0

device = "cuda" if torch.cuda.is_available() else "cpu"
print(
    f"[*] Torch runtime: version={torch.__version__}, "
    f"cuda_version={torch.version.cuda}, cuda_available={torch.cuda.is_available()}, "
    f"device={device}, device_count={torch.cuda.device_count()}",
    flush=True
)
if device != "cuda":
    raise SystemExit(
        "[PREFLIGHT FAILED] CUDA is not available to PyTorch, so this job would run on CPU.\n"
        "Fix the CINECA virtualenv before submitting again:\n"
        "  python -c \"import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())\"\n"
        "If cuda_available is False, install a CUDA-enabled PyTorch build in the venv."
    )

# Generate or validate train retrieval rankings before the expensive Qwen runs.
ds_train = list(final_dataset['train'])
ds_train = [r for r in ds_train if get_ground_truth_string(r).strip()]
ds_dev = list(final_dataset['dev'])
ds_dev = [r for r in ds_dev if get_ground_truth_string(r).strip()]
train_retriever_rankings = ensure_retriever_rankings(ds_train, train_retriever_path, "train")
dev_retriever_rankings = ensure_retriever_rankings(ds_dev, dev_retriever_path, "dev")

# Reconstruct top-k indices and text chunks from HW1 retrievals before any
# fine-tuning, so the base and fine-tuned models are evaluated on identical RAG.
top_k = 3
hw1_results_test_path = os.path.join(data_dir, f"{group_name}-test-all-MiniLM-L6-v2-mnrl.jsonl")
hw1_results_blind_path = os.path.join(data_dir, f"{group_name}-blind-all-MiniLM-L6-v2-mnrl.jsonl")

top_k_indices_dict = {}
for retrieval_path in [hw1_results_test_path, hw1_results_blind_path]:
    rankings = load_retriever_rankings(retrieval_path, top_k=top_k)
    if not rankings:
        raise SystemExit(f"[!] Missing or empty retrieval file for evaluation: {retrieval_path}")
    top_k_indices_dict.update(rankings)
    print(f"[*] Loaded {len(rankings)} evaluation retrieval rankings from: {retrieval_path}")

query_to_text_chunks = {}
query_to_prompt_indices = {}
for split_name in ['test', 'blind']:
    dataset_split = final_dataset[split_name]
    missing_retrievals = []
    for row in dataset_split:
        q_id = str(row['query_id'])
        if q_id not in top_k_indices_dict:
            missing_retrievals.append(q_id)
            continue
        top_indices = edge_reorder(top_k_indices_dict[q_id])
        candidates = row['candidate_chunks']
        chunk_texts = []
        for idx in top_indices:
            idx = int(idx)
            if idx < 0 or idx >= len(candidates):
                raise SystemExit(f"[!] Invalid retrieved index {idx} for query_id={q_id}")
            chunk_texts.append(candidates[idx])
        query_to_text_chunks[q_id] = chunk_texts
        query_to_prompt_indices[q_id] = top_indices
    if missing_retrievals:
        preview = ", ".join(missing_retrievals[:10])
        raise SystemExit(
            f"[!] Missing evaluation retrievals for {len(missing_retrievals)} "
            f"{split_name} rows. First missing query_id(s): {preview}"
        )

def build_rag_prompt(query, retrieved_chunks):
    retrieved_chunks = retrieved_chunks + [""] * (3 - len(retrieved_chunks))
    return """You are a precise question answering assistant. Read the information below and answer the question with a very short phrase, name, date, or number. Do not write full sentences. Do not repeat the question. Provide only the direct answer. If the answer is not present in the information, reply exactly: {no_answer_target}

Information:
1. {retrieved_chunks[0]}
2. {retrieved_chunks[1]}
3. {retrieved_chunks[2]}

Question: {query}
Answer:""".format(retrieved_chunks=retrieved_chunks, query=query, no_answer_target=NO_ANSWER_TARGET)

def apply_chat_template(tokenizer_obj, messages, *, tokenize=False, add_generation_prompt=False, enable_thinking=False):
    try:
        return tokenizer_obj.apply_chat_template(
            messages,
            tokenize=tokenize,
            add_generation_prompt=add_generation_prompt,
            enable_thinking=enable_thinking
        )
    except TypeError:
        return tokenizer_obj.apply_chat_template(
            messages,
            tokenize=tokenize,
            add_generation_prompt=add_generation_prompt
        )


def apply_chat_template_no_thinking(tokenizer_obj, messages, *, tokenize=False, add_generation_prompt=False):
    return apply_chat_template(
        tokenizer_obj,
        messages,
        tokenize=tokenize,
        add_generation_prompt=add_generation_prompt,
        enable_thinking=False,
    )


def strip_thinking_from_answer(content):
    content = str(content).strip()
    if "</think>" in content.lower():
        content = re.split(r"</think>", content, maxsplit=1, flags=re.IGNORECASE)[-1].strip()
    content = re.sub(r"<think>.*?</think>", "", content, flags=re.DOTALL | re.IGNORECASE).strip()
    content = re.sub(r"</?think>", "", content, flags=re.IGNORECASE).strip()
    if content.lower().startswith("assistant"):
        content = content[len("assistant"):].strip()
    content = re.sub(r"^(final answer|answer)\s*:\s*", "", content, flags=re.IGNORECASE).strip()
    if "\n" in content:
        content = next((line.strip() for line in content.splitlines() if line.strip()), content.strip())
    return content.strip().strip('"').strip("'").strip()


def model_inference(model_obj, tokenizer_obj, query_list):
    messages_list = [{"role": "user", "content": q} for q in query_list]
    input_texts = [
        apply_chat_template(
            tokenizer_obj,
            [msg],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=INFERENCE_ENABLE_THINKING,
        )
        for msg in messages_list
    ]
    inputs = tokenizer_obj(input_texts, return_tensors="pt", padding=True).to(model_obj.device)

    with torch.no_grad():
        outputs = model_obj.generate(
            **inputs,
            max_new_tokens=INFERENCE_MAX_NEW_TOKENS,
            do_sample=False
        )

    results = []
    for i, output in enumerate(outputs):
        generated_tokens = output[len(inputs.input_ids[i]):]
        content = tokenizer_obj.decode(generated_tokens, skip_special_tokens=True).strip()
        results.append(strip_thinking_from_answer(content))
    return results, input_texts

def run_rag_inference(model_obj, tokenizer_obj, run_label, batch_size=INFERENCE_BATCH_SIZE):
    test_results = {}
    blind_results = {}
    start_time = time.time()

    for split_name, target_dict in [('test', test_results), ('blind', blind_results)]:
        q_ids_list = final_dataset[split_name]['query_id']
        queries_list = final_dataset[split_name]['query']
        prompted_queries_list = []

        for i in range(len(queries_list)):
            q_id = str(q_ids_list[i])
            prompted_queries_list.append(build_rag_prompt(queries_list[i], query_to_text_chunks[q_id]))

        for i in range(0, len(prompted_queries_list), batch_size):
            batch_queries = prompted_queries_list[i:i+batch_size]
            batch_q_ids = q_ids_list[i:i+batch_size]
            print(f"Processing {run_label} {split_name} RAG query {i+1}/{len(prompted_queries_list)}")

            batch_results, _ = model_inference(model_obj, tokenizer_obj, batch_queries)
            for q_id, response, clean_prompt in zip(batch_q_ids, batch_results, batch_queries):
                target_dict[q_id] = {"response": response, "prompt": clean_prompt}

    elapsed = time.time() - start_time
    print(f"[*] {run_label} RAG finished in {elapsed:.2f} seconds.")
    return test_results, blind_results, elapsed

def save_to_jsonl(filepath, results_dict):
    with open(filepath, 'w', encoding='utf-8') as f:
        for query_id, output in results_dict.items():
            line_data = {
                "query_id": query_id,
                "retrieved_chunks": query_to_prompt_indices.get(str(query_id), top_k_indices_dict.get(str(query_id), [])),
                "augmented_prompt": output['prompt'],
                "generated_answer": output['response']
            }
            f.write(json.dumps(line_data, ensure_ascii=False) + '\n')
    print(f"[*] Successfully saved to: {filepath}")

def evaluate_test_predictions(results_dict, run_label):
    ground_truths = {
        row['query_id']: get_ground_truth_string(row)
        for row in final_dataset['test']
    }

    total_em, total_sub_em, total_meteor, count = 0, 0, 0, 0
    preds_for_bert = []
    refs_for_bert = []

    for qid, pred_data in results_dict.items():
        if str(qid) in ground_truths:
            pred_text = pred_data['response']
            truth_text = ground_truths[str(qid)]

            total_em += exact_match_score(pred_text, truth_text)
            total_sub_em += sub_em_score(pred_text, truth_text)
            total_meteor += calculate_meteor(pred_text, truth_text)

            preds_for_bert.append(pred_text if pred_text.strip() else "Empty")
            refs_for_bert.append(truth_text)
            count += 1

    metrics = {
        "EM": (total_em / count) * 100 if count > 0 else 0.0,
        "subEM": (total_sub_em / count) * 100 if count > 0 else 0.0,
        "METEOR": (total_meteor / count) * 100 if count > 0 else 0.0
    }

    print(f"[*] Computing BERTScore for {run_label} on GPU...")
    try:
        P, R, F1 = score(preds_for_bert, refs_for_bert, lang="en", verbose=False, device=str(device))
        metrics["BERTScore_F1"] = np.mean(F1.tolist()) * 100
        metrics["BERTScore_Precision"] = np.mean(P.tolist()) * 100
        metrics["BERTScore_Recall"] = np.mean(R.tolist()) * 100
    except Exception as e:
        print(f"[!] BERTScore computation failed for {run_label}: {e}. Using zero values.")
        metrics["BERTScore_F1"] = 0.0
        metrics["BERTScore_Precision"] = 0.0
        metrics["BERTScore_Recall"] = 0.0

    print(f"\n=== [A4] {run_label.upper()} RAG METRICS ===")
    print(f"Exact Match:  {metrics['EM']:.2f}%")
    print(f"Sub-EM:       {metrics['subEM']:.2f}%")
    print(f"METEOR:       {metrics['METEOR']:.2f}%")
    print(f"BERTScore F1: {metrics['BERTScore_F1']:.2f}%")
    print("==========================================\n")
    return metrics

print("[*] Formatting training dataset with gold chunk + retriever negatives...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, padding_side="right")
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

def load_teacher_targets(filepath, label):
    if not filepath:
        return {}, {}
    if not os.path.exists(filepath):
        raise SystemExit(f"[!] {label} teacher distillation path does not exist: {filepath}")
    targets = {}
    negative_targets = {}
    source_counts = {}
    with open(filepath, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            record = json.loads(line)
            q_id = str(record["query_id"])
            kind = str(record.get("kind", "gold_context"))
            target = str(record.get("target", "")).strip()
            if not target:
                raise SystemExit(f"[!] Empty distillation target for query_id={q_id}")
            target_dict = negative_targets if kind == "negative_only" else targets
            if q_id in target_dict:
                raise SystemExit(f"[!] Duplicate distillation target for query_id={q_id}, kind={kind}")
            target_dict[q_id] = target
            source = record.get("target_source", "unknown")
            source_counts[source] = source_counts.get(source, 0) + 1
    print(f"[*] Loaded {len(targets)} {label} teacher distillation targets from: {filepath}")
    print(f"[*] Loaded {len(negative_targets)} {label} teacher no-answer distillation targets from: {filepath}")
    print(f"[*] {label} teacher target sources: {source_counts}")
    return targets, negative_targets

teacher_targets, teacher_negative_targets = load_teacher_targets(teacher_distillation_path, "train")
dev_teacher_targets, dev_teacher_negative_targets = load_teacher_targets(dev_teacher_distillation_path, "dev")
print(f"[*] Train chat template thinking enabled: {TRAIN_ENABLE_THINKING}")
print(f"[*] Inference chat template thinking enabled: {INFERENCE_ENABLE_THINKING}")
print(f"[*] Inference max_new_tokens: {INFERENCE_MAX_NEW_TOKENS}")
print(f"[*] Inference batch size: {INFERENCE_BATCH_SIZE}")


def compact_chunk_summary(chunk, max_words=24):
    words = str(chunk).strip().replace("\n", " ").split()
    if not words:
        return "empty document"
    summary = " ".join(words[:max_words])
    if len(words) > max_words:
        summary += "..."
    return summary


def make_no_answer_target(query, chunks):
    return NO_ANSWER_TARGET


def make_gold_fallback_target(gold_answer):
    return str(gold_answer).strip()


def build_sft_examples(rows, rankings, split_name):
    examples = []
    missing_rankings = []
    missing_teacher_targets = 0
    skipped_missing_teacher_targets = 0
    split_teacher_targets = teacher_targets if split_name == "train" else dev_teacher_targets
    split_negative_targets = teacher_negative_targets if split_name == "train" else dev_teacher_negative_targets

    def add_example(query, chunks, target):
        rag_prompt = build_rag_prompt(query, chunks)
        user_msg = [{"role": "user", "content": rag_prompt}]
        full_msgs = [{"role": "user", "content": rag_prompt}, {"role": "assistant", "content": target}]

        prompt_text = apply_chat_template(
            tokenizer,
            user_msg,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=TRAIN_ENABLE_THINKING,
        )
        full_text = apply_chat_template(
            tokenizer,
            full_msgs,
            tokenize=False,
            add_generation_prompt=False,
            enable_thinking=TRAIN_ENABLE_THINKING,
        )
        examples.append({"prompt": prompt_text, "full_text": full_text})

    do_augment = split_name == "train"
    no_answer_added = 0

    for row in rows:
        query = row['query']
        correct_chunk = row['answer']
        candidates = row['candidate_chunks']
        q_id = str(row['query_id'])
        if split_teacher_targets:
            target_answer = split_teacher_targets.get(q_id)
            if target_answer is None:
                missing_teacher_targets += 1
                if SKIP_MISSING_TEACHER_TARGETS:
                    # KD should only use teacher-produced targets. Gold runs
                    # set SKIP_MISSING_TEACHER_TARGETS=False and use the
                    # official short answer as the intended target.
                    skipped_missing_teacher_targets += 1
                    continue
                target_answer = make_gold_fallback_target(get_ground_truth_string(row))
        else:
            if SKIP_MISSING_TEACHER_TARGETS:
                raise SystemExit(
                    f"[!] No {split_name} teacher targets loaded and "
                    "the selected run type requires teacher labels. Generate/filter them first."
                )
            target_answer = make_gold_fallback_target(get_ground_truth_string(row))

        gold_idx = row.get('answer_pos')
        ranked_indices = rankings.get(q_id)
        if ranked_indices:
            negatives = chunks_from_retriever_indices(candidates, ranked_indices, correct_chunk, gold_idx)
        else:
            missing_rankings.append(q_id)
            continue

        if len(negatives) < 2:
            raise SystemExit(
                f"[!] {split_name} retriever ranking for query_id={q_id} produced "
                f"only {len(negatives)} non-gold negatives; need at least 2."
            )

        # Raw slots are reordered as 1,3,2 before reaching the prompt. These
        # three layouts therefore place the gold chunk at final positions 1/2/3.
        gold_position_layouts = [
            [correct_chunk, negatives[0], negatives[1]],
            [negatives[0], negatives[1], correct_chunk],
            [negatives[0], correct_chunk, negatives[1]],
        ]
        # Must match generate_teacher_distillation.build_examples(), otherwise
        # teacher reasoning like "Document 3 answers..." points to the wrong chunk.
        rng = random.Random(f"{TEACHER_LAYOUT_SEED}:{split_name}:{q_id}")
        base_layout = gold_position_layouts[rng.randrange(len(gold_position_layouts))]
        add_example(query, edge_reorder(base_layout), target_answer)

        if do_augment and len(negatives) >= 3 and rng.random() < NO_ANSWER_AUG_PROB:
            # Negative-only prompts teach the model to refuse when retrieved
            # chunks do not contain support. KD can use a teacher no-answer
            # target; gold-thinking falls back to the fixed refusal phrase.
            negative_chunks = edge_reorder(negatives[:3])
            negative_target = split_negative_targets.get(q_id)
            if not negative_target and not split_negative_targets:
                negative_target = make_no_answer_target(query, negative_chunks)
            if negative_target:
                add_example(query, negative_chunks, negative_target)
                no_answer_added += 1

    if missing_rankings:
        preview = ", ".join(missing_rankings[:10])
        raise SystemExit(
            f"[!] Missing {split_name} retriever rankings for {len(missing_rankings)}/"
            f"{len(rows)} {split_name} rows. First missing query_id(s): {preview}"
        )

    print(
        f"[*] Built {len(examples)} {split_name} SFT examples "
        f"(no_answer_aug={no_answer_added})."
    )
    if missing_teacher_targets:
        if SKIP_MISSING_TEACHER_TARGETS:
            print(
                f"[*] Skipped {skipped_missing_teacher_targets} {split_name} rows "
                "missing from the teacher distillation file."
            )
        else:
            print(
                f"[*] Used gold fallback for {missing_teacher_targets} {split_name} rows "
                "missing from the teacher distillation file."
            )
    return examples

train_data = build_sft_examples(ds_train, train_retriever_rankings, "train")
dev_data = build_sft_examples(ds_dev, dev_retriever_rankings, "dev")

def tokenize_function(example):
    tokenized_full = tokenizer(example["full_text"], truncation=True, max_length=MAX_LENGTH)
    tokenized_prompt = tokenizer(example["prompt"], truncation=True, max_length=MAX_LENGTH)
    
    input_ids = tokenized_full["input_ids"]
    labels = input_ids.copy()
    
    # Mask the prompt tokens. The loss is computed only on the assistant
    # continuation: gold answer for gold runs, or <think> + final answer for KD.
    prompt_len = len(tokenized_prompt["input_ids"])
    for i in range(min(prompt_len, len(labels))):
        labels[i] = -100
        
    return {
        "input_ids": input_ids,
        "attention_mask": tokenized_full["attention_mask"],
        "labels": labels
    }

raw_dataset = Dataset.from_list(train_data)
train_dataset = raw_dataset.map(tokenize_function, remove_columns=["prompt", "full_text"])
raw_eval_dataset = Dataset.from_list(dev_data)
eval_dataset = raw_eval_dataset.map(tokenize_function, remove_columns=["prompt", "full_text"])

steps_per_epoch = max(
    1,
    int(np.ceil(len(train_dataset) / max(1, TRAIN_BATCH_SIZE * GRADIENT_ACCUMULATION_STEPS)))
)
eval_save_steps = max(1, int(round(steps_per_epoch * EVAL_FRACTION_OF_EPOCH)))
print(
    f"[*] Training schedule: epochs={NUM_TRAIN_EPOCHS}, "
    f"steps_per_epoch~{steps_per_epoch}, eval/save every {eval_save_steps} steps "
    f"({EVAL_FRACTION_OF_EPOCH:.2f} epoch), early_stopping_patience={EARLY_STOPPING_PATIENCE}.",
    flush=True
)

print(f"[*] Loading model {MODEL_NAME} for training with SDPA...")
model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    torch_dtype=torch.bfloat16,
    device_map="auto",
    attn_implementation="sdpa"
)

peft_config = LoraConfig(
    r=8,
    lora_alpha=16,
    target_modules=["q_proj", "v_proj", "k_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    lora_dropout=0.05,
    bias="none",
    task_type=TaskType.CAUSAL_LM
)
model = get_peft_model(model, peft_config)
model.print_trainable_parameters()

training_args = TrainingArguments(
    output_dir=training_checkpoints_dir,
    per_device_train_batch_size=TRAIN_BATCH_SIZE,
    per_device_eval_batch_size=EVAL_BATCH_SIZE,
    gradient_accumulation_steps=GRADIENT_ACCUMULATION_STEPS,
    learning_rate=2e-4,
    logging_steps=10,
    max_steps=-1,
    num_train_epochs=NUM_TRAIN_EPOCHS,
    bf16=True,
    fp16=False,
    optim="adamw_torch",
    eval_strategy="steps",
    eval_steps=eval_save_steps,
    save_strategy="steps",
    save_steps=eval_save_steps,
    save_total_limit=2,
    load_best_model_at_end=True,
    metric_for_best_model="eval_loss",
    greater_is_better=False,
    report_to="none"
)

trainer = Trainer(
    model=model,
    train_dataset=train_dataset,
    eval_dataset=eval_dataset,
    data_collator=DataCollatorForSeq2Seq(tokenizer, pad_to_multiple_of=8, return_tensors="pt", padding=True),
    args=training_args,
    callbacks=[
        StatelessEarlyStoppingCallback(
            patience=EARLY_STOPPING_PATIENCE,
        )
    ],
)

print(f"[*] Training PEFT Adapter ({NUM_TRAIN_EPOCHS} epochs, max_length={MAX_LENGTH})...")
last_checkpoint = get_last_checkpoint(training_checkpoints_dir) if os.path.isdir(training_checkpoints_dir) else None
if last_checkpoint:
    print(f"[*] Resuming training from checkpoint: {last_checkpoint}")
else:
    print("[*] No existing checkpoint found; starting training from scratch.")
trainer.train(resume_from_checkpoint=last_checkpoint)

adapter_path = os.path.join(models_dir, ADAPTER_NAME)
print(f"[*] Saving best-validation adapter to {adapter_path}...")
trainer.model.save_pretrained(adapter_path)

# Clear VRAM
print("[*] Cleaning up training memory...")
del model
del trainer
gc.collect()
torch.cuda.empty_cache()

print("[*] Train-only run complete. Use src/run_a4_compare.py to evaluate base vs fine-tuned models.")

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
from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer, TrainingArguments, Trainer, DataCollatorForSeq2Seq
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
ADAPTER_NAME = os.environ.get("A4_ADAPTER_NAME", "qwen3-1.7b-rag-lora-robust")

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

# Training length: 80 quick steps by default (reproduces saved results).
# On CINECA you can afford a full pass: export A4_MAX_STEPS=500 in the SLURM
# script (~1 epoch with effective batch size 16) and compare in the report.
MAX_STEPS = int(os.environ.get("A4_MAX_STEPS", "80"))
MAX_LENGTH = int(os.environ.get("A4_MAX_LENGTH", "1024"))
NO_ANSWER_TARGET = os.environ.get("A4_NO_ANSWER_TARGET", "Not present in the provided documents.")
NO_ANSWER_AUG_PROB = float(os.environ.get("A4_NO_ANSWER_AUG_PROB", "0.15"))
GOLD_POSITION_AUG_PROB = float(os.environ.get("A4_GOLD_POSITION_AUG_PROB", "0.50"))
AUGMENT_DEV = os.environ.get("A4_AUGMENT_DEV", "0") == "1"
teacher_distillation_path = os.environ.get("A4_TEACHER_DISTILLATION_PATH", "").strip()
TRAIN_ENABLE_THINKING = os.environ.get("A4_TRAIN_ENABLE_THINKING", "0") == "1"
INFERENCE_ENABLE_THINKING = os.environ.get("A4_INFERENCE_ENABLE_THINKING", "0") == "1"
INFERENCE_MAX_NEW_TOKENS = int(
    os.environ.get("A4_INFERENCE_MAX_NEW_TOKENS", "256" if INFERENCE_ENABLE_THINKING else "50")
)

# Paths and Config
current_dir = os.path.dirname(os.path.abspath(__file__))
root_dir = os.path.abspath(os.path.join(current_dir, ".."))
data_dir = os.path.join(root_dir, "data")
save_path = os.path.normpath(os.path.join(data_dir, "hw2_dataset"))
output_dir = os.path.join(root_dir, "output")
models_dir = os.path.join(output_dir, "models")
training_checkpoints_dir = os.path.join(models_dir, f"{MODEL_SLUG}-training-checkpoints")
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
    f"device={device}",
    flush=True
)
if device != "cuda" and os.environ.get("A4_ALLOW_CPU", "0") != "1":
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

def run_rag_inference(model_obj, tokenizer_obj, run_label, batch_size=32):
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

# ============================================================
# BASE MODEL INFERENCE BEFORE FINE-TUNING
# ============================================================
print("[*] Loading base model for pre-fine-tune RAG evaluation...")
tokenizer_base = AutoTokenizer.from_pretrained(MODEL_NAME, padding_side="left")
if tokenizer_base.pad_token is None:
    tokenizer_base.pad_token = tokenizer_base.eos_token

model_base = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    torch_dtype=torch.bfloat16,
    device_map="auto",
    attn_implementation="sdpa"
)
model_base.eval()

model_base_test, model_base_blind, base_time = run_rag_inference(
    model_base,
    tokenizer_base,
    MODEL_LABEL_BASE
)

print("[*] Saving pre-fine-tune outputs to JSONL files...")
base_test_output_path = os.path.join(json_dir, f"{group_name}-all-test-{MODEL_SLUG}-prefinetune-rag.jsonl")
base_blind_output_path = os.path.join(json_dir, f"{group_name}-blind-{MODEL_SLUG}-prefinetune-rag.jsonl")
save_to_jsonl(base_test_output_path, model_base_test)
save_to_jsonl(base_blind_output_path, model_base_blind)

print("[*] Cleaning up pre-fine-tune model memory...")
del model_base
del tokenizer_base
gc.collect()
torch.cuda.empty_cache()

print("[*] Evaluating pre-fine-tune performance...")
metrics_base = evaluate_test_predictions(model_base_test, MODEL_LABEL_BASE)
base_json_path = os.path.join(results_dir, f"{MODEL_STEM}_prefinetune_test.json")
with open(base_json_path, "w", encoding="utf-8") as f:
    json.dump(metrics_base, f, indent=4)
print(f"[*] Saved pre-fine-tune test metrics to: {base_json_path}")

print("[*] Formatting training dataset with gold chunk + retriever negatives...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, padding_side="right")
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

def load_teacher_targets(filepath):
    if not filepath:
        return {}
    if not os.path.exists(filepath):
        raise SystemExit(f"[!] A4_TEACHER_DISTILLATION_PATH does not exist: {filepath}")
    targets = {}
    source_counts = {}
    with open(filepath, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            record = json.loads(line)
            q_id = str(record["query_id"])
            target = str(record.get("target", "")).strip()
            if not target:
                raise SystemExit(f"[!] Empty distillation target for query_id={q_id}")
            if q_id in targets:
                raise SystemExit(f"[!] Duplicate distillation target for query_id={q_id}")
            targets[q_id] = target
            source = record.get("target_source", "unknown")
            source_counts[source] = source_counts.get(source, 0) + 1
    print(f"[*] Loaded {len(targets)} teacher distillation targets from: {filepath}")
    print(f"[*] Teacher target sources: {source_counts}")
    return targets

teacher_targets = load_teacher_targets(teacher_distillation_path)
print(f"[*] Train chat template thinking enabled: {TRAIN_ENABLE_THINKING}")
print(f"[*] Inference chat template thinking enabled: {INFERENCE_ENABLE_THINKING}")
print(f"[*] Inference max_new_tokens: {INFERENCE_MAX_NEW_TOKENS}")


def make_no_answer_target():
    if not TRAIN_ENABLE_THINKING:
        return NO_ANSWER_TARGET
    return (
        "<think>\n"
        "Reasoning: The retrieved chunks were checked, but none provides enough supported information to answer the question.\n"
        "</think>\n\n"
        f"{NO_ANSWER_TARGET}"
    )


def build_sft_examples(rows, rankings, split_name):
    examples = []
    missing_rankings = []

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

    do_augment = split_name == "train" or AUGMENT_DEV
    no_answer_added = 0
    position_aug_added = 0

    for row in rows:
        query = row['query']
        correct_chunk = row['answer']
        candidates = row['candidate_chunks']
        q_id = str(row['query_id'])
        if split_name == "train" and teacher_targets:
            if q_id not in teacher_targets:
                raise SystemExit(f"[!] Missing teacher distillation target for train query_id={q_id}")
            target_answer = teacher_targets[q_id]
        else:
            target_answer = get_ground_truth_string(row)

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
        rng = random.Random(f"{split_name}:{q_id}")
        base_layout = gold_position_layouts[rng.randrange(len(gold_position_layouts))]
        add_example(query, edge_reorder(base_layout), target_answer)

        if do_augment and rng.random() < GOLD_POSITION_AUG_PROB:
            other_layouts = [layout for layout in gold_position_layouts if layout != base_layout]
            add_example(query, edge_reorder(other_layouts[rng.randrange(len(other_layouts))]), target_answer)
            position_aug_added += 1

        if do_augment and len(negatives) >= 3 and rng.random() < NO_ANSWER_AUG_PROB:
            add_example(query, edge_reorder(negatives[:3]), make_no_answer_target())
            no_answer_added += 1

    if missing_rankings:
        preview = ", ".join(missing_rankings[:10])
        raise SystemExit(
            f"[!] Missing {split_name} retriever rankings for {len(missing_rankings)}/"
            f"{len(rows)} {split_name} rows. First missing query_id(s): {preview}"
        )

    print(
        f"[*] Built {len(examples)} {split_name} SFT examples "
        f"(position_aug={position_aug_added}, no_answer_aug={no_answer_added})."
    )
    return examples

train_data = build_sft_examples(ds_train, train_retriever_rankings, "train")
dev_data = build_sft_examples(ds_dev, dev_retriever_rankings, "dev")

def tokenize_function(example):
    tokenized_full = tokenizer(example["full_text"], truncation=True, max_length=MAX_LENGTH)
    tokenized_prompt = tokenizer(example["prompt"], truncation=True, max_length=MAX_LENGTH)
    
    input_ids = tokenized_full["input_ids"]
    labels = input_ids.copy()
    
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
    per_device_train_batch_size=8,
    per_device_eval_batch_size=8,
    gradient_accumulation_steps=2,
    learning_rate=2e-4,
    logging_steps=10,
    max_steps=MAX_STEPS,
    bf16=True,
    fp16=False,
    optim="adamw_torch",
    eval_strategy="steps",
    eval_steps=50,
    save_strategy="steps",
    save_steps=50,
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
)

print(f"[*] Training PEFT Adapter ({MAX_STEPS} steps, max_length={MAX_LENGTH})...")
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

# ============================================================
# FINE-TUNED INFERENCE & EVALUATION
# ============================================================
print("[*] Loading base model + adapter for post-fine-tune RAG evaluation...")
tokenizer_ft = AutoTokenizer.from_pretrained(MODEL_NAME, padding_side="left")
if tokenizer_ft.pad_token is None:
    tokenizer_ft.pad_token = tokenizer_ft.eos_token

base_model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    torch_dtype=torch.bfloat16,
    device_map="auto",
    attn_implementation="sdpa"
)
model_ft = PeftModel.from_pretrained(base_model, adapter_path)
model_ft.eval()

model_ft_test, model_ft_blind, ft_time = run_rag_inference(
    model_ft,
    tokenizer_ft,
    MODEL_LABEL_FT
)

# Save output JSONL files
print("[*] Saving fine-tuned outputs to JSONL files...")
test_output_path = os.path.join(json_dir, f"{group_name}-all-test-{MODEL_SLUG}-finetuned.jsonl")
blind_output_path = os.path.join(json_dir, f"{group_name}-blind-{MODEL_SLUG}-finetuned.jsonl")
save_to_jsonl(test_output_path, model_ft_test)
save_to_jsonl(blind_output_path, model_ft_blind)

print("[*] Cleaning up fine-tuned model memory before metrics...")
del model_ft
del base_model
del tokenizer_ft
gc.collect()
torch.cuda.empty_cache()

print("[*] Evaluating fine-tuned performance...")
metrics_ft = evaluate_test_predictions(model_ft_test, MODEL_LABEL_FT)
finetuned_json_path = os.path.join(results_dir, f"{MODEL_STEM}_finetuned_test.json")
with open(finetuned_json_path, "w", encoding="utf-8") as f:
    json.dump(metrics_ft, f, indent=4)
print(f"[*] Saved fine-tuned test metrics to: {finetuned_json_path}")

# Rewrite/re-append to report TXT safely
if os.path.exists(master_metrics_path):
    with open(master_metrics_path, 'r', encoding='utf-8') as f:
        content = f.read()
    report_lines = content.split('\n')
    filtered_lines = []
    skip = False
    for line in report_lines:
        if "=== [A4]" in line:
            skip = True
        if skip and line == "":
            skip = False
            continue
        if not skip:
            filtered_lines.append(line)
    while filtered_lines and filtered_lines[-1].strip() == "":
        filtered_lines.pop()
    cleaned_content = "\n".join(filtered_lines) + "\n"
    with open(master_metrics_path, 'w', encoding='utf-8') as f:
        f.write(cleaned_content)

# Append to master metrics report TXT
with open(master_metrics_path, "a", encoding="utf-8") as f:
    f.write("\n=== [A4] QWEN3-1.7B RAG INFERENCE TIME ===\n")
    f.write(f"{MODEL_LABEL_BASE}: {base_time:.2f} seconds\n")
    f.write(f"{MODEL_LABEL_FT}   : {ft_time:.2f} seconds\n")
    f.write("-----------------------------------\n")

    f.write("\n=== [A4] QWEN3-1.7B RAG AUTOMATIC METRICS ===\n")
    f.write(f"[{MODEL_METRIC_KEY_BASE}]\n")
    f.write(f"Exact Match (EM) : {metrics_base['EM']:.2f}%\n")
    f.write(f"sub-Exact Match  : {metrics_base['subEM']:.2f}%\n")
    f.write(f"METEOR Score     : {metrics_base['METEOR']:.2f}%\n\n")
    f.write(f"[{MODEL_METRIC_KEY_FT}]\n")
    f.write(f"Exact Match (EM) : {metrics_ft['EM']:.2f}%\n")
    f.write(f"sub-Exact Match  : {metrics_ft['subEM']:.2f}%\n")
    f.write(f"METEOR Score     : {metrics_ft['METEOR']:.2f}%\n")
    f.write("=========================================\n\n")

    f.write("\n=== [A4] QWEN3-1.7B RAG BERTSCORE METRICS ===\n")
    f.write(f"[{MODEL_METRIC_KEY_BASE}]\n")
    f.write(f"BERTScore F1        : {metrics_base['BERTScore_F1']:.2f}%\n")
    f.write(f"BERTScore Precision : {metrics_base['BERTScore_Precision']:.2f}%\n")
    f.write(f"BERTScore Recall    : {metrics_base['BERTScore_Recall']:.2f}%\n\n")
    f.write(f"[{MODEL_METRIC_KEY_FT}]\n")
    f.write(f"BERTScore F1        : {metrics_ft['BERTScore_F1']:.2f}%\n")
    f.write(f"BERTScore Precision : {metrics_ft['BERTScore_Precision']:.2f}%\n")
    f.write(f"BERTScore Recall    : {metrics_ft['BERTScore_Recall']:.2f}%\n")
    f.write("============================================\n\n")
print(f"[*] Appended pre/fine-tune metrics to: {master_metrics_path}")

# Update inference_times_results.json
times_json_path = os.path.join(results_dir, "inference_times_results.json")
if os.path.exists(times_json_path):
    try:
        with open(times_json_path, "r", encoding="utf-8") as f:
            times_db = json.load(f)
    except Exception:
        times_db = {}
else:
    times_db = {}

times_db[MODEL_METRIC_KEY_BASE] = round(base_time, 2)
times_db[MODEL_METRIC_KEY_FT] = round(ft_time, 2)

try:
    with open(times_json_path, "w", encoding="utf-8") as f:
        json.dump(times_db, f, indent=4)
    print(f"[*] Updated inference times saved back to: {times_json_path}")
except Exception as e:
    print(f"[!] Warning: Could not write updated inference times to JSON: {e}")

# Update b2_automatic_metrics_results.json
b2_json_path = os.path.join(results_dir, "b2_automatic_metrics_results.json")
if os.path.exists(b2_json_path):
    with open(b2_json_path, "r", encoding="utf-8") as f:
        b2_results = json.load(f)
    b2_results[MODEL_METRIC_KEY_BASE] = {
        "EM": metrics_base["EM"],
        "subEM": metrics_base["subEM"],
        "METEOR": metrics_base["METEOR"]
    }
    b2_results[MODEL_METRIC_KEY_FT] = {
        "EM": metrics_ft["EM"],
        "subEM": metrics_ft["subEM"],
        "METEOR": metrics_ft["METEOR"]
    }
    with open(b2_json_path, "w", encoding="utf-8") as f:
        json.dump(b2_results, f, indent=4)

# Update Better_Than_C-3PO_a2_bertscore_results.json
a2_bert_json_path = os.path.join(results_dir, f"{group_name}_a2_bertscore_results.json")
if os.path.exists(a2_bert_json_path):
    with open(a2_bert_json_path, "r", encoding="utf-8") as f:
        a2_bert_results = json.load(f)
    a2_bert_results[MODEL_METRIC_KEY_BASE] = {
        "BERTScore_F1": metrics_base["BERTScore_F1"],
        "BERTScore_Precision": metrics_base["BERTScore_Precision"],
        "BERTScore_Recall": metrics_base["BERTScore_Recall"]
    }
    a2_bert_results[MODEL_METRIC_KEY_FT] = {
        "BERTScore_F1": metrics_ft["BERTScore_F1"],
        "BERTScore_Precision": metrics_ft["BERTScore_Precision"],
        "BERTScore_Recall": metrics_ft["BERTScore_Recall"]
    }
    with open(a2_bert_json_path, "w", encoding="utf-8") as f:
        json.dump(a2_bert_results, f, indent=4)

print("[*] SUCCESS!")

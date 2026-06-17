import os
import gc
import json
import time
import random
import numpy as np
import torch
from datasets import load_from_disk, Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments, Trainer, DataCollatorForSeq2Seq
from peft import LoraConfig, get_peft_model, TaskType, PeftModel
from nltk.translate.meteor_score import meteor_score
from nltk.tokenize import word_tokenize
from bert_score import score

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
#   huggingface-cli download HuggingFaceTB/SmolLM2-360M-Instruct
#   huggingface-cli download roberta-large
# and make sure HF_HOME / NLTK_DATA point to SCRATCH (see SLURM script).
# ============================================================
def preflight_checks():
    import nltk
    # 1) NLTK corpora required by word_tokenize / meteor_score in the
    #    evaluation phase (which runs AFTER training).
    required_nltk = [
        ("tokenizers/punkt", "punkt"),
        ("tokenizers/punkt_tab", "punkt_tab"),  # required by nltk >= 3.8.2
        ("corpora/wordnet", "wordnet"),
        ("corpora/omw-1.4", "omw-1.4"),
    ]
    for resource_path, pkg in required_nltk:
        try:
            nltk.data.find(resource_path)
            continue
        except LookupError:
            pass
        # Attempt download (works on login nodes; fails offline on compute nodes)
        try:
            nltk.download(pkg, quiet=True)
            nltk.data.find(resource_path)
        except LookupError:
            raise SystemExit(
                f"[PREFLIGHT FAILED] NLTK resource '{pkg}' is missing and cannot be "
                f"downloaded (compute nodes are offline).\n"
                f"Fix: on a CINECA LOGIN node run:\n"
                f"  export NLTK_DATA=$SCRATCH/nltk_data\n"
                f"  python -c \"import nltk; nltk.download('{pkg}')\"\n"
                f"and keep NLTK_DATA exported in the SLURM script."
            )
    # 2) BERTScore downloads 'roberta-large' (~1.4 GB) at first use.
    #    Verify it is resolvable from the local HF cache before training.
    try:
        from transformers import AutoConfig
        from transformers import AutoTokenizer as _PreflightTokenizer
        AutoConfig.from_pretrained("roberta-large")
        _PreflightTokenizer.from_pretrained("roberta-large")
    except Exception as exc:
        raise SystemExit(
            "[PREFLIGHT FAILED] 'roberta-large' (needed by BERTScore) is not in the "
            f"local HuggingFace cache and cannot be downloaded offline ({exc}).\n"
            "Fix: on a CINECA LOGIN node run:\n"
            "  export HF_HOME=$SCRATCH/hf_cache\n"
            "  huggingface-cli download roberta-large\n"
            "and keep HF_HOME exported in the SLURM script."
        )
    print("[*] Preflight checks passed: NLTK data and roberta-large are available locally.")

preflight_checks()

# Training length: 80 quick steps by default (reproduces saved results).
# On CINECA you can afford a full pass: export A4_MAX_STEPS=500 in the SLURM
# script (~1 epoch with effective batch size 16) and compare in the report.
MAX_STEPS = int(os.environ.get("A4_MAX_STEPS", "80"))

# Paths and Config
current_dir = os.path.dirname(os.path.abspath(__file__))
root_dir = os.path.abspath(os.path.join(current_dir, ".."))
data_dir = os.path.join(root_dir, "data")
save_path = os.path.normpath(os.path.join(data_dir, "hw2_dataset"))
output_dir = os.path.join(root_dir, "output")
models_dir = os.path.join(output_dir, "models")
json_dir = os.path.join(output_dir, "json")
results_dir = os.path.join(output_dir, "results")
group_name = "Better_Than_C-3PO"
master_metrics_path = os.path.join(output_dir, f"{group_name}-all-metrics-report.txt")

os.makedirs(json_dir, exist_ok=True)
os.makedirs(results_dir, exist_ok=True)

print("[*] Loading dataset...")
final_dataset = load_from_disk(save_path)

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

MODEL_NAME = "HuggingFaceTB/SmolLM2-360M-Instruct"
device = "cuda" if torch.cuda.is_available() else "cpu"

print("[*] Formatting training dataset with exact aligned RAG prompt...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, padding_side="right")
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

# Prepare all training data
ds_train = list(final_dataset['train'])
ds_train = [r for r in ds_train if get_ground_truth_string(r).strip()]

train_data = []
for row in ds_train:
    query = row['query']
    correct_chunk = row['answer']
    short_ans = get_ground_truth_string(row)
    candidates = row['candidate_chunks']
    
    negatives = [c for c in candidates if c != correct_chunk]
    random.shuffle(negatives)
    
    style = random.choice([0, 1, 2, 3])
    if style == 0:
        chunks = [correct_chunk] + negatives[:2]
    elif style == 1:
        chunks = negatives[:1] + [correct_chunk] + negatives[1:2]
    elif style == 2:
        chunks = negatives[:2] + [correct_chunk]
    else:
        chunks = negatives[:3]
        
    chunks = chunks + [""] * (3 - len(chunks))
    
    # Format matches SmolLM2 RAG prompt exactly:
    rag_prompt = """You are a precise question answering assistant. Read the information below and answer the question with a very short phrase, name, date, or number. Do not write full sentences. Do not repeat the question. Provide only the direct answer.

Information:
1. {chunks[0]}
2. {chunks[1]}
3. {chunks[2]}

Question: {query}
Answer:""".format(chunks=chunks, query=query)
        
    user_msg = [{"role": "user", "content": rag_prompt}]
    full_msgs = [{"role": "user", "content": rag_prompt}, {"role": "assistant", "content": short_ans}]
    
    prompt_text = tokenizer.apply_chat_template(user_msg, tokenize=False, add_generation_prompt=True)
    full_text = tokenizer.apply_chat_template(full_msgs, tokenize=False, add_generation_prompt=False)
    
    train_data.append({"prompt": prompt_text, "full_text": full_text})

def tokenize_function(example):
    tokenized_full = tokenizer(example["full_text"], truncation=True, max_length=512)
    tokenized_prompt = tokenizer(example["prompt"], truncation=True, max_length=512)
    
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
    output_dir=models_dir,
    per_device_train_batch_size=8,
    gradient_accumulation_steps=2,
    learning_rate=2e-4,
    logging_steps=10,
    max_steps=MAX_STEPS,
    bf16=True,
    fp16=False,
    optim="adamw_torch",
    report_to="none"
)

trainer = Trainer(
    model=model,
    train_dataset=train_dataset,
    data_collator=DataCollatorForSeq2Seq(tokenizer, pad_to_multiple_of=8, return_tensors="pt", padding=True),
    args=training_args,
)

print(f"[*] Training PEFT Adapter ({MAX_STEPS} steps)...")
trainer.train()

adapter_path = os.path.join(models_dir, "smollm2-rag-lora")
print(f"[*] Saving adapter to {adapter_path}...")
trainer.model.save_pretrained(adapter_path)

# Clear VRAM
print("[*] Cleaning up training memory...")
del model
del trainer
gc.collect()
torch.cuda.empty_cache()

# ============================================================
# INFERENCE & EVALUATION
# ============================================================
print("[*] Loading base model + adapter for evaluation...")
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

# Reconstruct top-k indices and text chunks (simulate notebook's variables)
top_k = 3
hw1_results_test_path = os.path.join(data_dir, "Better_Than_C-3PO-test-all-MiniLM-L6-v2-mnrl.jsonl")
hw1_results_blind_path = os.path.join(data_dir, "Better_Than_C-3PO-blind-all-MiniLM-L6-v2-mnrl.jsonl")

top_k_indices_dict = {}
def load_hw1_rankings(filepath):
    if os.path.exists(filepath):
        with open(filepath, 'r', encoding='utf-8') as f:
            for line in f:
                data = json.loads(line)
                for q_id, ranked_indices in data.items():
                    top_k_indices_dict[q_id] = ranked_indices[:top_k]

load_hw1_rankings(hw1_results_test_path)
load_hw1_rankings(hw1_results_blind_path)

query_to_text_chunks = {}
for split_name in ['test', 'blind']:
    dataset_split = final_dataset[split_name]
    for row in dataset_split:
        q_id = row['query_id']
        if q_id in top_k_indices_dict:
            top_indices = top_k_indices_dict[q_id]
            candidates = row['candidate_chunks']
            chunk_texts = [candidates[idx] for idx in top_indices]
            query_to_text_chunks[q_id] = chunk_texts

def smollm2_inference(model_obj, tokenizer_obj, query_list):
    messages_list = [{"role": "user", "content": q} for q in query_list]
    # add_generation_prompt=True is REQUIRED: the LoRA adapter was trained with
    # labels masked up to the prompt built with add_generation_prompt=True, so
    # inference must present the exact same prefix (user turn + assistant header).
    input_texts = [
        tokenizer_obj.apply_chat_template([msg], tokenize=False, add_generation_prompt=True)
        for msg in messages_list
    ]
    inputs = tokenizer_obj(input_texts, return_tensors="pt", padding=True).to(model_obj.device)
    
    with torch.no_grad():
        outputs = model_obj.generate(
            **inputs, 
            max_new_tokens=50, 
            do_sample=False
        )
    
    results = []
    for i, output in enumerate(outputs):
        generated_tokens = output[len(inputs.input_ids[i]):]
        content = tokenizer_obj.decode(generated_tokens, skip_special_tokens=True).strip()
        results.append(content)
    return results, input_texts

model_ft_test = {}
model_ft_blind = {}

batch_size = 32
start_time = time.time()

for split_name, target_dict in [('test', model_ft_test), ('blind', model_ft_blind)]:
    q_ids_list = final_dataset[split_name]['query_id']
    queries_list = final_dataset[split_name]['query']
    prompted_queries_list = []

    for i in range(0, len(queries_list)):
        query = queries_list[i]
        retrieved_chunks = query_to_text_chunks.get(str(q_ids_list[i]), [])
        retrieved_chunks = retrieved_chunks + [""] * (3 - len(retrieved_chunks))
        
        # Exact RAG template from SmolLM2 RAG in B1
        rag_prompt = """You are a precise question answering assistant. Read the information below and answer the question with a very short phrase, name, date, or number. Do not write full sentences. Do not repeat the question. Provide only the direct answer.

Information:
1. {retrieved_chunks[0]}
2. {retrieved_chunks[1]}
3. {retrieved_chunks[2]}

Question: {query}
Answer:""".format(retrieved_chunks=retrieved_chunks, query=query)
        prompted_queries_list.append(rag_prompt)

    for i in range(0, len(prompted_queries_list), batch_size):
        batch_queries = prompted_queries_list[i:i+batch_size]
        batch_q_ids = q_ids_list[i:i+batch_size]
        print(f"Processing fine-tuned {split_name} RAG query {i+1}/{len(prompted_queries_list)}")
        
        results_ft, _ = smollm2_inference(model_ft, tokenizer_ft, batch_queries)
        
        for q_id, res_ft, clean_prompt in zip(batch_q_ids, results_ft, batch_queries):
            # Strip template prefix if present
            prefix_to_remove = "assistant"
            if res_ft.lower().startswith(prefix_to_remove):
                res_ft = res_ft[len(prefix_to_remove):].strip()
            target_dict[q_id] = {"response": res_ft, "prompt": clean_prompt}

time_taken = time.time() - start_time
print(f"[*] SmolLM2 Fine-Tuned RAG finished in {time_taken:.2f} seconds.")

# Save output JSONL files
print("[*] Saving Fine-Tuned outputs to JSONL files...")
def save_to_jsonl(filepath, results_dict):
    with open(filepath, 'w', encoding='utf-8') as f:
        for query_id, output in results_dict.items():
            line_data = {
                "query_id": query_id, 
                "retrieved_chunks": top_k_indices_dict.get(str(query_id), []), 
                "augmented_prompt": output['prompt'], 
                "generated_answer": output['response']
            }
            f.write(json.dumps(line_data, ensure_ascii=False) + '\n')
    print(f"[*] Successfully saved to: {filepath}")

test_output_path = os.path.join(json_dir, f"{group_name}-all-test-smollm2-finetuned.jsonl")
blind_output_path = os.path.join(json_dir, f"{group_name}-blind-smollm2-finetuned.jsonl")
save_to_jsonl(test_output_path, model_ft_test)
save_to_jsonl(blind_output_path, model_ft_blind)

# ============================================================
# EVALUATE METRICS
# ============================================================
print("[*] Evaluating Fine-Tuned performance...")
ground_truths = {
    row['query_id']: get_ground_truth_string(row)
    for row in final_dataset['test']
}

total_em, total_sub_em, total_meteor, count = 0, 0, 0, 0
preds_for_bert = []
refs_for_bert = []

for qid, pred_data in model_ft_test.items():
    if str(qid) in ground_truths:
        pred_text = pred_data['response']
        truth_text = ground_truths[str(qid)]
        
        total_em += exact_match_score(pred_text, truth_text)
        total_sub_em += sub_em_score(pred_text, truth_text)
        total_meteor += calculate_meteor(pred_text, truth_text)
        
        preds_for_bert.append(pred_text if pred_text.strip() else "Empty")
        refs_for_bert.append(truth_text)
        count += 1

metrics_ft = {
    "EM": (total_em / count) * 100 if count > 0 else 0.0,
    "subEM": (total_sub_em / count) * 100 if count > 0 else 0.0,
    "METEOR": (total_meteor / count) * 100 if count > 0 else 0.0
}

print("[*] Computing BERTScore on GPU...")
try:
    P, R, F1 = score(preds_for_bert, refs_for_bert, lang="en", verbose=False, device=str(device))
    metrics_ft["BERTScore_F1"] = np.mean(F1.tolist()) * 100
    metrics_ft["BERTScore_Precision"] = np.mean(P.tolist()) * 100
    metrics_ft["BERTScore_Recall"] = np.mean(R.tolist()) * 100
except Exception as e:
    print(f"[!] BERTScore computation failed: {e}. Using zero values.")
    metrics_ft["BERTScore_F1"] = 0.0
    metrics_ft["BERTScore_Precision"] = 0.0
    metrics_ft["BERTScore_Recall"] = 0.0

print("\n=== [A4] SMOLLM2 FINE-TUNED RAG METRICS ===")
print(f"Exact Match:  {metrics_ft['EM']:.2f}%")
print(f"Sub-EM:       {metrics_ft['subEM']:.2f}%")
print(f"METEOR:       {metrics_ft['METEOR']:.2f}%")
print(f"BERTScore F1: {metrics_ft['BERTScore_F1']:.2f}%")
print("==========================================\n")

# Save results to smollm2_finetuned_test.json
finetuned_json_path = os.path.join(results_dir, "smollm2_finetuned_test.json")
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
    f.write("\n=== [A4] SMOLLM2 FINE-TUNED RAG INFERENCE TIME ===\n")
    f.write(f"SmolLM2 Finetuned: {time_taken:.2f} seconds\n")
    f.write("-----------------------------------\n")
    
    f.write("\n=== [A4] SMOLLM2 FINE-TUNED RAG AUTOMATIC METRICS ===\n")
    f.write("[SmolLM2_Finetuned]\n")
    f.write(f"Exact Match (EM) : {metrics_ft['EM']:.2f}%\n")
    f.write(f"sub-Exact Match  : {metrics_ft['subEM']:.2f}%\n")
    f.write(f"METEOR Score     : {metrics_ft['METEOR']:.2f}%\n")
    f.write("=========================================\n\n")

    f.write("\n=== [A4] SMOLLM2 FINE-TUNED RAG BERTSCORE METRICS ===\n")
    f.write("[SmolLM2_Finetuned]\n")
    f.write(f"BERTScore F1        : {metrics_ft['BERTScore_F1']:.2f}%\n")
    f.write(f"BERTScore Precision : {metrics_ft['BERTScore_Precision']:.2f}%\n")
    f.write(f"BERTScore Recall    : {metrics_ft['BERTScore_Recall']:.2f}%\n")
    f.write("============================================\n\n")
print(f"[*] Appended fine-tuned metrics to: {master_metrics_path}")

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

times_db["SmolLM2_Finetuned"] = round(time_taken, 2)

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
    b2_results["SmolLM2_Finetuned"] = {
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
    a2_bert_results["SmolLM2_Finetuned"] = {
        "BERTScore_F1": metrics_ft["BERTScore_F1"],
        "BERTScore_Precision": metrics_ft["BERTScore_Precision"],
        "BERTScore_Recall": metrics_ft["BERTScore_Recall"]
    }
    with open(a2_bert_json_path, "w", encoding="utf-8") as f:
        json.dump(a2_bert_results, f, indent=4)

print("[*] Unloading model_ft to free memory...")
del model_ft
del base_model
gc.collect()
torch.cuda.empty_cache()

print("[*] SUCCESS!")

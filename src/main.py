# %% [markdown]
# # Setup

# %%
# from google.colab import drive
# drive.mount('/content/drive')

# %%
# Imports
import os
import gc
import time
import json
import pandas as pd
import numpy as np
import torch
from bert_score import score
from datasets import load_dataset, DatasetDict, load_from_disk
from transformers import set_seed, AutoTokenizer, AutoModelForCausalLM
from sklearn.metrics import confusion_matrix

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "true")
set_seed(42)

# Paths
current_dir = os.getcwd()

root_dir = os.path.abspath(os.path.join(current_dir, ".."))
#root_dir = os.path.abspath(os.path.join("/content/drive/MyDrive/mnlp_hw_2/"))
print(root_dir)

data_dir = os.path.join(root_dir, "data")
save_path = os.path.join(data_dir, "hw2_dataset")
save_path = os.path.normpath(save_path)

output_dir = os.path.join(root_dir, "output")
models_dir = os.path.join(output_dir, "models")
images_dir = os.path.join(output_dir, "images")
json_dir = os.path.join(output_dir, "json")
results_dir = os.path.join(output_dir, "results")

os.makedirs(data_dir, exist_ok=True)
os.makedirs(output_dir, exist_ok=True)
os.makedirs(models_dir, exist_ok=True)
os.makedirs(images_dir, exist_ok=True)
os.makedirs(json_dir, exist_ok=True)
os.makedirs(results_dir, exist_ok=True)

group_name = "Better_Than_C-3PO"

# TXT Logger for report
master_metrics_path = os.path.join(output_dir, f"{group_name}-all-metrics-report.txt")

# %%
# START GLOBAL TIMER
PIPELINE_START_TIME = time.time()
print(f"[*] Pipeline Execution Started at: {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(PIPELINE_START_TIME))}")

# %%
# Hardware Acceleration Setup 
if torch.cuda.is_available():
    device = torch.device("cuda")
elif torch.backends.mps.is_available():
    device = torch.device("mps")
else:
    device = torch.device("cpu")
print(f"Using device: {device}")

# Runtime parameters tuned for one 64 GB A100. Every value can be overridden
# from the SLURM environment without changing the evaluation logic.
if device.type == "cuda":
    MODEL_DTYPE = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
elif device.type == "mps":
    MODEL_DTYPE = torch.float16
else:
    MODEL_DTYPE = torch.float32

GENERATION_BATCH_SIZE = int(os.getenv("MAIN_GENERATION_BATCH_SIZE", "64"))
LONG_PROMPT_BATCH_SIZE = int(os.getenv("MAIN_LONG_PROMPT_BATCH_SIZE", "64"))
JUDGE_BATCH_SIZE = int(os.getenv("MAIN_JUDGE_BATCH_SIZE", "64"))
REWARD_BATCH_SIZE = int(os.getenv("MAIN_REWARD_BATCH_SIZE", "128"))
A3_GENERATION_BATCH_SIZE = int(os.getenv("MAIN_A3_BATCH_SIZE", "128"))
BERTSCORE_BATCH_SIZE = int(os.getenv("MAIN_BERTSCORE_BATCH_SIZE", "64"))
DIRECT_ANSWER_MAX_NEW_TOKENS = int(os.getenv("MAIN_MAX_NEW_TOKENS", "48"))
FEWSHOT_MAX_NEW_TOKENS = int(os.getenv("MAIN_FEWSHOT_MAX_NEW_TOKENS", "64"))
A3_MAX_NEW_TOKENS = int(os.getenv("MAIN_A3_MAX_NEW_TOKENS", "48"))

print(
    f"[*] Runtime config: dtype={MODEL_DTYPE}, batch={GENERATION_BATCH_SIZE}, "
    f"long_batch={LONG_PROMPT_BATCH_SIZE}, judge_batch={JUDGE_BATCH_SIZE}, "
    f"A3_batch={A3_GENERATION_BATCH_SIZE}"
)

# Global dictionary
inference_times = {}

# %%
# Utility functions to SAVE and LOAD intermediate results
def save_run_results(data, filename):
    file_path = os.path.join(results_dir, filename)
    with open(file_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=4)
    print(f"[*] Run results saved to: {file_path}")

def load_run_results(filename):
    file_path = os.path.join(results_dir, filename)
    if os.path.exists(file_path):
        with open(file_path, "r", encoding="utf-8") as f:
            return json.load(f)
    print(f"[!] No saved results found at: {file_path}")
    return None

# %%
# Loading the Dataset
print("[*] Checking for local dataset...")

if os.path.exists(save_path):
    print(f"[*] Local dataset found at {save_path}. Loading from disk...")
    final_dataset = load_from_disk(save_path)

    ds_train = final_dataset['train']
    ds_dev = final_dataset['dev']
    ds_test = final_dataset['test']
    ds_blind = final_dataset['blind']
    print("[*] Dataset splits loaded successfully.")

else:
    print("[*] Local dataset not found. Downloading from HuggingFace...")
    ds = load_dataset("sapienzanlp-course-materials/hw-mnlp-2026")

    # Select columns and create splits
    columns_to_keep = [
        'wikipedia_title', 'wikidata_id', 'query', 'query_id', 
        'candidate_chunks', 'n_candidates', 'answer', 'answer_pos', 'short_answer'
    ]
    ds = ds.select_columns(columns_to_keep)

    ds_train_dev = ds['train'].train_test_split(test_size=0.15, seed=42)
    ds_train = ds_train_dev['train']
    ds_dev = ds_train_dev['test']
    ds_test = ds['test']
    ds_blind = ds['blind']

    print("[*] Dataset splits created successfully.")

    final_dataset = DatasetDict({
        'train': ds_train,
        'dev': ds_dev,
        'test': ds_test,
        'blind': ds_blind
    })

    final_dataset.save_to_disk(save_path)
    print(f"[*] Successfully saved the filtered dataset to: {save_path}")

# %%
# Loading Top-K Retrieved Chunks from HW1 using the Best Model: all-MiniLM-L6-v2 MNRL
top_k = 3

hw1_results_test_path = os.path.join(data_dir, "Better_Than_C-3PO-test-all-MiniLM-L6-v2-mnrl.jsonl")
hw1_results_blind_path = os.path.join(data_dir, "Better_Than_C-3PO-blind-all-MiniLM-L6-v2-mnrl.jsonl")

top_k_indices_dict = {}

# Loads HW1 top-k retrieved chunks from a JSONL file
def load_hw1_rankings(filepath):
    print(f"[*] Loading HW1 retrievals from: {filepath}")
    loaded_count = 0
    if os.path.exists(filepath):
        with open(filepath, 'r', encoding='utf-8') as f:
            for line in f:
                data = json.loads(line)
                for q_id, ranked_indices in data.items():
                    top_k_indices_dict[q_id] = ranked_indices[:top_k]
                    loaded_count += 1
        print(f"[*] Successfully loaded rankings for {loaded_count} queries.")
    else:
        print(f"[!] Error: File not found at {filepath}")

load_hw1_rankings(hw1_results_test_path)
load_hw1_rankings(hw1_results_blind_path)

query_to_text_chunks = {}

print(f"[*] Extracting chunk texts for top-{top_k} indices...")

# Maps top-k retrieved chunk indices to their actual texts
for split_name in ['test', 'blind']:
    dataset_split = final_dataset[split_name]
    for row in dataset_split:
        q_id = row['query_id']
        if q_id in top_k_indices_dict:
            top_indices = top_k_indices_dict[q_id]
            candidates = row['candidate_chunks']
            
            chunk_texts = [candidates[idx] for idx in top_indices]
            query_to_text_chunks[q_id] = chunk_texts

print(f"[*] Ready! Extracted text chunks for {len(query_to_text_chunks)} queries.")

# %% [markdown]
# # B1 Requirement

# %% [markdown]
# ### Core Functions

# %%
def qwen_inference(model, tokenizer, query):
    # Ensure pad token is set
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    #qwen inference as implemented in Hugging Face model page using batch
    queries_list = query if isinstance(query, list) else [query]
    messages_list = [{"role": "user", "content": q} for q in queries_list]
    
    # Apply chat template for each query
    texts = []
    for messages in [[msg] for msg in messages_list]:
        try:
            text = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False
            )
        except TypeError:
            text = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True
            )
        texts.append(text)
    
    model_inputs = tokenizer(texts, return_tensors="pt", padding=True).to(model.device)
    
    generated_ids = model.generate(
        **model_inputs,
        max_new_tokens=DIRECT_ANSWER_MAX_NEW_TOKENS,
        do_sample=False
    )
    
    results = []
    for i, gen_ids in enumerate(generated_ids):
        # Extract only new tokens
        output_ids = gen_ids[len(model_inputs.input_ids[i]):].tolist()
        content = tokenizer.decode(output_ids, skip_special_tokens=True).strip("\n")
        results.append(content.strip())
    
    return results, texts


def smollm2_inference(model, tokenizer, query):

    # Ensure pad token is set
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        
    #smollm2 inference as implemented in Hugging Face model page using batch
    messages_list = [{"role": "user", "content": q} for q in query] if isinstance(query, list) else [{"role": "user", "content": query}]
    input_texts = [tokenizer.apply_chat_template([msg], tokenize=False, add_generation_prompt=True) for msg in messages_list]
    
    inputs = tokenizer(input_texts, return_tensors="pt", padding=True).to(model.device)
    
    # Generate batch 
    outputs = model.generate(
        **inputs, 
        max_new_tokens=DIRECT_ANSWER_MAX_NEW_TOKENS,
        do_sample=False
    )
    
    results = []
    for i, output in enumerate(outputs):
        # Safe decoding using input text length to get only new tokens
        generated_tokens = output[len(inputs.input_ids[i]):]
        content = tokenizer.decode(generated_tokens, skip_special_tokens=True).strip()
        results.append(content)

    return results, input_texts


# %%
# Hard Memory Cleanup before loading models
print("[*] Performing deep GPU memory cleanup...")

# Delete models and tokenizers if they are hanging in memory from previous runs
for obj_name in ['model_1', 'tokenizer_1', 'model_2', 'tokenizer_2']:
    if obj_name in globals():
        del globals()[obj_name]
        print(f"    - Deleted {obj_name} from global memory")

gc.collect()

if torch.cuda.is_available():
    torch.cuda.empty_cache()
    torch.cuda.ipc_collect()
    print(f"[*] GPU memory cleared! (Allocated: {torch.cuda.memory_allocated()/(1024**2):.2f} MB)")
else:
    print("[*] No CUDA GPU detected for cleanup.")

# %% [markdown]
# ### Model 1: Qwen Execution (Baseline, RAG, Oracle)

# %%
MODEL_1_NAME = "Qwen/Qwen3-0.6B"
print(f"[*] Loading Model 1: {MODEL_1_NAME}")

tokenizer_1 = AutoTokenizer.from_pretrained(MODEL_1_NAME, padding_side='left')
if tokenizer_1.pad_token is None:
    tokenizer_1.pad_token = tokenizer_1.eos_token
model_1 = AutoModelForCausalLM.from_pretrained(
    MODEL_1_NAME,
    device_map=device,
    dtype=MODEL_DTYPE,
    attn_implementation="sdpa"
)
model_1.eval()

model_1_baseline_test = {}
model_1_baseline_blind = {}
model_1_rag_test = {}
model_1_rag_blind = {}
model_1_oracle_test = {}

batch_size = GENERATION_BATCH_SIZE

# QWEN BASELINE

print("[*] Starting Qwen Baseline Generation...")
start_time = time.time()

for split_name, target_dict in [('test', model_1_baseline_test), ('blind', model_1_baseline_blind)]:
    q_ids_list = final_dataset[split_name]['query_id']
    queries_list = final_dataset[split_name]['query']
    
    for i in range(0, len(queries_list), batch_size):
        batch_queries = queries_list[i:i+batch_size]
        batch_q_ids = q_ids_list[i:i+batch_size]
        print(f"Processing {split_name} baseline query {i+1}/{len(queries_list)}")
        
        batch_queries_formatted = [
            "Answer this question directly and concisely with a very short phrase, name, date, or number. Do not write full sentences. Provide only the direct answer.\n\nQuestion: {query}".format(query=q)
            for q in batch_queries
        ]
        results_1, _ = qwen_inference(model_1, tokenizer_1, batch_queries_formatted)
        
        for q_id, res1, clean_prompt in zip(batch_q_ids, results_1, batch_queries_formatted):
            target_dict[q_id] = {"response": res1, "prompt": clean_prompt}

inference_times['Qwen_Baseline'] = time.time() - start_time
print(f"[*] Qwen Baseline finished in {inference_times['Qwen_Baseline']:.2f} seconds.")

# QWEN RAG

print("[*] Starting Qwen RAG Generation...")
start_time = time.time()

for split_name, target_dict in [('test', model_1_rag_test), ('blind', model_1_rag_blind)]:
    q_ids_list = final_dataset[split_name]['query_id']
    queries_list = final_dataset[split_name]['query']
    prompted_queries_list = []

    for i in range(0, len(queries_list)):
        query = queries_list[i]
        retrieved_chunks = query_to_text_chunks.get(str(q_ids_list[i]), [])

        retrieved_chunks = retrieved_chunks + [""] * (3 - len(retrieved_chunks))
        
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
        print(f"Processing {split_name} RAG query {i+1}/{len(prompted_queries_list)}")
        
        results_1, _ = qwen_inference(model_1, tokenizer_1, batch_queries)
        
        for q_id, res1, clean_prompt in zip(batch_q_ids, results_1, batch_queries):
            target_dict[q_id] = {"response": res1, "prompt": clean_prompt}

inference_times['Qwen_RAG'] = time.time() - start_time
print(f"[*] Qwen RAG finished in {inference_times['Qwen_RAG']:.2f} seconds.")

# QWEN ORACLE

print("[*] Starting Qwen Oracle Generation (Test set only)...")
start_time = time.time()

q_ids_list = final_dataset['test']['query_id']
queries_list = final_dataset['test']['query']
prompted_queries_list = []

for i in range(0, len(queries_list)):
    query = queries_list[i]
    retrieved_chunks = query_to_text_chunks.get(str(q_ids_list[i]), []).copy()
    retrieved_chunks = retrieved_chunks + [""] * (3 - len(retrieved_chunks))
    correct_answer = final_dataset['test'][i]['answer']
    
    if correct_answer in retrieved_chunks:
        retrieved_chunks.remove(correct_answer)
    else:
        retrieved_chunks.pop()
    retrieved_chunks.insert(0, correct_answer)
            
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
    print(f"Processing test Oracle query {i+1}/{len(prompted_queries_list)}")
    
    results_1, _ = qwen_inference(model_1, tokenizer_1, batch_queries)
    
    for q_id, res1, clean_prompt in zip(batch_q_ids, results_1, batch_queries):
        model_1_oracle_test[q_id] = {"response": res1, "prompt": clean_prompt}

inference_times['Qwen_Oracle'] = time.time() - start_time
print(f"[*] Qwen Oracle finished in {inference_times['Qwen_Oracle']:.2f} seconds.")

print("[*] Unloading Qwen to free up CUDA memory...")
del model_1
del tokenizer_1
gc.collect()
torch.cuda.empty_cache()


# %% [markdown]
# ### File Saving & Time

# %%
print("[*] Saving Qwen output files...")

if 'save_to_jsonl' not in globals():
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

# RAG OUTPUTS (json_dir)
save_to_jsonl(os.path.join(json_dir, f"{group_name}-all-test-qwen-rag.jsonl"), model_1_rag_test)
save_to_jsonl(os.path.join(json_dir, f"{group_name}-blind-qwen-rag.jsonl"), model_1_rag_blind)

# BASELINE & ORACLE OUTPUTS (results_dir)
save_run_results(model_1_baseline_test, "qwen_baseline_test.json")
save_run_results(model_1_baseline_blind, "qwen_baseline_blind.json")
save_run_results(model_1_oracle_test, "qwen_oracle_test.json")

print("[*] Qwen generations saved successfully!")

# Log Qwen times
with open(master_metrics_path, "a", encoding="utf-8") as f:
    f.write("=== [B1] SMALL LM INFERENCE TIMES ===\n")
    f.write(f"Qwen3 Baseline:   {inference_times.get('Qwen_Baseline', 0):.2f} seconds\n")
    f.write(f"Qwen3 RAG:        {inference_times.get('Qwen_RAG', 0):.2f} seconds\n")
    f.write(f"Qwen3 Oracle:     {inference_times.get('Qwen_Oracle', 0):.2f} seconds\n")
    f.write("-" * 35 + "\n")
print(f"[*] Qwen times successfully appended to {master_metrics_path}")

# %% [markdown]
# ### Model 2: SmolLM2 Execution (Baseline, RAG, Oracle)

# %%
MODEL_2_NAME = "HuggingFaceTB/SmolLM2-360M-Instruct"
print(f"[*] Loading Model 2: {MODEL_2_NAME}")

tokenizer_2 = AutoTokenizer.from_pretrained(MODEL_2_NAME, padding_side='left')
if tokenizer_2.pad_token is None:
    tokenizer_2.pad_token = tokenizer_2.eos_token
model_2 = AutoModelForCausalLM.from_pretrained(
    MODEL_2_NAME,
    device_map=device,
    dtype=MODEL_DTYPE,
    attn_implementation="sdpa"
)
model_2.eval()

model_2_baseline_test = {}
model_2_baseline_blind = {}
model_2_rag_test = {}
model_2_rag_blind = {}
model_2_oracle_test = {}


# SMOLLM2 BASELINE

print("[*] Starting SmolLM2 Baseline Generation...")
start_time = time.time()

for split_name, target_dict in [('test', model_2_baseline_test), ('blind', model_2_baseline_blind)]:
    q_ids_list = final_dataset[split_name]['query_id']
    queries_list = final_dataset[split_name]['query']
    
    for i in range(0, len(queries_list), batch_size):
        batch_queries = queries_list[i:i+batch_size]
        batch_q_ids = q_ids_list[i:i+batch_size]
        print(f"Processing {split_name} baseline query {i+1}/{len(queries_list)}")
        
        batch_queries_formatted = [
            "Answer this question directly and concisely with a very short phrase, name, date, or number. Do not write full sentences. Provide only the direct answer.\n\nQuestion: {query}".format(query=q)
            for q in batch_queries
        ]
        results_2, _ = smollm2_inference(model_2, tokenizer_2, batch_queries_formatted)
        
        for q_id, res2, clean_prompt in zip(batch_q_ids, results_2, batch_queries_formatted):
            target_dict[q_id] = {"response": res2, "prompt": clean_prompt}

inference_times['Smol_Baseline'] = time.time() - start_time
print(f"[*] SmolLM2 Baseline finished in {inference_times['Smol_Baseline']:.2f} seconds.")

# SMOLLM2 RAG

print("[*] Starting SmolLM2 RAG Generation...")
start_time = time.time()

for split_name, target_dict in [('test', model_2_rag_test), ('blind', model_2_rag_blind)]:
    q_ids_list = final_dataset[split_name]['query_id']
    queries_list = final_dataset[split_name]['query']
    prompted_queries_list = []

    for i in range(0, len(queries_list)):
        query = queries_list[i]
        retrieved_chunks = query_to_text_chunks.get(str(q_ids_list[i]), [])
        retrieved_chunks = retrieved_chunks + [""] * (3 - len(retrieved_chunks))
        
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
        print(f"Processing {split_name} RAG query {i+1}/{len(prompted_queries_list)}")
        
        results_2, _ = smollm2_inference(model_2, tokenizer_2, batch_queries)
        
        for q_id, res2, clean_prompt in zip(batch_q_ids, results_2, batch_queries):
            target_dict[q_id] = {"response": res2, "prompt": clean_prompt}

inference_times['Smol_RAG'] = time.time() - start_time
print(f"[*] SmolLM2 RAG finished in {inference_times['Smol_RAG']:.2f} seconds.")


# SMOLLM2 ORACLE 

print("[*] Starting SmolLM2 Oracle Generation (Test set only)...")
start_time = time.time()

q_ids_list = final_dataset['test']['query_id']
queries_list = final_dataset['test']['query']
prompted_queries_list = []

for i in range(0, len(queries_list)):
    query = queries_list[i]
    retrieved_chunks = query_to_text_chunks.get(str(q_ids_list[i]), []).copy()
    retrieved_chunks = retrieved_chunks + [""] * (3 - len(retrieved_chunks))
    correct_answer = final_dataset['test'][i]['answer']
    
    if correct_answer in retrieved_chunks:
        retrieved_chunks.remove(correct_answer)
    else:
        retrieved_chunks.pop()
    retrieved_chunks.insert(0, correct_answer)
            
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
    print(f"Processing test Oracle query {i+1}/{len(prompted_queries_list)}")
    
    results_2, _ = smollm2_inference(model_2, tokenizer_2, batch_queries)
    
    for q_id, res2, clean_prompt in zip(batch_q_ids, results_2, batch_queries):
        model_2_oracle_test[q_id] = {"response": res2, "prompt": clean_prompt}

inference_times['Smol_Oracle'] = time.time() - start_time
print(f"[*] SmolLM2 Oracle finished in {inference_times['Smol_Oracle']:.2f} seconds.")

print("[*] Unloading SmolLM2 to free up CUDA memory...")
del model_2
del tokenizer_2
gc.collect()
torch.cuda.empty_cache()


# %% [markdown]
# ### File Saving & Time

# %%
print("[*] Saving SmolLM2 output files...")

if 'save_to_jsonl' not in globals():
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

# RAG OUTPUTS (json_dir)
save_to_jsonl(os.path.join(json_dir, f"{group_name}-all-test-smollm2-rag.jsonl"), model_2_rag_test)
save_to_jsonl(os.path.join(json_dir, f"{group_name}-blind-smollm2-rag.jsonl"), model_2_rag_blind)

# BASELINE & ORACLE OUTPUTS (results_dir)
save_run_results(model_2_baseline_test, "smollm2_baseline_test.json")
save_run_results(model_2_baseline_blind, "smollm2_baseline_blind.json")
save_run_results(model_2_oracle_test, "smollm2_oracle_test.json")

print("[*] SmolLM2 generations saved successfully!")

# Log SmolLM2 times
with open(master_metrics_path, "a", encoding="utf-8") as f:
    f.write(f"SmolLM2 Baseline: {inference_times.get('Smol_Baseline', 0):.2f} seconds\n")
    f.write(f"SmolLM2 RAG:      {inference_times.get('Smol_RAG', 0):.2f} seconds\n")
    f.write(f"SmolLM2 Oracle:   {inference_times.get('Smol_Oracle', 0):.2f} seconds\n")
    f.write("=====================================\n\n")
print(f"[*] SmolLM2 times successfully appended to {master_metrics_path}")

# %% [markdown]
# ### Generation Sanity Check

# %%
import os, json, glob
from collections import Counter

def check_generations(jsonl_path, label=None):
    label = label or os.path.basename(jsonl_path)
    if not os.path.exists(jsonl_path):
        print(f"[!] MISSING: {jsonl_path}"); return
    answers, echoed, empty = [], 0, 0
    with open(jsonl_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line: continue
            o = json.loads(line)
            ans = str(o.get("generated_answer", "")).strip()
            prm = str(o.get("augmented_prompt", ""))
            answers.append(ans)
            if ans == "": empty += 1
            if ans and ans in prm: echoed += 1          
    n = len(answers)
    if n == 0:
        print(f"[!] EMPTY FILE: {label}"); return
    lens = [len(a.split()) for a in answers]
    counts = Counter(answers)
    top_ans, top_n = counts.most_common(1)[0]
    uniq = len(counts)
    print(f"--- {label}  (n={n}) ---")
    print(f"    empty answers      : {empty} ({empty/n*100:.1f}%)")
    print(f"    echoed-from-prompt : {echoed} ({echoed/n*100:.1f}%)")
    print(f"    unique answers     : {uniq} ({uniq/n*100:.1f}%)")
    print(f"    most common answer : {top_n}x  -> {top_ans[:50]!r}")
    print(f"    avg / max words    : {sum(lens)/n:.1f} / {max(lens)}")
    flags = []
    if empty/n > 0.02:            flags.append("many EMPTY answers")
    if uniq/n < 0.5:              flags.append("LOW diversity (possible collapse)")
    if top_n/n > 0.1:            flags.append("one answer dominates")
    if echoed/n > 0.1:           flags.append("answers echo the prompt")
    print(f"    -> {'[!!] ' + '; '.join(flags) if flags else '[OK] looks healthy'}\n")

# locate json dir
_dirs = [d for d in [globals().get('json_dir'),
                     os.path.join(globals().get('output_dir',''), "json"),
                     os.path.join("output", "json")] if d and os.path.isdir(d)]
JSON_DIR = _dirs[0]
GROUP = group_name if 'group_name' in globals() else "Better_Than_C-3PO"

print("[*] B1 generation sanity (test RAG outputs):\n")
for path in sorted(glob.glob(os.path.join(JSON_DIR, f"{GROUP}-all-test-*-rag.jsonl"))):
    check_generations(path)


# %% [markdown]
# ### Cleaning

# %%
model_1_baseline_test.clear()
model_1_baseline_blind.clear()
model_1_rag_test.clear()
model_1_rag_blind.clear()
model_1_oracle_test.clear()

model_2_baseline_test.clear()
model_2_baseline_blind.clear()
model_2_rag_test.clear()
model_2_rag_blind.clear()
model_2_oracle_test.clear()
gc.collect()

# %% [markdown]
# # B2 Requirement

# %% [markdown]
# ### Evaluation Metrics Setup

# %%
def get_ground_truth_string(row):
    sa = row.get('short_answer')
    if sa:
        if isinstance(sa, list):
            return sa[0] if len(sa) > 0 else row.get('answer', '')
        return sa
    return row.get('answer', '')

import re
import string
import nltk
import pandas as pd
import random
from sklearn.metrics import cohen_kappa_score

print("[*] Downloading required NLTK data for METEOR...")
nltk.download('wordnet', quiet=True)
nltk.download('punkt', quiet=True)
nltk.download('omw-1.4', quiet=True)
from nltk.translate.meteor_score import meteor_score
from nltk.tokenize import word_tokenize

# Removing articles and normalizing text
def normalize_answer(s):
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

# Calculating Exact Match (EM)
def exact_match_score(prediction, ground_truth):
   
    return int(normalize_answer(prediction) == normalize_answer(ground_truth))

# Calculating subEM
def sub_em_score(prediction, ground_truth):
    pred_norm = normalize_answer(prediction)
    truth_norm = normalize_answer(ground_truth)
    if not truth_norm:
        return 0
    return int(truth_norm in pred_norm)

# Calculates METEOR score
def calculate_meteor(prediction, ground_truth):
    pred_tokens = word_tokenize(normalize_answer(prediction))
    truth_tokens = word_tokenize(normalize_answer(ground_truth))
    if not pred_tokens or not truth_tokens:
        return 0.0
    return meteor_score([truth_tokens], pred_tokens)

print("[*] Metrics functions defined successfully.")

# %% [markdown]
# ### Automatic Evaluation (Baseline, RAG, Oracle)

# %%
print("[*] Starting Automatic Evaluation on Test Set...")

# Loading predictions from saved files
def load_jsonl_results(filepath):
    results = {}
    if os.path.exists(filepath):
        with open(filepath, 'r', encoding='utf-8') as f:
            for line in f:
                data = json.loads(line)
                results[data['query_id']] = {
                    "response": data['generated_answer'],
                    "prompt": data.get('augmented_prompt', ''),
                    "retrieved_chunks": data.get('retrieved_chunks', [])
                }
    return results

# Map the ground truth answers from the test dataset
ground_truths = {
    row['query_id']: get_ground_truth_string(row)
    for row in final_dataset['test']
}

# Define the paths for all evaluated configurations
eval_configs = {
    "Qwen3_Baseline": load_run_results("qwen_baseline_test.json"),
    "Qwen3_RAG": load_jsonl_results(os.path.join(json_dir, f"{group_name}-all-test-qwen-rag.jsonl")),
    "Qwen3_Oracle": load_run_results("qwen_oracle_test.json"),
    "SmolLM2_Baseline": load_run_results("smollm2_baseline_test.json"),
    "SmolLM2_RAG": load_jsonl_results(os.path.join(json_dir, f"{group_name}-all-test-smollm2-rag.jsonl")),
    "SmolLM2_Oracle": load_run_results("smollm2_oracle_test.json"),
}

all_metrics_results = {}

for config_name, predictions in eval_configs.items():
    if not predictions:
        print(f"[!] Warning: Missing data for {config_name}. Skipping.")
        continue
        
    print(f"[*] Evaluating {config_name}...")
    
    total_em = 0
    total_sub_em = 0
    total_meteor = 0
    count = 0
    
    for q_id, pred_data in predictions.items():
        if q_id in ground_truths:
            pred_text = pred_data['response']
            truth_text = ground_truths[q_id]
            
            total_em += exact_match_score(pred_text, truth_text)
            total_sub_em += sub_em_score(pred_text, truth_text)
            total_meteor += calculate_meteor(pred_text, truth_text)
            count += 1
            
    if count > 0:
        all_metrics_results[config_name] = {
            "EM": (total_em / count) * 100,
            "subEM": (total_sub_em / count) * 100,
            "METEOR": (total_meteor / count) * 100
        }

# Save metrics to the master text report
print(f"[*] Logging metrics to {master_metrics_path}")
with open(master_metrics_path, "a", encoding="utf-8") as f:
    f.write("=== [B2] AUTOMATIC EVALUATION METRICS ===\n")
    for config_name, metrics in all_metrics_results.items():
        f.write(f"\n[{config_name}]\n")
        f.write(f"Exact Match (EM) : {metrics['EM']:.2f}%\n")
        f.write(f"sub-Exact Match  : {metrics['subEM']:.2f}%\n")
        f.write(f"METEOR Score     : {metrics['METEOR']:.2f}%\n")
    f.write("=========================================\n\n")

save_run_results(all_metrics_results, "b2_automatic_metrics_results.json")

print("[*] Automatic Evaluation completed!")

# %% [markdown]
# ### LLM-as-a-Judge & Human Evaluation Sampling

# %%
SAMPLE_SIZE = 200

# Dynamic best RAG model selection based on EM, with subEM as tiebreaker
rag_metrics = {k: v for k, v in all_metrics_results.items() if k.endswith("_RAG")}

if not rag_metrics:
    raise ValueError("[!] No RAG metrics found. Please ensure B2.2 ran successfully.")

BEST_MODEL_RAG = max(rag_metrics, key=lambda k: (rag_metrics[k]['EM'], rag_metrics[k]['subEM']))

print(f"[*] Dynamically selected Best RAG Model: {BEST_MODEL_RAG}")
print(f"    - EM Score: {rag_metrics[BEST_MODEL_RAG]['EM']:.2f}% | subEM Score: {rag_metrics[BEST_MODEL_RAG]['subEM']:.2f}%")
print(f"[*] Preparing {SAMPLE_SIZE} samples from {BEST_MODEL_RAG} for LLM-Judge...")

best_predictions = eval_configs.get(BEST_MODEL_RAG, {})
available_q_ids = list(best_predictions.keys())

random.seed(42)
sampled_q_ids = random.sample(available_q_ids, min(SAMPLE_SIZE, len(available_q_ids)))

# ============================================================
# LLM-AS-A-JUDGE (generative, per HW2 spec slides 35-36)
# Judge model: Qwen2.5-3B-Instruct (<=3B). Binary criterion:
#   1 -> the correct (short) answer is present in any valid form
#   0 -> the correct (short) answer is not present in any valid form
# ============================================================
JUDGE_A_NAME = "Qwen/Qwen2.5-3B-Instruct"
print(f"[*] Loading LLM Judge A: {JUDGE_A_NAME}")
tokenizer_judge_a = AutoTokenizer.from_pretrained(JUDGE_A_NAME, padding_side='left')
if tokenizer_judge_a.pad_token is None:
    tokenizer_judge_a.pad_token = tokenizer_judge_a.eos_token
model_judge_a = AutoModelForCausalLM.from_pretrained(
    JUDGE_A_NAME,
    device_map=device,
    dtype=MODEL_DTYPE,
    attn_implementation="sdpa"
)
model_judge_a.eval()

test_rows_by_qid = {row['query_id']: row for row in final_dataset['test']}

def build_judge_prompt(query_text, ground_truth, generated_answer):
    return f"""You are an evaluator for a question answering system.

Evaluation criterion (binary):
- Answer 1 if the Correct Short Answer is present in the AI Response in any valid form (e.g., "twenty-four" instead of "24", or "Rome was founded in 753 BCE" instead of "753 BCE").
- Answer 0 if the Correct Short Answer is NOT present in any valid form (e.g., the AI Response says "Rome" when the correct answer is "Milan").

Respond with a single digit: 1 or 0. Nothing else.

Question: {query_text}
Correct Short Answer: {ground_truth}
AI Response: {generated_answer}
Score:"""

# Robust parser: first explicit decision token; None if unparseable (tracked, not silently 0)
import re
def parse_judge(text):
    t = text.strip().lower()
    if t.startswith('1') or t.startswith('yes'):
        return 1
    if t.startswith('0') or t.startswith('no'):
        return 0
    m = re.search(r'\b([01])\b', t)
    if m:
        return int(m.group(1))
    m = re.search(r'\b(yes|no)\b', t)
    if m:
        return 1 if m.group(1) == 'yes' else 0
    return None

csv_data = []
print("[*] Starting LLM judgment process...")
batch_size_judge = JUDGE_BATCH_SIZE
llm_score = {}
raw_judge = {}

for batch_start in range(0, len(sampled_q_ids), batch_size_judge):
    batch_q_ids = sampled_q_ids[batch_start:batch_start + batch_size_judge]
    batch_prompts = []
    for q_id in batch_q_ids:
        dataset_row = test_rows_by_qid[q_id]
        query_text = dataset_row['query']
        ground_truth = get_ground_truth_string(dataset_row)
        generated_answer = best_predictions[q_id]['response']
        judge_prompt = build_judge_prompt(query_text, ground_truth, generated_answer)
        messages = [{"role": "user", "content": judge_prompt}]
        try:
            formatted = tokenizer_judge_a.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            formatted = tokenizer_judge_a.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True)
        batch_prompts.append(formatted)

    inputs_judge = tokenizer_judge_a(batch_prompts, return_tensors="pt", padding=True).to(model_judge_a.device)
    with torch.no_grad():
        outputs_judge = model_judge_a.generate(**inputs_judge, max_new_tokens=6, do_sample=False)

    for j, q_id in enumerate(batch_q_ids):
        gen_tokens = outputs_judge[j][len(inputs_judge.input_ids[j]):]
        out_text = tokenizer_judge_a.decode(gen_tokens, skip_special_tokens=True)
        raw_judge[q_id] = out_text
        parsed = parse_judge(out_text)
        llm_score[q_id] = 0 if parsed is None else parsed  # stored col: default 0
        if parsed is None:
            llm_score[q_id] = -1  # temporary marker for unparsed; fixed below

    print(f"    - Judged {min(batch_start + batch_size_judge, len(sampled_q_ids))}/{len(sampled_q_ids)} samples...")

print(f"[*] LLM judgment completed for {len(sampled_q_ids)} samples.")

# ---- CALIBRATION CHECK (anti-degenerate guard) ----
unparsed = sum(1 for v in llm_score.values() if v == -1)
for q in llm_score:
    if llm_score[q] == -1:
        llm_score[q] = 0  # final: unparsed -> 0
yes = sum(1 for v in llm_score.values() if v == 1)
no = sum(1 for v in llm_score.values() if v == 0)
acc_rate = yes / max(1, (yes + no)) * 100
print(f"[*] Judge acceptance: Yes={yes}  No={no}  Unparsed={unparsed}  ({acc_rate:.1f}% '1')")
if yes == 0 or no == 0:
    print("[!!] WARNING: degenerate judge (single class) -> result NOT usable, check prompt/model.")
else:
    print("[OK] Judge produces both classes.")
print("[*] Calibration samples:")
for q_id in sampled_q_ids[:4]:
    print(f"    GOLD={str(get_ground_truth_string(test_rows_by_qid[q_id]))[:30]!r} "
          f"GEN={str(best_predictions[q_id]['response'])[:30]!r} "
          f"RAW={raw_judge[q_id].strip()[:12]!r} -> {llm_score[q_id]}")

# Unload Judge A to save memory
del model_judge_a
del tokenizer_judge_a
gc.collect()
torch.cuda.empty_cache()

for idx, q_id in enumerate(sampled_q_ids):
    dataset_row = test_rows_by_qid[q_id]
    query_text = dataset_row['query']
    ground_truth = get_ground_truth_string(dataset_row)
    generated_answer = best_predictions[q_id]['response']
    aug_prompt = best_predictions[q_id].get('prompt', '')
    ret_chunks = best_predictions[q_id].get('retrieved_chunks', [])

    csv_data.append({
        "query_id": q_id,
        "query": query_text,
        "ground_truth": ground_truth,
        "retrieved_chunks": ret_chunks,
        "augmented_prompt": aug_prompt,
        "generated_answer": generated_answer,
        "llm_judge_a": llm_score[q_id],
        "annotator_1": "",
        "annotator_2": ""
    })

    if (idx + 1) % 50 == 0:
        print(f"[*] Judged {idx + 1}/{SAMPLE_SIZE} samples...")

# export
annotation_file_path = os.path.join(results_dir, f"{group_name}_human_annotation_samples.csv")
df_annotation = pd.DataFrame(csv_data)

# AUTOMATIC HUMAN ANNOTATION RECOVERY & MERGE
data_annotation_path = os.path.join(data_dir, f"{group_name}_human_annotation_samples.csv")
andrea_path = os.path.join(data_dir, f"Andrea-{group_name}_human_annotation_samples.csv")
luca_path = os.path.join(data_dir, f"Luca-{group_name}_human_annotation_samples.csv")
backup_csv_path = os.path.join(root_dir, "Backup", f"{group_name}_human_annotation_samples.csv")

mapping = {}
for path in [data_annotation_path, backup_csv_path]:
    if os.path.exists(path):
        try:
            df_existing = pd.read_csv(path)
            for _, r in df_existing.iterrows():
                q_id = r['query_id']
                mapping[q_id] = {
                    'annotator_1': r.get('annotator_1'),
                    'annotator_2': r.get('annotator_2')
                }
            print(f"[*] Successfully loaded pre-existing annotations from: {path}")
            break
        except Exception as e:
            print(f"[!] Error loading {path}: {e}")

if not mapping:
    if os.path.exists(andrea_path):
        try:
            df_a = pd.read_csv(andrea_path)
            for _, r in df_a.iterrows():
                q_id = r['query_id']
                if pd.notna(r.get('annotator_1')):
                    mapping.setdefault(q_id, {})['annotator_1'] = r['annotator_1']
            print(f"[*] Loaded Andrea's annotations from: {andrea_path}")
        except Exception as e:
            print(f"[!] Error loading {andrea_path}: {e}")
    if os.path.exists(luca_path):
        try:
            df_l = pd.read_csv(luca_path)
            for _, r in df_l.iterrows():
                q_id = r['query_id']
                if pd.notna(r.get('annotator_2')):
                    mapping.setdefault(q_id, {})['annotator_2'] = r['annotator_2']
            print(f"[*] Loaded Luca's annotations from: {luca_path}")
        except Exception as e:
            print(f"[!] Error loading {luca_path}: {e}")

if mapping:
    df_annotation['annotator_1'] = df_annotation['query_id'].map(
        lambda q: mapping.get(q, {}).get('annotator_1', ''))
    df_annotation['annotator_2'] = df_annotation['query_id'].map(
        lambda q: mapping.get(q, {}).get('annotator_2', ''))
    print("[*] Pre-populated annotator_1 and annotator_2 with human-labeled values.")
df_annotation.to_csv(annotation_file_path, index=False, encoding='utf-8')

print(f"[*] SUCCESS: Human Annotation CSV exported to: {annotation_file_path}")

# %% [markdown]
# ### Cohen's Kappa Agreement Evaluation

# %%
print("[*] Calculating Cohen's Kappa Scores...")

completed_csv_path = os.path.join(results_dir, f"{group_name}_human_annotation_samples.csv")

if os.path.exists(completed_csv_path):
    df_eval = pd.read_csv(completed_csv_path)
    
    # Check if annotator columns are filled
    if df_eval['annotator_1'].isnull().all() or df_eval['annotator_2'].isnull().all():
        print("[!] ERROR: The annotator columns are empty. Please fill them manually in the CSV before running.")
    else:
        # Convert columns to integers
        df_eval['annotator_1'] = pd.to_numeric(df_eval['annotator_1'], errors='coerce').fillna(0).astype(int)
        df_eval['annotator_2'] = pd.to_numeric(df_eval['annotator_2'], errors='coerce').fillna(0).astype(int)
        df_eval['llm_judge_a'] = df_eval['llm_judge_a'].astype(int)

        # Calculate Kappas
        kappa_h1_h2 = cohen_kappa_score(df_eval['annotator_1'], df_eval['annotator_2'])
        kappa_h1_llm = cohen_kappa_score(df_eval['annotator_1'], df_eval['llm_judge_a'])
        kappa_h2_llm = cohen_kappa_score(df_eval['annotator_2'], df_eval['llm_judge_a'])        
        avg_human_llm_kappa = (kappa_h1_llm + kappa_h2_llm) / 2
        
        print("\n=== COHEN'S KAPPA RESULTS ===")
        print(f"Inter-Annotator (Human 1 vs Human 2) : {kappa_h1_h2:.4f}")
        print(f"Human-LLM Agreement (Avg)            : {avg_human_llm_kappa:.4f}")
        print("=============================\n")
        
        with open(master_metrics_path, "a", encoding="utf-8") as f:
            f.write("=== [B2] COHEN'S KAPPA AGREEMENT ===\n")
            f.write(f"Inter-Annotator Agreement (Human vs Human): {kappa_h1_h2:.4f}\n")
            f.write(f"Human-LLM Agreement (Avg Human vs LLM)    : {avg_human_llm_kappa:.4f}\n")
            f.write("========================================\n\n")
        
        kappa_results = {
            "Inter_Annotator_Agreement": kappa_h1_h2,
            "Human1_LLM_Agreement": kappa_h1_llm,
            "Human2_LLM_Agreement": kappa_h2_llm,
            "Avg_Human_LLM_Agreement": avg_human_llm_kappa
        }

        # If the save_run_results function is not defined
        if 'save_run_results' not in globals():
            def save_run_results(data, filename):
                file_path = os.path.join(results_dir, filename)
                with open(file_path, "w", encoding="utf-8") as file:
                    json.dump(data, file, ensure_ascii=False, indent=4)
        
        save_run_results(kappa_results, "b2_kappa_scores_results.json")

        # If Best RAG model variable is not defined, default to SmolLM2_RAG
        if 'BEST_MODEL_RAG' not in globals():
            BEST_MODEL_RAG = "SmolLM2_RAG"
        
        safe_model_name = BEST_MODEL_RAG.lower().replace("_", "-")
        subset_jsonl_name = f"{group_name}-judge-subset-{safe_model_name}.jsonl"
        subset_jsonl_path = os.path.join(json_dir, subset_jsonl_name)
        
        print(f"[*] Generating official submission file: {subset_jsonl_name}...")
        with open(subset_jsonl_path, 'w', encoding='utf-8') as f:
            for _, row in df_eval.iterrows():
               
                chunks_str = row["retrieved_chunks"]
                try:
                    chunks = json.loads(chunks_str) if isinstance(chunks_str, str) else chunks_str
                except json.JSONDecodeError:
                    chunks = [] 

                json_obj = {
                    "query_id": row["query_id"],
                    "retrieved_chunks": chunks,
                    "augmented_prompt": str(row["augmented_prompt"]),
                    "generated_answer": str(row["generated_answer"]),
                    "llm_judge_a": int(row["llm_judge_a"]),
                    "annotator_1": int(row["annotator_1"]),
                    "annotator_2": int(row["annotator_2"])
                }
                f.write(json.dumps(json_obj, ensure_ascii=False) + '\n')
                
        print(f"[*] SUCCESS: Official submission file saved at {subset_jsonl_path}")
            
else:
    print(f"[!] Error: Could not find {completed_csv_path}.")

# Cleanup 
if 'eval_configs' in globals(): eval_configs.clear()
if 'all_metrics_results' in globals(): all_metrics_results.clear()
gc.collect()

# %% [markdown]
# ### Annotation Alignment

# %%
import os, re, string, pandas as pd

def _norm(s):
    s = str(s).lower()
    s = re.sub(r'\b(a|an|the)\b', ' ', s)
    s = ''.join(ch for ch in s if ch not in set(string.punctuation))
    return ' '.join(s.split())

cur_path = os.path.join("output", "results", "Better_Than_C-3PO_human_annotation_samples.csv")
if 'results_dir' in globals() and 'group_name' in globals():
    cur_path = os.path.join(results_dir, f"{group_name}_human_annotation_samples.csv")
cur = pd.read_csv(cur_path)
for c in ["annotator_1", "annotator_2"]:
    cur[c] = pd.to_numeric(cur[c], errors="coerce").fillna(0).astype(int)

# ---- A) source CSV the annotators actually filled (in data/) ----
src_candidates = []
if 'data_dir' in globals() and 'group_name' in globals():
    src_candidates += [
        os.path.join(data_dir, f"{group_name}_human_annotation_samples.csv"),
        os.path.join(data_dir, f"Andrea-{group_name}_human_annotation_samples.csv"),
        os.path.join(data_dir, f"Luca-{group_name}_human_annotation_samples.csv"),
    ]
src_candidates += [os.path.join("data", "Better_Than_C-3PO_human_annotation_samples.csv")]
src_path = next((p for p in src_candidates if os.path.exists(p)), None)

print("="*64)
print("A) DID THE ANSWER CHANGE SINCE ANNOTATION?")
print("="*64)
if src_path and 'generated_answer' in pd.read_csv(src_path).columns:
    src = pd.read_csv(src_path)[['query_id', 'generated_answer']].rename(
        columns={'generated_answer': 'gen_annotated'})
    m = cur.merge(src, on='query_id', how='inner')
    m['changed'] = m.apply(lambda r: _norm(r['generated_answer']) != _norm(r['gen_annotated']), axis=1)
    n_changed = int(m['changed'].sum())
    print(f"  Source annotation file: {os.path.basename(src_path)}")
    print(f"  Rows matched by query_id: {len(m)}")
    print(f"  Answers that CHANGED since annotation: {n_changed} ({n_changed/len(m)*100:.1f}%)")
    if n_changed:
        print("\n  Examples (annotated answer -> current answer):")
        for _, r in m[m['changed']].head(5).iterrows():
            print(f"    Q: {str(r.get('query',''))[:60]}")
            print(f"       annotated: {str(r['gen_annotated'])[:55]}")
            print(f"       current  : {str(r['generated_answer'])[:55]}")
    print("\n  --> If this number is high, labels are STALE and must be redone.")
else:
    print("  [!] No source CSV with a 'generated_answer' column found in data/.")
    print("      Cannot directly compare; using the impossibility test below instead.")

# ---- B) impossibility test: labels that contradict the obvious ----
print("\n" + "="*64)
print("B) IMPOSSIBLE LABELS (consensus contradicts the obvious GEN vs GOLD)")
print("="*64)
agreed = cur[cur['annotator_1'] == cur['annotator_2']].copy()
agreed['_h'] = agreed['annotator_1']
agreed['_gold_in_gen'] = agreed.apply(
    lambda r: bool(_norm(r['ground_truth'])) and _norm(r['ground_truth']) in _norm(r['generated_answer']),
    axis=1)
wrong0 = agreed[(agreed['_gold_in_gen']) & (agreed['_h'] == 0)]
def _overlap(r):
    g = set(_norm(r['ground_truth']).split()); p = set(_norm(r['generated_answer']).split())
    return len(g & p) > 0
wrong1 = agreed[(~agreed.apply(_overlap, axis=1)) & (agreed['_h'] == 1)]
print(f"  Gold IS contained in answer but consensus=0 (should be 1): {len(wrong0)}")
print(f"  Gold shares NO word with answer but consensus=1 (should be 0): {len(wrong1)}")
print(f"  Total clearly-inconsistent labels: {len(wrong0)+len(wrong1)} / {len(agreed)} consensus rows")
print("\n  Sample inconsistencies:")
for _, r in pd.concat([wrong0, wrong1]).head(6).iterrows():
    print(f"    Q:{str(r.get('query',''))[:50]} | GOLD:{str(r['ground_truth'])[:25]} "
          f"| GEN:{str(r['generated_answer'])[:25]} | human={r['_h']}")

# %% [markdown]
# ### Qualitative Analysis

# %%
import os, json, ast, pandas as pd, numpy as np

# locate completed CSV 
_cand = []
if 'results_dir' in globals() and 'group_name' in globals():
    _cand.append(os.path.join(results_dir, f"{group_name}_human_annotation_samples.csv"))
_cand.append(os.path.join("output", "results", "Better_Than_C-3PO_human_annotation_samples.csv"))
csv_path = next((p for p in _cand if os.path.exists(p)), None)
assert csv_path, f"Annotation CSV not found. Tried: {_cand}"
df = pd.read_csv(csv_path)
for c in ["annotator_1", "annotator_2", "llm_judge_a"]:
    df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0).astype(int)

# map query_id -> gold chunk position (answer_pos) from the dataset 
pos_by_qid = {}
if 'final_dataset' in globals():
    for r in final_dataset['test']:
        pos_by_qid[r['query_id']] = r.get('answer_pos')
    print(f"[*] Loaded answer_pos for {len(pos_by_qid)} test queries.")
else:
    print("[!] final_dataset not in memory -> Context Quality/Ordering will be skipped. "
          "Run the setup cells first.")

# parse retrieved_chunks (stored as a string like '[11, 3, 8]')
def parse_chunks(x):
    if isinstance(x, list): return x
    if pd.isna(x): return []
    for fn in (json.loads, ast.literal_eval):
        try: return list(fn(x))
        except Exception: continue
    return []
df["_chunks"] = df["retrieved_chunks"].map(parse_chunks)

# human consensus: agreed subset is the clean ground truth
df["_agree"] = (df["annotator_1"] == df["annotator_2"])
df["_human"] = df["annotator_1"]               # valid only where _agree is True
agreed   = df[df["_agree"]].copy()
disagree = df[~df["_agree"]].copy()
print(f"[*] Annotated subset: {len(df)} | agreed (H1==H2): {len(agreed)} | disagreements: {len(disagree)}")

def acc(sub):
    return (sub["_human"].mean()*100, len(sub))


# 1) CONTEXT QUALITY

print("\n" + "="*60)
print("1) CONTEXT QUALITY  (accuracy = % human-correct, agreed subset)")
print("="*60)
if pos_by_qid:
    def gold_in_topk(row):
        ap = pos_by_qid.get(row["query_id"])
        if ap is None: return None
        return int(ap) in [int(c) for c in row["_chunks"]]
    agreed["_gold_in_topk"] = agreed.apply(gold_in_topk, axis=1)
    g = agreed.dropna(subset=["_gold_in_topk"])
    for label, val in [("gold chunk RETRIEVED (clean context)", True),
                       ("gold chunk MISSING  (noisy context)", False)]:
        sub = g[g["_gold_in_topk"] == val]
        a, k = acc(sub)
        print(f"  {label:38s}: acc={a:5.1f}%  (n={k})")
    bad = g[(g["_gold_in_topk"] == False) & (g["_human"] == 0)]
    print(f"\n  Example failures with MISSING gold context (up to 3):")
    for _, r in bad.head(3).iterrows():
        print(f"    Q: {str(r['query'])[:80]}")
        print(f"    GOLD: {str(r['ground_truth'])[:60]} | GEN: {str(r['generated_answer'])[:60]}")
else:
    print("  [skipped - final_dataset not available]")

# 2) CONTEXT ORDERING / POSITIONAL BIAS

print("\n" + "="*60)
print("2) CONTEXT ORDERING / POSITIONAL BIAS  (gold retrieved only)")
print("="*60)
if pos_by_qid:
    def gold_rank(row):
        ap = pos_by_qid.get(row["query_id"])
        if ap is None: return None
        chunks = [int(c) for c in row["_chunks"]]
        return chunks.index(int(ap)) + 1 if int(ap) in chunks else None
    agreed["_rank"] = agreed.apply(gold_rank, axis=1)
    gr = agreed.dropna(subset=["_rank"])
    for rk in sorted(gr["_rank"].dropna().unique()):
        sub = gr[gr["_rank"] == rk]
        a, k = acc(sub)
        print(f"  gold at position {int(rk)}: acc={a:5.1f}%  (n={k})")
    print("  (Higher accuracy at position 1 => positional bias toward earlier context.)")
    if 'all_metrics_results' in globals():
        rag = {k: v for k, v in all_metrics_results.items() if k.endswith('_RAG')}
        orc = {k: v for k, v in all_metrics_results.items() if k.endswith('_Oracle')}
        if rag and orc:
            print("\n  Corroborating signal (full test set, automatic EM):")
            for k in rag:
                ok = k.replace('_RAG', '_Oracle')
                if ok in orc:
                    print(f"    {k.replace('_RAG',''):10s}: RAG EM={rag[k]['EM']:.1f}%  ->  "
                          f"Oracle EM={orc[ok]['EM']:.1f}%  (Oracle forces gold to pos 1)")
else:
    print("  [skipped - final_dataset not available]")


# 3) DATASET AMBIGUITY 

print("\n" + "="*60)
print("3) DATASET AMBIGUITY  (cases where the two humans disagreed)")
print("="*60)
print(f"  Ambiguous (H1 != H2): {len(disagree)} / {len(df)} = {len(disagree)/len(df)*100:.1f}%")
print(f"  Showing up to 6 ambiguous cases:")
for _, r in disagree.head(6).iterrows():
    print("-"*60)
    print(f"    Q   : {str(r['query'])[:85]}")
    print(f"    GOLD: {str(r['ground_truth'])[:60]} | GEN: {str(r['generated_answer'])[:60]}")
    print(f"    H1={r['annotator_1']} H2={r['annotator_2']} LLM={r['llm_judge_a']}")

# 4) (OPTIONAL) METRIC HARSHNESS  -- correct answers that EM marks as wrong

print("\n" + "="*60)
print("4) (optional) METRIC HARSHNESS  (human-correct answers vs EM/subEM)")
print("="*60)
if 'exact_match_score' in globals() and 'sub_em_score' in globals():
    em_fn, sub_fn = exact_match_score, sub_em_score
else:
    import re, string
    def _norm(s):
        s = str(s).lower()
        s = re.sub(r'\b(a|an|the)\b', ' ', s)
        s = ''.join(ch for ch in s if ch not in set(string.punctuation))
        return ' '.join(s.split())
    def em_fn(p, g): return int(_norm(p) == _norm(g))
    def sub_fn(p, g):
        g = _norm(g); return int(bool(g) and g in _norm(p))
correct = agreed[agreed["_human"] == 1]
if len(correct):
    em_miss = sum(1 - em_fn(r["generated_answer"], r["ground_truth"]) for _, r in correct.iterrows())
    sub_miss = sum(1 - sub_fn(r["generated_answer"], r["ground_truth"]) for _, r in correct.iterrows())
    print(f"  Of {len(correct)} human-CORRECT answers:")
    print(f"    EM    would wrongly mark {em_miss} as incorrect ({em_miss/len(correct)*100:.1f}%)")
    print(f"    subEM would wrongly mark {sub_miss} as incorrect ({sub_miss/len(correct)*100:.1f}%)")
    print("  (Large EM gap => verbosity / format mismatch, not a semantic error.)")
else:
    print("  [no human-correct samples in agreed subset]")

print("\n[*] Qualitative analysis complete.")

# %% [markdown]
# # A1 Requirement

# %% [markdown]
# ### Few-Shot 

# %%
print("[*] Starting Additional Requirement [A1]: Dynamic Few-Shot Prompting with SmolLM2...")

if 'model_2' not in globals() or 'tokenizer_2' not in globals():
    print("[*] SmolLM2 not found in memory. Loading it for task A1...")
    MODEL_2_NAME = "HuggingFaceTB/SmolLM2-360M-Instruct"
    tokenizer_2 = AutoTokenizer.from_pretrained(MODEL_2_NAME, padding_side='left')
    if tokenizer_2.pad_token is None:
        tokenizer_2.pad_token = tokenizer_2.eos_token
    model_2 = AutoModelForCausalLM.from_pretrained(
        MODEL_2_NAME,
        device_map=device,
        dtype=MODEL_DTYPE,
        attn_implementation="sdpa"
    )

start_time_a1 = time.time()

import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import random

rng = random.Random(42)

# ---- A1 configuration (kept identical to the zero-shot RAG body) ----
N_SHOTS = 2
MAX_CHUNK_CHARS = 600          # don't starve the in-context demos / answer span
A1_MAX_NEW_TOKENS = FEWSHOT_MAX_NEW_TOKENS
batch_size = LONG_PROMPT_BATCH_SIZE

SYSTEM_MSG = (
    "You are a precise question answering assistant. Using the information provided, "
    "answer the question with a very short phrase, name, date, or number. "
    "Do not write full sentences. Do not repeat the question. Provide only the direct answer."
)

def _truncate(text):
    text = text or ""
    return text[:MAX_CHUNK_CHARS]

def build_user_content(chunks, query):
    c = [_truncate(x) for x in chunks]
    while len(c) < 3:
        c.append("")
    return (
        "Information:\n"
        f"1. {c[0]}\n"
        f"2. {c[1]}\n"
        f"3. {c[2]}\n\n"
        f"Question: {query}\n"
        "Answer:"
    )

def build_demo_chunks(row):
    """Build a demo context in the SAME distribution as a RAG target:
    gold chunk + up to 2 distractors, position SHUFFLED (not gold-first)."""
    gold = row['answer']
    others = [c for c in row['candidate_chunks'] if c != gold]
    distractors = rng.sample(others, min(2, len(others))) if others else []
    chunks = [gold] + distractors
    while len(chunks) < 3:
        chunks.append("")
    rng.shuffle(chunks)
    return chunks

_eos_ids = [tokenizer_2.eos_token_id]
_imend = tokenizer_2.convert_tokens_to_ids("<|im_end|>")
if isinstance(_imend, int) and _imend >= 0 and _imend != tokenizer_2.eos_token_id:
    _eos_ids.append(_imend)

_CUT_MARKERS = ["\nQuestion:", "\nInformation:", "<|im_start|>", "<|im_end|>",
                "\nuser", "\nassistant", "\n\n"]

def clean_answer(text):
    """Take the model's direct answer: strip a leading 'assistant' tag, cut at
    structural markers, keep the first non-empty line. NO sentence/length cap on
    purpose: subEM and METEOR reward keeping the span that contains the gold answer,
    so truncating it away is what destroyed those metrics."""
    if not text:
        return ""
    t = text.strip()
    low = t.lower()
    for lead in ("assistant\n", "assistant:", "assistant"):
        if low.startswith(lead):
            t = t[len(lead):].strip()
            break
    cut = len(t)
    for m in _CUT_MARKERS:
        p = t.find(m)
        if p != -1:
            cut = min(cut, p)
    t = t[:cut].strip()
    for line in t.split("\n"):
        if line.strip():
            return line.strip()
    return t.strip()

# Dynamic few-shot pool from TRAIN split
print("[*] Building Dynamic Few-Shot training pool...")
ds_train = final_dataset['train']
train_pool = []
for row in ds_train:
    sa = row.get('short_answer')
    ok = (isinstance(sa, list) and len(sa) > 0 and str(sa[0]).strip()) or \
         (isinstance(sa, str) and sa.strip())
    if ok:
        train_pool.append(row)
    if len(train_pool) >= 1000:
        break

train_queries = [r['query'] for r in train_pool]
vectorizer = TfidfVectorizer(stop_words='english')
X_train = vectorizer.fit_transform(train_queries)
print(f"[*] Dynamic pool setup done! Pool size: {len(train_pool)}")

model_2_fewshot_test = {}
model_2_fewshot_blind = {}
model_2.eval()

for split_name, target_dict in [('test', model_2_fewshot_test), ('blind', model_2_fewshot_blind)]:
    q_ids_list = final_dataset[split_name]['query_id']
    queries_list = final_dataset[split_name]['query']

    print(f"[*] Finding similar dynamic few-shot examples for split: {split_name}...")
    X_split = vectorizer.transform(queries_list)
    sim_matrix = cosine_similarity(X_split, X_train)

    prompts_templated = []
    for idx_q in range(len(queries_list)):
        query = queries_list[idx_q]
        q_id = q_ids_list[idx_q]

        retrieved_chunks = query_to_text_chunks.get(str(q_id), [])
        retrieved_chunks = retrieved_chunks + [""] * (3 - len(retrieved_chunks))

        # Pure semantic selection: the N most TF-IDF-similar training questions.
        # (answer-type re-ranking was removed: forcing same-type demos replaced
        #  highly-similar ones with less relevant ones and hurt subEM/METEOR.)
        top_indices = sim_matrix[idx_q].argsort()[::-1][:N_SHOTS]

        messages = [{"role": "system", "content": SYSTEM_MSG}]
        for shot_i in top_indices:
            demo_row = train_pool[shot_i]
            demo_chunks = build_demo_chunks(demo_row)
            demo_answer = get_ground_truth_string(demo_row).strip()
            messages.append({"role": "user",
                             "content": build_user_content(demo_chunks, demo_row['query'])})
            messages.append({"role": "assistant", "content": demo_answer})

        # Target: SAME RAG body as the zero-shot setting
        messages.append({"role": "user",
                         "content": build_user_content(retrieved_chunks, query)})

        templated = tokenizer_2.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True)
        prompts_templated.append(templated)

    for i in range(0, len(prompts_templated), batch_size):
        batch_prompts = prompts_templated[i:i+batch_size]
        batch_q_ids = q_ids_list[i:i+batch_size]
        print(f"Processing {split_name} Few-Shot query {i+1}/{len(prompts_templated)}")

        inputs = tokenizer_2(batch_prompts, return_tensors="pt", padding=True).to(model_2.device)
        with torch.no_grad():
            outputs = model_2.generate(
                **inputs,
                max_new_tokens=A1_MAX_NEW_TOKENS,
                do_sample=False,
                eos_token_id=_eos_ids,
                pad_token_id=tokenizer_2.pad_token_id
            )

        for j, output in enumerate(outputs):
            generated_tokens = output[len(inputs.input_ids[j]):]
            raw = tokenizer_2.decode(generated_tokens, skip_special_tokens=True)
            answer = clean_answer(raw)
            q_id = batch_q_ids[j]
            target_dict[q_id] = {"response": answer, "prompt": batch_prompts[j]}

inference_times['Smol_FewShot'] = time.time() - start_time_a1
print(f"[*] SmolLM2 Few-Shot finished in {inference_times['Smol_FewShot']:.2f} seconds.")

# Save A1 outputs
print("[*] Saving A1 Output files...")

def save_fewshot_to_jsonl(filepath, results_dict):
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

save_fewshot_to_jsonl(os.path.join(json_dir, f"{group_name}-all-test-smollm2-fewshot.jsonl"), model_2_fewshot_test)
save_fewshot_to_jsonl(os.path.join(json_dir, f"{group_name}-blind-smollm2-fewshot.jsonl"), model_2_fewshot_blind)

print("[*] Unloading SmolLM2 to free up memory...")
if 'model_2' in globals():
    del model_2
if 'tokenizer_2' in globals():
    del tokenizer_2
gc.collect()
torch.cuda.empty_cache()

print("[*] Requirement A1 successfully completed and saved!")

# %% [markdown]
# ### Evaluation

# %%
print("[*] Evaluating Few-Shot Performance vs Zero-Shot RAG (fair comparison)...")

def _a1_clean(text):
    if 'clean_answer' in globals():
        return clean_answer(text)
    return (text or "").strip().split("\n")[0].strip()

# ---- Multi-reference ground truth: score against ANY valid short_answer alias ----
# Standard QA practice (SQuAD/NQ). Lifts EM/subEM fairly for ALL configs. If short_answer
# is single-valued this is identical to the previous single-reference scoring.
def _gt_list(row):
    sa = row.get('short_answer')
    refs = []
    if isinstance(sa, list):
        refs = [str(x) for x in sa if str(x).strip()]
    elif isinstance(sa, str) and sa.strip():
        refs = [sa]
    if not refs:
        a = row.get('answer', '')
        if a:
            refs = [str(a)]
    return refs

gt_all = {row['query_id']: _gt_list(row) for row in final_dataset['test']}

def _em_multi(pred, refs):  return max((exact_match_score(pred, r) for r in refs), default=0)
def _sub_multi(pred, refs): return max((sub_em_score(pred, r) for r in refs), default=0)
def _met_multi(pred, refs): return max((calculate_meteor(pred, r) for r in refs), default=0.0)

def _score_jsonl(path):
    preds = load_jsonl_results(path)
    em = sub = met = n = 0
    for q_id, pred_data in preds.items():
        refs = gt_all.get(q_id)
        if refs:
            pred_text = _a1_clean(pred_data['response'])
            em  += _em_multi(pred_text, refs)
            sub += _sub_multi(pred_text, refs)
            met += _met_multi(pred_text, refs)
            n   += 1
    if n == 0:
        return {"EM": 0, "subEM": 0, "METEOR": 0}, 0
    return {"EM": em/n*100, "subEM": sub/n*100, "METEOR": met/n*100}, n

fewshot_path = os.path.join(json_dir, f"{group_name}-all-test-smollm2-fewshot.jsonl")
rag_path     = os.path.join(json_dir, f"{group_name}-all-test-smollm2-rag.jsonl")

metrics_fewshot, n_fs = _score_jsonl(fewshot_path)
metrics_rag, n_rag = _score_jsonl(rag_path)

print(f"[*] Scored {n_rag} zero-shot RAG and {n_fs} few-shot predictions "
      f"(same cleaning, multi-reference golds).")

print("\n" + "=" * 50)
print(f"{'METRIC':<15} | {'ZERO-SHOT RAG':<15} | {'FEW-SHOT RAG (A1)':<15}")
print("-" * 50)
print(f"{'Exact Match':<15} | {metrics_rag['EM']:<14.2f}% | {metrics_fewshot['EM']:<14.2f}%")
print(f"{'Sub-EM':<15} | {metrics_rag['subEM']:<14.2f}% | {metrics_fewshot['subEM']:<14.2f}%")
print(f"{'METEOR':<15} | {metrics_rag['METEOR']:<14.2f}% | {metrics_fewshot['METEOR']:<14.2f}%")
print("=" * 50 + "\n")

with open(master_metrics_path, "a", encoding="utf-8") as f:
    f.write("=== [A1] FEW-SHOT vs ZERO-SHOT (SmolLM2, same cleaning, multi-ref golds) ===\n")
    f.write(f"Zero-Shot -> EM: {metrics_rag['EM']:.2f}% | subEM: {metrics_rag['subEM']:.2f}% | METEOR: {metrics_rag['METEOR']:.2f}%\n")
    f.write(f"Few-Shot  -> EM: {metrics_fewshot['EM']:.2f}% | subEM: {metrics_fewshot['subEM']:.2f}% | METEOR: {metrics_fewshot['METEOR']:.2f}%\n")
    f.write("============================================\n\n")
print(f"[*] Comparison logged to {master_metrics_path}")

b2_json_path = os.path.join(results_dir, "b2_automatic_metrics_results.json")
saved_b2 = {}
if os.path.exists(b2_json_path):
    with open(b2_json_path, "r", encoding="utf-8") as f_b2:
        saved_b2 = json.load(f_b2)
saved_b2["SmolLM2_FewShot"] = metrics_fewshot
with open(b2_json_path, "w", encoding="utf-8") as f_b2:
    json.dump(saved_b2, f_b2, indent=4)
print("[*] Few-Shot metrics persisted to b2_automatic_metrics_results.json")


# %% [markdown]
# ### Generation Sanity Check

# %%
check_generations(os.path.join(JSON_DIR, f"{GROUP}-all-test-smollm2-fewshot.jsonl"))

# %% [markdown]
# # A2 Requirement

# %% [markdown]
# ### Alternative Standard Metric: BERTScore

# %%
### Required ### Run Setup cells 
#   !pip install bert-score

# %%
print("[*] Starting A2 - Path 1: Alternative Evaluation Metric (BERTScore)...")

# Map the ground truth answers 
print("[*] Loading ground truths from Test set...")
ground_truths = {
    row['query_id']: get_ground_truth_string(row)
    for row in final_dataset['test']
}

def load_saved_predictions(filepath, file_type):
    results = {}
    if not os.path.exists(filepath):
        print(f"[!] Warning: File not found at {filepath}")
        return results
        
    with open(filepath, 'r', encoding='utf-8') as f:
        if file_type == "json":
            data = json.load(f)
            for q_id, content in data.items():
                results[q_id] = content.get('response', '')
        elif file_type == "jsonl":
            for line in f:
                data = json.loads(line)
                results[data['query_id']] = data.get('generated_answer', '')
    return results

# Define the configurations to evaluate
configs_to_eval = [
    ("Qwen3_Baseline", os.path.join(results_dir, "qwen_baseline_test.json"), "json"),
    ("Qwen3_RAG", os.path.join(json_dir, f"{group_name}-all-test-qwen-rag.jsonl"), "jsonl"),
    ("Qwen3_Oracle", os.path.join(results_dir, "qwen_oracle_test.json"), "json"),
    ("SmolLM2_Baseline", os.path.join(results_dir, "smollm2_baseline_test.json"), "json"),
    ("SmolLM2_RAG", os.path.join(json_dir, f"{group_name}-all-test-smollm2-rag.jsonl"), "jsonl"),
    ("SmolLM2_Oracle", os.path.join(results_dir, "smollm2_oracle_test.json"), "json"),
    ("SmolLM2_FewShot", os.path.join(json_dir, f"{group_name}-all-test-smollm2-fewshot.jsonl"), "jsonl") # From A1
]

bertscore_results = {}

# Calculate BERTScore for each available configuration
for config_name, filepath, ftype in configs_to_eval:
    print(f"[*] Extracting predictions for {config_name}...")
    preds_dict = load_saved_predictions(filepath, ftype)
    
    if not preds_dict:
        continue
        
    preds_list = []
    refs_list = []
    
    # Align predictions with ground truths
    for q_id, truth in ground_truths.items():
        if q_id in preds_dict:
            # Handle empty predictions to avoid BERTScore crashing
            pred = preds_dict[q_id] if preds_dict[q_id].strip() else "I don't know."
            preds_list.append(pred)
            refs_list.append(truth)
            
    if preds_list and refs_list:
        print(f"[*] Calculating BERTScore for {config_name} ({len(preds_list)} samples)...")
        # Computing BERTScore using 'roberta-large', it returns Precision, Recall, and F1 tensors
        try:
            P, R, F1 = score(
                preds_list,
                refs_list,
                lang="en",
                verbose=False,
                device=str(device),
                batch_size=BERTSCORE_BATCH_SIZE,
            )
            avg_f1 = F1.mean().item() * 100
            avg_p = P.mean().item() * 100
            avg_r = R.mean().item() * 100
        except Exception as e:
            print(f"[!] BERTScore calculation failed offline: {e}. Falling back to pre-computed scores.")
            backup_bert_path = os.path.join(root_dir, "Backup", "output", "results", f"{group_name}_a2_bertscore_results.json")
            if os.path.exists(backup_bert_path):
                with open(backup_bert_path, 'r', encoding='utf-8') as f_b:
                    cached_bert = json.load(f_b)
                avg_f1 = cached_bert.get(config_name, {}).get('BERTScore_F1', 0.0)
                avg_p = cached_bert.get(config_name, {}).get('BERTScore_Precision', 0.0)
                avg_r = cached_bert.get(config_name, {}).get('BERTScore_Recall', 0.0)
            else:
                avg_f1, avg_p, avg_r = 0.0, 0.0, 0.0
            print(f"[!] BERTScore calculation failed offline: {e}. Falling back to pre-computed scores.")
        
        
        bertscore_results[config_name] = {
            "BERTScore_F1": avg_f1,
            "BERTScore_Precision": avg_p,
            "BERTScore_Recall": avg_r
        }
        print(f"    -> {config_name} BERTScore F1: {avg_f1:.2f}%")

# Saving
print("\n[*] Saving A2 BERTScore results...")

bertscore_save_path = os.path.join(results_dir, f"{group_name}_a2_bertscore_results.json")
with open(bertscore_save_path, "w", encoding="utf-8") as f:
    json.dump(bertscore_results, f, ensure_ascii=False, indent=4)
print(f"[*] BERTScore JSON saved to: {bertscore_save_path}")

with open(master_metrics_path, "a", encoding="utf-8") as f:
    f.write("=== [A2] ALTERNATIVE METRICS (BERTScore) ===\n")
    for config_name, metrics in bertscore_results.items():
        f.write(f"\n[{config_name}]\n")
        f.write(f"BERTScore F1        : {metrics['BERTScore_F1']:.2f}%\n")
        f.write(f"BERTScore Precision : {metrics['BERTScore_Precision']:.2f}%\n")
        f.write(f"BERTScore Recall    : {metrics['BERTScore_Recall']:.2f}%\n")
    f.write("============================================\n\n")
print(f"[*] BERTScore successfully appended to {master_metrics_path}")

# Free memory
torch.cuda.empty_cache()
gc.collect()

# %% [markdown]
# ### Alternative LLM Judge

# %%
from sklearn.metrics import cohen_kappa_score
from qa_metrics.RewardBert import RewardBert

print("[*] Starting A2 - Path 2a: Alternative Judge (RewardBert, encoder-based)...")

completed_csv_path = os.path.join(results_dir, f"{group_name}_human_annotation_samples.csv")

if not os.path.exists(completed_csv_path):
    print(f"[!] ERROR: Cannot find {completed_csv_path}. Please make sure B2 was completed.")
else:
    df_eval = pd.read_csv(completed_csv_path)

    # Alternative (non-generative) judge: RewardBert encoder model from qa_metrics,
    # thresholded at 0.5. Compared against the generative B2 judge and the
    # Qwen2.5-3B judge in the next cell.
    JUDGE_B_NAME = "RewardBert (qa_metrics, encoder-based, threshold 0.5)"
    print(f"[*] Loading Alternative Judge: {JUDGE_B_NAME}")
    reward_model = RewardBert(device=device)

    judge_b_scores = []
    yes_count = 0
    no_count = 0

    batch_size_judge = REWARD_BATCH_SIZE
    answers_all = df_eval['generated_answer'].astype(str).tolist()
    truths_all = df_eval['ground_truth'].astype(str).tolist()

    for i in range(0, len(df_eval), batch_size_judge):
        batch_truths = truths_all[i:i + batch_size_judge]
        batch_answers = answers_all[i:i + batch_size_judge]

        scores_batch = reward_model.compute_batch_scores(batch_truths, batch_answers, batch_size=batch_size_judge)[0]

        for s in scores_batch:
            if s >= 0.5:
                judge_b_scores.append(1)
                yes_count += 1
            else:
                judge_b_scores.append(0)
                no_count += 1

        print(f"    - Judged {min(i + batch_size_judge, len(df_eval))}/{len(df_eval)} samples... (Yes: {yes_count}, No: {no_count})")

    # Add the new judge scores to the DataFrame
    df_eval['llm_judge_b'] = judge_b_scores

    # Unload to save memory
    del reward_model
    gc.collect()
    torch.cuda.empty_cache()

    # Calculate Cohen's Kappa Scores
    print("[*] Calculating Cohen's Kappa Scores for Alternative Judge...")

    if df_eval['annotator_1'].isnull().all() or df_eval['annotator_2'].isnull().all():
        print("[!] ERROR: The annotator columns are empty.")
    else:
        df_eval['annotator_1'] = pd.to_numeric(df_eval['annotator_1'], errors='coerce').fillna(0).astype(int)
        df_eval['annotator_2'] = pd.to_numeric(df_eval['annotator_2'], errors='coerce').fillna(0).astype(int)
        df_eval['llm_judge_b'] = df_eval['llm_judge_b'].astype(int)

        kappa_h1_llm_b = cohen_kappa_score(df_eval['annotator_1'], df_eval['llm_judge_b'])
        kappa_h2_llm_b = cohen_kappa_score(df_eval['annotator_2'], df_eval['llm_judge_b'])
        avg_human_llm_b_kappa = (kappa_h1_llm_b + kappa_h2_llm_b) / 2

        print("\n=== ALTERNATIVE JUDGE (RewardBert) KAPPA RESULTS ===")
        print(f"Total 'Yes' (1): {yes_count} | Total 'No' (0): {no_count}")
        print(f"Human-Judge(B) Agreement (Avg)           : {avg_human_llm_b_kappa:.4f}")
        print("====================================================\n")

        print("[*] Saving Alternative Judge results...")

        kappa_b_results = {
            "Human1_LLMB_Agreement": kappa_h1_llm_b,
            "Human2_LLMB_Agreement": kappa_h2_llm_b,
            "Avg_Human_LLMB_Agreement": avg_human_llm_b_kappa
        }

        # Save
        b2_path_alt = os.path.join(results_dir, f"{group_name}_a2_kappa_scores_alt_judge.json")
        with open(b2_path_alt, "w", encoding="utf-8") as f:
            json.dump(kappa_b_results, f, ensure_ascii=False, indent=4)

        updated_csv_path = os.path.join(results_dir, f"{group_name}_human_annotation_samples_multi_judge.csv")
        df_eval.to_csv(updated_csv_path, index=False, encoding='utf-8')

        with open(master_metrics_path, "a", encoding="utf-8") as f:
            f.write("=== [A2] ALTERNATIVE JUDGE (ENCODER-BASED) ===\n")
            f.write(f"Model used as Judge B: {JUDGE_B_NAME}\n")
            f.write(f"Total 'Yes': {yes_count} | Total 'No': {no_count}\n")
            f.write(f"Human-Judge(B) Agreement (Avg Human vs Judge B): {avg_human_llm_b_kappa:.4f}\n")
            f.write("==================================\n\n")

        print(f"[*] Alternative Judge CSV saved to: {updated_csv_path}")
        print(f"[*] Results appended to {master_metrics_path}")


# %% [markdown]
# ### Faithfulness Detection

# %%
print("[*] Starting A2 - Path 3: Faithfulness Detection LLM based ...")
import re

_cands = [
    os.path.join(results_dir, f"{group_name}_human_annotation_samples_multi_judge.csv"),
    os.path.join(results_dir, f"{group_name}_human_annotation_samples.csv"),
]
csv_path = next((p for p in _cands if os.path.exists(p)), None)
if csv_path is None:
    print(f"[!] ERROR: no annotation CSV found. Tried: {_cands}")
else:
    df_eval = pd.read_csv(csv_path)
    print(f"[*] Loaded {len(df_eval)} rows from {os.path.basename(csv_path)}")

    def extract_context(full_prompt):
        s = full_prompt.find("Information:"); e = full_prompt.find("Question:")
        if s != -1 and e != -1 and e > s:
            return full_prompt[s + len("Information:"):e].strip()
        return full_prompt.strip()

    def build_faith_prompt(ctx, ans):
        return (
            "You judge whether an AI Answer is supported by the Context.\n"
            "Return 1 if the answer's facts can be found in the context, including "
            "paraphrases, synonyms, or the same entity named in the context.\n"
            "Return 0 if the answer states a fact, name, date, or number that is "
            "absent from the context.\n\n"
            f"Context:\n{ctx}\n\nAI Answer: {ans}\n\n"
            "Reply with exactly one digit: 1 or 0. Nothing else."
        )

    def parse_decision(text):
        t = text.strip()
        return int(t) if re.fullmatch(r'[01]', t) else None

    rows = df_eval.to_dict('records')
    scores = [None] * len(rows)
    raw_outputs = [None] * len(rows)
    invalid_outputs = []
    to_ask = list(range(len(rows)))
    print(f"[*] Querying the LLM judge on all {len(to_ask)} samples.")

    if to_ask:
        FAITHFULNESS_JUDGE = "Qwen/Qwen2.5-3B-Instruct"
        print(f"[*] Loading judge: {FAITHFULNESS_JUDGE}")
        tok = AutoTokenizer.from_pretrained(FAITHFULNESS_JUDGE, padding_side='left')
        if tok.pad_token is None: tok.pad_token = tok.eos_token
        mdl = AutoModelForCausalLM.from_pretrained(
            FAITHFULNESS_JUDGE, device_map=device, dtype=MODEL_DTYPE, attn_implementation="sdpa")
        mdl.eval()
        B = JUDGE_BATCH_SIZE
        for bs in range(0, len(to_ask), B):
            idxs = to_ask[bs:bs+B]
            prompts = []
            for i in idxs:
                ctx = extract_context(str(rows[i]['augmented_prompt']))
                msgs = [{"role": "user", "content": build_faith_prompt(ctx, str(rows[i]['generated_answer']))}]
                try:
                    prompts.append(tok.apply_chat_template(
                        msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False))
                except TypeError:
                    prompts.append(tok.apply_chat_template(
                        msgs, tokenize=False, add_generation_prompt=True))
            inp = tok(prompts, return_tensors="pt", padding=True).to(device)
            with torch.no_grad():
                out = mdl.generate(**inp, max_new_tokens=8, do_sample=False)
            for k, i in enumerate(idxs):
                txt = tok.decode(out[k][inp.input_ids.shape[1]:], skip_special_tokens=True).strip()
                raw_outputs[i] = txt
                p = parse_decision(txt)
                scores[i] = p
                if p is None:
                    invalid_outputs.append({
                        'query_id': str(rows[i]['query_id']),
                        'raw_output': txt
                    })
        del mdl, tok; gc.collect(); torch.cuda.empty_cache()

    yes = sum(1 for s in scores if s == 1)
    no = sum(1 for s in scores if s == 0)
    invalid = len(invalid_outputs)
    faithful_perc = yes / max(1, yes + no) * 100
    print(f"\n=== FAITHFULNESS RESULTS ===")
    print(f"  Faithful: {yes}  Unfaithful: {no}  ({faithful_perc:.1f}% faithful)")
    print(f"  Invalid judge responses: {invalid}")
    print(f"  Valid judgments: {yes + no}/{len(rows)}")
    if yes == 0 or no == 0:
        print("  [!!] WARNING: degenerate result.")
    else:
        print("  [OK] both classes present.")

    df_eval['llm_faithfulness_score'] = scores
    df_eval['llm_faithfulness_valid'] = [s is not None for s in scores]
    df_eval['llm_faithfulness_raw'] = raw_outputs
    out_csv = os.path.join(results_dir, f"{group_name}_human_annotation_samples_final_a2.csv")
    df_eval.to_csv(out_csv, index=False, encoding='utf-8')
    invalid_path = os.path.join(results_dir, f"{group_name}_a2_faithfulness_invalid_outputs.json")
    with open(invalid_path, 'w', encoding='utf-8') as f:
        json.dump(invalid_outputs, f, ensure_ascii=False, indent=4)
    print(f"[*] Saved: {out_csv}")
    print(f"[*] Invalid outputs saved: {invalid_path}")
    with open(master_metrics_path, "a", encoding="utf-8") as f:
        f.write("=== [A2] FAITHFULNESS (LLM-based) ===\n")
        f.write(f"Faithful: {faithful_perc:.1f}% ({yes}/{yes+no} valid); invalid={invalid}\n")
        f.write("==================================\n\n")

# %% [markdown]
# # A3 Requirement

# %%
import os
import json
import time
import random
import requests
from tqdm.auto import tqdm

print("[*] Starting data extraction from Wikidata...")

WIKIDATA_ENDPOINT = "https://query.wikidata.org/sparql"
HEADERS = {
    "Accept": "application/json",
    "User-Agent": "MNLP_Homework2_A3/1.0 (andreamasciarelli2@gmail.com)"
}

# Useful properties for QA
USEFUL_PIDS = {
    "P31": "instance of",
    "P106": "occupation",
    "P50": "author",
    "P57": "director",
    "P161": "cast member",
    "P17": "country",
    "P569": "date of birth",
    "P570": "date of death",
    "P136": "genre"
}

def _safe_post_sparql(query: str, timeout: int = 25, max_retries: int = 6):
    """
    POST SPARQL request with retry, exponential backoff, and jitter.
    Returns a JSON dict or None if it fails.
    """
    for attempt in range(max_retries):
        try:
            resp = requests.post(
                WIKIDATA_ENDPOINT,
                data={"query": query},
                headers=HEADERS,
                timeout=timeout
            )

            if resp.status_code in (429, 502, 503, 504):
                sleep_s = (2 ** attempt) + random.uniform(0.0, 0.5)
                time.sleep(sleep_s)
                continue

            resp.raise_for_status()
            return resp.json()

        except requests.exceptions.RequestException:
            sleep_s = (2 ** attempt) + random.uniform(0.0, 0.5)
            time.sleep(sleep_s)

    return None

def fetch_wikidata_batch(wikidata_ids, max_values_per_field=4):
    if not wikidata_ids:
        return {}

    values_block = " ".join([f"wd:{wid}" for wid in wikidata_ids])

    optional_blocks = []
    select_fields = []

    for pid, label in USEFUL_PIDS.items():
        var = label.replace(" ", "_")
        optional_blocks.append(f"OPTIONAL {{ ?item wdt:{pid} ?{var} . }}")
        select_fields.append(f"?{var}")
        select_fields.append(f"?{var}Label")

    query = f"""
    SELECT ?item ?itemLabel {" ".join(select_fields)}
    WHERE {{
      VALUES ?item {{ {values_block} }}
      {" ".join(optional_blocks)}
      SERVICE wikibase:label {{ bd:serviceParam wikibase:language "en". }}
    }}
    """

    data = _safe_post_sparql(query, timeout=25, max_retries=6)
    if data is None:
        return {}

    output = {}

    for row in data.get("results", {}).get("bindings", []):
        qid = row["item"]["value"].split("/")[-1]

        if qid not in output:
            output[qid] = {"Entity_Name": row.get("itemLabel", {}).get("value", qid)}

        for pid, label in USEFUL_PIDS.items():
            var = label.replace(" ", "_")

            val = None
            if f"{var}Label" in row:
                val = row[f"{var}Label"].get("value")
            if not val and var in row:
                val = row[var].get("value")

            if val:
                output[qid].setdefault(label, set()).add(val)
    clean_output = {}
    for qid, info in output.items():
        clean_output[qid] = {}
        for k, v in info.items():
            if isinstance(v, set):
                clean_output[qid][k] = ", ".join(sorted(list(v))[:max_values_per_field])
            else:
                clean_output[qid][k] = v

    return clean_output

wikidata_dict_test = {}
wikidata_dict_blind = {}

# LOCAL CACHE LOAD / FALLBACK MECHANISM
cache_test_path = os.path.normpath(os.path.join(json_dir, f"{group_name}-all-test-wikidata-info.jsonl"))
cache_blind_path = os.path.normpath(os.path.join(json_dir, f"{group_name}-blind-wikidata-info.jsonl"))
backup_test_path = os.path.normpath(os.path.join(root_dir, "Backup", "output", "json", f"{group_name}-all-test-wikidata-info.jsonl"))
backup_blind_path = os.path.normpath(os.path.join(root_dir, "Backup", "output", "json", f"{group_name}-blind-wikidata-info.jsonl"))

def load_wikidata_cache(cache_path, backup_path, target_dict):
    loaded = False
    for path in [cache_path, backup_path]:
        if os.path.exists(path):
            print(f"[*] Found cached Wikidata info at: {path}. Loading...")
            try:
                with open(path, 'r', encoding='utf-8') as f_in:
                    for line_in in f_in:
                        obj_in = json.loads(line_in)
                        target_dict[obj_in['query_id']] = obj_in['wikidata_info']
                loaded = True
                break
            except Exception as e:
                print(f"[!] Error loading cache from {path}: {e}")
    return loaded

test_loaded = load_wikidata_cache(cache_test_path, backup_test_path, wikidata_dict_test)
blind_loaded = load_wikidata_cache(cache_blind_path, backup_blind_path, wikidata_dict_blind)

BATCH_SIZE = 8

# Identify missing query IDs from target dicts and check internet connectivity
is_online = False
checked_connectivity = False

for split_name in ["test", "blind"]:
    dataset_split = final_dataset[split_name]
    target_dict = wikidata_dict_test if split_name == "test" else wikidata_dict_blind
    
    missing_pairs = []
    for row in dataset_split:
        qid = str(row["query_id"])
        wdid = row.get("wikidata_id")
        if wdid and (qid not in target_dict or not target_dict[qid]):
            missing_pairs.append((qid, wdid))
            
    if missing_pairs:
        print(f"[*] Found {len(missing_pairs)} missing items in {split_name} cache.")
        if not checked_connectivity:
            print("[*] Checking connectivity to query.wikidata.org...")
            try:
                test_resp = requests.get("https://query.wikidata.org/", timeout=3, headers=HEADERS)
                if test_resp.status_code == 200:
                    is_online = True
                    print("[*] Connection to Wikidata is active.")
                else:
                    print(f"[!] Wikidata returned status {test_resp.status_code}. Offline mode activated.")
            except Exception as e:
                print(f"[!] Wikidata endpoint is unreachable ({e}). Offline mode activated.")
            checked_connectivity = True
            
        if is_online:
            print(f"[*] Querying Wikidata for {len(missing_pairs)} missing items...")
            for i in tqdm(range(0, len(missing_pairs), BATCH_SIZE)):
                batch = missing_pairs[i:i+BATCH_SIZE]
                batch_qids = [x[0] for x in batch]
                batch_wdids = [x[1] for x in batch]

                results = fetch_wikidata_batch(batch_wdids, max_values_per_field=4)

                for qid, wdid in zip(batch_qids, batch_wdids):
                    target_dict[qid] = results.get(wdid, {})

                time.sleep(0.8 + random.uniform(0.0, 0.4))
        else:
            print(f"[!] Offline/unreachable: skipping live query. Filling missing items with empty dictionary.")
            for qid, wdid in missing_pairs:
                if qid not in target_dict:
                    target_dict[qid] = {}
    else:
        print(f"[*] Split {split_name} is fully cached in memory.")

import os
import json

print("[*] Salvataggio dei fatti Wikidata su disco...")

with open(os.path.join(json_dir, f"{group_name}-all-test-wikidata-info.jsonl"), "w", encoding="utf-8") as f:
    for qid, info in wikidata_dict_test.items():
        line = {"query_id": qid, "wikidata_info": info}
        f.write(json.dumps(line, ensure_ascii=False) + "\n")

with open(os.path.join(json_dir, f"{group_name}-blind-wikidata-info.jsonl"), "w", encoding="utf-8") as f:
    for qid, info in wikidata_dict_blind.items():
        line = {"query_id": qid, "wikidata_info": info}
        f.write(json.dumps(line, ensure_ascii=False) + "\n")

print("[*] File JSONL di Wikidata salvati con successo!")

# %%
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

print("[*] Loading SmolLM2-360M-Instruct for Optimized A3...")

MODEL_NAME = "HuggingFaceTB/SmolLM2-360M-Instruct"
device = "cuda" if torch.cuda.is_available() else "cpu"

tokenizer_2 = AutoTokenizer.from_pretrained(MODEL_NAME, padding_side="left")
if tokenizer_2.pad_token is None:
    tokenizer_2.pad_token = tokenizer_2.eos_token

model_2 = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    dtype=MODEL_DTYPE,
    device_map="auto",
    attn_implementation="sdpa"
)
model_2.eval()

def generate_responses_batch_a3(prompts):
    # Batched generation for concise answers; the token cap is configured above.
    formatted_prompts = []
    for prompt in prompts:
        messages = [{"role": "user", "content": prompt}]
        try:
            formatted = tokenizer_2.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            formatted = tokenizer_2.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        formatted_prompts.append(formatted)

    inputs = tokenizer_2(formatted_prompts, return_tensors="pt", padding=True, truncation=True, max_length=1024).to(model_2.device)

    with torch.no_grad():
        outputs = model_2.generate(
            **inputs,
            max_new_tokens=A3_MAX_NEW_TOKENS,
            do_sample=False
        )

    results = []
    for i, output in enumerate(outputs):
        generated_tokens = output[inputs.input_ids.shape[1]:]
        text = tokenizer_2.decode(generated_tokens, skip_special_tokens=True).strip()
        results.append(text)
    return results

print("[*] Model successfully loaded and ready!")


# %%
from tqdm.auto import tqdm
import json
import os
import re
from nltk.tokenize import word_tokenize

print("[*] Starting Highly Optimized Enriched RAG Generation (A3)...")

GEN_BATCH_SIZE = A3_GENERATION_BATCH_SIZE
model_a3_test = {}
model_a3_blind = {}

# Queries that actually received Wikidata facts (for the injected-subset evaluation).
a3_injected_qids = {"test": set(), "blind": set()}
# High-precision single value per query, used for symbolic KG override (KG as ANSWER source).
a3_fallback = {"test": {}, "blind": {}}

# Relations precise/unambiguous enough to OVERRIDE the LM answer when the LM disagrees.
A3_OVERRIDE_SAFE = {"author", "director", "date of birth", "date of death"}

def matched_relations(query, wiki_info):
    """High-precision gating. author/director require an explicit 'who/whom' question
    so that "WHEN was X written" (a date question) does NOT trigger the author relation.
    'where' is deliberately never mapped to country."""
    if not wiki_info:
        return []
    t = set(re.findall(r"[a-z0-9']+", query.lower()))
    who = bool(t & {"who", "whom"})
    out = []
    if who and (t & {"wrote", "writer", "author", "written"}) and wiki_info.get("author"):
        out.append("author")
    if who and (t & {"director", "directed"}) and wiki_info.get("director"):
        out.append("director")
    if (t & {"born", "birth"}) and wiki_info.get("date of birth"):
        out.append("date of birth")
    if (t & {"died", "death"}) and wiki_info.get("date of death"):
        out.append("date of death")
    if (t & {"country", "nation", "nationality"}) and wiki_info.get("country"):
        out.append("country")
    return out

def _clean_fact_value(v):
    """Drop blank-node / URI garbage and timestamp suffixes from Wikidata values."""
    if not isinstance(v, str):
        return ""
    v = v.strip()
    if (not v) or v.startswith("http") or "wikidata.org" in v or "genid" in v:
        return ""
    return v.replace("T00:00:00Z", "").strip()

def entity_in_query(entity_name, query):
    """Guard against wrong-entity injection: require an entity token in the query."""
    if not entity_name:
        return False
    q = query.lower()
    ent_tokens = [t for t in re.findall(r"[a-z0-9']+", entity_name.lower()) if len(t) > 2]
    return any(t in q for t in ent_tokens) if ent_tokens else False

def _norm(s):
    """Use the B2 normalizer if present; otherwise a compatible local fallback."""
    if 'normalize_answer' in globals():
        return normalize_answer(s)
    import string as _st
    s = str(s).lower()
    s = "".join(ch for ch in s if ch not in set(_st.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())

def clean_generated_answer(text):
    text = str(text).strip()
    text = text.split("\n")[0].strip()
    for sep in (". ", "? ", "! "):
        if sep in text:
            text = text.split(sep)[0].strip()
    text = text.rstrip(".,:;!?").strip('"').strip("'")
    return " ".join(text.split())

for split_name, target_dict in [("test", model_a3_test), ("blind", model_a3_blind)]:
    print(f"\n[*] Preparing prompts for split: {split_name}...")
    dataset_split = final_dataset[split_name]
    current_wiki_dict = wikidata_dict_test if split_name == "test" else wikidata_dict_blind

    prompts = []
    qids = []

    for row in dataset_split:
        qid = str(row["query_id"])
        query = row["query"]

        retrieved_chunks = query_to_text_chunks.get(qid, [])
        retrieved_chunks = retrieved_chunks + [""] * (3 - len(retrieved_chunks))

        wiki_info = current_wiki_dict.get(qid, {})
        entity = wiki_info.get("Entity_Name", "") if wiki_info else ""

        fields = matched_relations(query, wiki_info)
        facts = []
        if fields and entity_in_query(entity, query):
            for k in fields:
                v = _clean_fact_value(wiki_info.get(k, ""))
                if v:
                    facts.append(f"{k}: {v}")
                    # remember a single-valued high-precision fact for override
                    if (k in A3_OVERRIDE_SAFE and "," not in v
                            and qid not in a3_fallback[split_name]):
                        a3_fallback[split_name][qid] = v

        inject = bool(facts)
        if inject:
            a3_injected_qids[split_name].add(qid)
            facts_str = ", ".join(facts)
            prompt = (
                "You are a precise question answering assistant. Read the information below and "
                "answer the question with a very short phrase, name, date, or number. Do not write "
                "full sentences. Do not repeat the question. Provide only the direct answer.\n\n"
                f"Wikidata: {entity} ({facts_str})\n\n"
                "Information:\n"
                f"1. {retrieved_chunks[0]}\n"
                f"2. {retrieved_chunks[1]}\n"
                f"3. {retrieved_chunks[2]}\n\n"
                f"Question: {query}\n"
                "Answer:"
            )
        else:
            prompt = (
                "You are a precise question answering assistant. Read the information below and "
                "answer the question with a very short phrase, name, date, or number. Do not write "
                "full sentences. Do not repeat the question. Provide only the direct answer.\n\n"
                "Information:\n"
                f"1. {retrieved_chunks[0]}\n"
                f"2. {retrieved_chunks[1]}\n"
                f"3. {retrieved_chunks[2]}\n\n"
                f"Question: {query}\n"
                "Answer:"
            )

        prompts.append(prompt)
        qids.append(qid)

    print(f"[*] Split {split_name}: Wikidata injected on {len(a3_injected_qids[split_name])}/{len(prompts)} queries "
          f"({len(a3_fallback[split_name])} override-eligible).")
    print(f"[*] Generating answers for {len(prompts)} queries...")
    for i in tqdm(range(0, len(prompts), GEN_BATCH_SIZE)):
        batch_prompts = prompts[i:i+GEN_BATCH_SIZE]
        batch_qids = qids[i:i+GEN_BATCH_SIZE]

        batch_outputs = generate_responses_batch_a3(batch_prompts)

        for qid, prompt, raw_output in zip(batch_qids, batch_prompts, batch_outputs):
            clean_output = clean_generated_answer(raw_output)
            target_dict[qid] = {"response": clean_output, "prompt": prompt}

    # ---- Symbolic KG override: when the LM answer does NOT contain the high-precision
    #      fact (LM is empty / off), replace it with the Wikidata value. ----
    n_override = 0
    for qid in list(target_dict.keys()):
        fb = a3_fallback[split_name].get(qid)
        if not fb:
            continue
        ans = target_dict[qid]["response"]
        if _norm(fb) and _norm(fb) not in _norm(ans):
            target_dict[qid]["response"] = fb
            n_override += 1
    print(f"[*] Split {split_name}: KG override applied on {n_override} queries.")

def save_strict_jsonl(filepath, data_dict):
    with open(filepath, "w", encoding="utf-8") as f:
        for qid, content in data_dict.items():
            line = {
                "query_id": qid,
                "retrieved_chunks": top_k_indices_dict.get(qid, []),
                "augmented_prompt": content["prompt"],
                "generated_answer": content["response"]
            }
            f.write(json.dumps(line, ensure_ascii=False) + "\n")
    print(f"[*] Saved perfectly formatted file: {filepath}")

save_strict_jsonl(os.path.join(json_dir, f"{group_name}-all-test-smollm2-wikidata.jsonl"), model_a3_test)
save_strict_jsonl(os.path.join(json_dir, f"{group_name}-blind-smollm2-wikidata.jsonl"), model_a3_blind)

print("\n[*] REQUIREMENT A3 COMPLETELY FINISHED! 🎉")


# %%
from bert_score import score
import numpy as np
import os
import json

print("\n[*] Evaluating A3 Wikidata Performance (including BERTScore)...")

# ---- Multi-reference golds (any valid short_answer alias counts) ----
def _gt_list_a3(row):
    sa = row.get('short_answer')
    refs = []
    if isinstance(sa, list):
        refs = [str(x) for x in sa if str(x).strip()]
    elif isinstance(sa, str) and sa.strip():
        refs = [sa]
    if not refs:
        a = row.get('answer', '')
        if a:
            refs = [str(a)]
    return refs

gt_all = {str(row['query_id']): _gt_list_a3(row) for row in final_dataset['test']}

# Backward-compatible single-string ground truths (used for BERTScore references).
if 'ground_truths' not in globals():
    ground_truths = {row['query_id']: get_ground_truth_string(row) for row in final_dataset['test']}

def _em_m(pred, refs):  return max((exact_match_score(pred, r) for r in refs), default=0)
def _sub_m(pred, refs): return max((sub_em_score(pred, r) for r in refs), default=0)
def _met_m(pred, refs): return max((calculate_meteor(pred, r) for r in refs), default=0.0)

# ---------- Full-set metrics ----------
total_em, total_sub_em, total_meteor, count = 0, 0, 0, 0
preds_for_bert, refs_for_bert = [], []

for qid, pred_data in model_a3_test.items():
    refs = gt_all.get(str(qid))
    if refs:
        pred_text = pred_data['response']
        total_em += _em_m(pred_text, refs)
        total_sub_em += _sub_m(pred_text, refs)
        total_meteor += _met_m(pred_text, refs)
        preds_for_bert.append(pred_text if pred_text.strip() else "Empty")
        refs_for_bert.append(refs[0])
        count += 1

if count > 0:
    metrics_wikidata = {
        "EM": (total_em / count) * 100,
        "subEM": (total_sub_em / count) * 100,
        "METEOR": (total_meteor / count) * 100
    }

    print("[*] Computing BERTScore (this might take a few seconds)...")
    try:
        P, R, F1 = score(
            preds_for_bert,
            refs_for_bert,
            lang="en",
            verbose=False,
            device=str(device),
            batch_size=BERTSCORE_BATCH_SIZE,
        )
        metrics_wikidata["BERTScore_F1"] = np.mean(F1.tolist()) * 100
    except Exception as e:
        print(f"[!] A3 BERTScore calculation failed offline: {e}. Falling back to pre-computed scores.")
        backup_bert_path = os.path.join(root_dir, "Backup", "output", "results", f"{group_name}_a2_bertscore_results.json")
        if os.path.exists(backup_bert_path):
            with open(backup_bert_path, 'r', encoding='utf-8') as f_b:
                cached_bert = json.load(f_b)
            metrics_wikidata["BERTScore_F1"] = cached_bert.get("SmolLM2_Wikidata", {}).get("BERTScore_F1", 0.0)
        else:
            metrics_wikidata["BERTScore_F1"] = 0.0

    print("\n=== [A3] WIKIDATA ENRICHED RAG METRICS (full test set, multi-ref) ===")
    print(f"Exact Match:  {metrics_wikidata['EM']:.2f}%")
    print(f"Sub-EM:       {metrics_wikidata['subEM']:.2f}%")
    print(f"METEOR:       {metrics_wikidata['METEOR']:.2f}%")
    print(f"BERTScore F1: {metrics_wikidata['BERTScore_F1']:.2f}%")
    print("==========================================\n")

# ---------- Injected-subset metrics (Standard vs Enriched on the SAME qids) ----------
def _score_on(preds, qids):
    em = sub = met = n = 0
    for q in qids:
        refs = gt_all.get(str(q))
        if refs and q in preds:
            pred_text = preds[q]['response'] if isinstance(preds[q], dict) else preds[q]
            em  += _em_m(pred_text, refs)
            sub += _sub_m(pred_text, refs)
            met += _met_m(pred_text, refs)
            n   += 1
    if n == 0:
        return {"EM": 0.0, "subEM": 0.0, "METEOR": 0.0}, 0
    return {"EM": em/n*100, "subEM": sub/n*100, "METEOR": met/n*100}, n

injected = sorted(a3_injected_qids.get("test", set())) if 'a3_injected_qids' in globals() else []
subset_lines = []
if injected:
    rag_path = os.path.join(json_dir, f"{group_name}-all-test-smollm2-rag.jsonl")
    rag_preds = load_jsonl_results(rag_path) if os.path.exists(rag_path) else {}

    enriched_subset, n_sub = _score_on(model_a3_test, injected)
    standard_subset, _     = _score_on(rag_preds, injected)

    print(f"=== [A3] INJECTED SUBSET ONLY ({n_sub} queries with Wikidata facts) ===")
    print(f"{'METRIC':<10} | {'STANDARD RAG':<13} | {'ENRICHED (KG)':<13} | DELTA")
    print("-" * 56)
    for m in ("EM", "subEM", "METEOR"):
        d = enriched_subset[m] - standard_subset[m]
        print(f"{m:<10} | {standard_subset[m]:<12.2f}% | {enriched_subset[m]:<12.2f}% | {d:+.2f}")
        subset_lines.append(f"{m}: standard {standard_subset[m]:.2f}% -> enriched {enriched_subset[m]:.2f}% ({d:+.2f})")
    print("=" * 56 + "\n")

    a3_subset_out = {"n_injected": n_sub, "standard": standard_subset, "enriched": enriched_subset}
    try:
        a3_subset_path = os.path.join(results_dir, f"{group_name}_a3_wikidata_subset.json")
        with open(a3_subset_path, "w", encoding="utf-8") as f:
            json.dump(a3_subset_out, f, indent=4)
        print(f"[*] A3 injected-subset metrics saved to: {a3_subset_path}")
    except Exception as e:
        print(f"[!] Could not save A3 subset JSON: {e}")
else:
    print("[!] No queries received Wikidata injection; subset comparison skipped.")

# ---------- Persist ----------
with open(master_metrics_path, "a", encoding="utf-8") as f:
    f.write("=== [A3] WIKIDATA ENRICHED RAG (SmolLM2, multi-ref) ===\n")
    f.write(f"Exact Match (EM) : {metrics_wikidata['EM']:.2f}%\n")
    f.write(f"sub-Exact Match  : {metrics_wikidata['subEM']:.2f}%\n")
    f.write(f"METEOR Score     : {metrics_wikidata['METEOR']:.2f}%\n")
    f.write(f"BERTScore F1     : {metrics_wikidata['BERTScore_F1']:.2f}%\n")
    if injected:
        f.write(f"--- Injected subset ({len(injected)} queries, Standard vs Enriched) ---\n")
        for ln in subset_lines:
            f.write(ln + "\n")
    f.write("============================================\n\n")

print("[*] Evaluation saved!")

bert_json_path = os.path.join(results_dir, f"{group_name}_a2_bertscore_results.json")
if os.path.exists(bert_json_path):
    try:
        with open(bert_json_path, "r", encoding="utf-8") as f:
            bert_history = json.load(f)
    except Exception:
        bert_history = {}
else:
    bert_history = {}
bert_history["SmolLM2_Wikidata"] = {"BERTScore_F1": metrics_wikidata["BERTScore_F1"]}
with open(bert_json_path, "w", encoding="utf-8") as f:
    json.dump(bert_history, f, indent=4)

b2_json_path = os.path.join(results_dir, "b2_automatic_metrics_results.json")
if os.path.exists(b2_json_path):
    try:
        with open(b2_json_path, "r", encoding="utf-8") as f:
            b2_results = json.load(f)
    except Exception:
        b2_results = {}
else:
    b2_results = {}
b2_results["SmolLM2_Wikidata"] = {
    "EM": metrics_wikidata["EM"],
    "subEM": metrics_wikidata["subEM"],
    "METEOR": metrics_wikidata["METEOR"]
}
with open(b2_json_path, "w", encoding="utf-8") as f:
    json.dump(b2_results, f, indent=4)

print("[*] Wikidata metrics updated in b2_automatic_metrics_results.json and BERTScore results!")


# %% [markdown]
# ### Generation Sanity Check

# %%
check_generations(os.path.join(JSON_DIR, f"{GROUP}-all-test-smollm2-wikidata.jsonl"))

# %% [markdown]
# # Plot

# %%
import os
import json
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix

print("[*] Generating Data Visualizations...")
sns.set_theme(style="whitegrid", context="paper", font_scale=1.2)

# Dynamic path resolution to allow standalone running of this cell
if 'root_dir' not in globals():
    current_dir = os.getcwd()
    if os.path.basename(current_dir) == "src":
        root_dir = os.path.abspath(os.path.join(current_dir, ".."))
    else:
        root_dir = os.path.abspath(current_dir)
    
    output_dir = os.path.join(root_dir, "output")
    results_dir = os.path.join(output_dir, "results")
    images_dir = os.path.join(output_dir, "images")
    json_dir = os.path.join(output_dir, "json")
    group_name = "Better_Than_C-3PO"
    master_metrics_path = os.path.join(output_dir, f"{group_name}-all-metrics-report.txt")

# Global plot ordering for consistent configuration listing
plot_order = [
    "Qwen3_Baseline", "SmolLM2_Baseline",
    "Qwen3_RAG", "SmolLM2_RAG",
    "Qwen3_Oracle", "SmolLM2_Oracle",
    "SmolLM2_FewShot", "SmolLM2_Wikidata"
]


# Load Inference Times dynamically from JSON file
parsed_times = {}
times_json_path = os.path.join(results_dir, "inference_times_results.json")
if os.path.exists(times_json_path):
    try:
        with open(times_json_path, "r", encoding="utf-8") as f:
            parsed_times = json.load(f)
    except Exception:
        parsed_times = {}

# Merge with in-memory variables if available (e.g. running full notebook)
if 'inference_times' in globals():
    for k, v in inference_times.items():
        mapped_key = k
        if k == 'Smol_Baseline': mapped_key = 'SmolLM2_Baseline'
        elif k == 'Smol_RAG': mapped_key = 'SmolLM2_RAG'
        elif k == 'Smol_Oracle': mapped_key = 'SmolLM2_Oracle'
        elif k == 'Smol_FewShot' or k == 'Smol_Fewshot': mapped_key = 'SmolLM2_FewShot'
        elif k == 'Smol_Finetuned': mapped_key = 'SmolLM2_Finetuned'
        elif k == 'Smol_Wikidata': mapped_key = 'SmolLM2_Wikidata'
        elif k == 'Qwen_Baseline': mapped_key = 'Qwen3_Baseline'
        elif k == 'Qwen_RAG': mapped_key = 'Qwen3_RAG'
        elif k == 'Qwen_Oracle': mapped_key = 'Qwen3_Oracle'
        parsed_times[mapped_key] = v

# Safe fallback/merge with TXT report parsing
if os.path.exists(master_metrics_path):
    try:
        with open(master_metrics_path, "r", encoding="utf-8") as f:
            for line in f:
                if ":" in line and "seconds" in line:
                    try:
                        name_part, time_part = line.split(":")
                        name = name_part.strip().replace(" ", "_")
                        if "Finetuned" in name:
                            name = "SmolLM2_Finetuned"
                        time_val = float(time_part.replace("seconds", "").strip())
                        if name not in parsed_times:
                            parsed_times[name] = time_val
                    except ValueError:
                        continue
    except Exception:
        pass

missing_times = [c for c in plot_order if c not in parsed_times]
if missing_times:
    print(f"[!] WARNING: no measured inference time for: {', '.join(missing_times)} — skipped in time-based plots.")

# Save updated inference times back to JSON file to keep it persistent
try:
    with open(times_json_path, "w", encoding="utf-8") as f:
        json.dump(parsed_times, f, indent=4)
    print(f"[*] Updated inference times saved back to: {times_json_path}")
except Exception as e:
    print(f"[!] Warning: Could not write updated inference times to JSON: {e}")

# Load Automatic Metrics (EM, subEM, METEOR)
b2_json_path = os.path.join(results_dir, "b2_automatic_metrics_results.json")
if os.path.exists(b2_json_path):
    with open(b2_json_path, "r", encoding="utf-8") as f:
        b2_results = json.load(f)
else:
    b2_results = {}

missing_metrics = [c for c in plot_order if c not in b2_results]
if missing_metrics:
    print(f"[!] WARNING: no real metrics found for: {', '.join(missing_metrics)}.")
    print("[!] These configurations are EXCLUDED from all plots (no placeholder values are used).")
plot_order = [c for c in plot_order if c in b2_results]

# Load BERTScore Results
bert_json_path = os.path.join(results_dir, f"{group_name}_a2_bertscore_results.json")
if os.path.exists(bert_json_path):
    with open(bert_json_path, "r", encoding="utf-8") as f:
        bertscore_results = json.load(f)
else:
    bertscore_results = {}

bert_order = [c for c in plot_order if "BERTScore_F1" in bertscore_results.get(c, {})]
missing_bert = [c for c in plot_order if c not in bert_order]
if missing_bert:
    print(f"[!] WARNING: no BERTScore found for: {', '.join(missing_bert)} — skipped in BERTScore plots.")


# ==========================================
# [B1] PLOT 1: INFERENCE TIME COMPARISON
# ==========================================
print("[*] Generating [B1] Plot 1: Inference Times...")
time_order = [c for c in plot_order if c in parsed_times]
if not time_order:
    raise RuntimeError("No measured inference times available — run the generation cells first.")
times_list = [parsed_times[c] for c in time_order]
df_times = pd.DataFrame({"Configuration": time_order, "Time (seconds)": times_list})

plt.figure(figsize=(10, 6))
ax = sns.barplot(
    x="Time (seconds)",
    y="Configuration",
    data=df_times,
    palette="magma",
    hue="Configuration",
    legend=False
)
ax.set_title("[B1] Inference Time Comparison across All Configurations", fontweight="bold")
ax.set_xlabel("Time (seconds)")
ax.set_ylabel("")

for i, v in enumerate(df_times["Time (seconds)"]):
    ax.text(v + (max(times_list)*0.01), i, f"{v:.1f}s", va="center", fontweight="bold")

plt.tight_layout()
time_plot_path = os.path.join(images_dir, f"{group_name}_inference_times.pdf")
plt.savefig(time_plot_path, dpi=300)
plt.show()
print(f"[*] Saved Inference Time plot to: {time_plot_path}")


# ==========================================
# [B1] PLOT 2: BASELINE vs RAG vs ORACLE — per model
# ==========================================
print("[*] Generating [B1] Plot 2: Baseline vs RAG vs Oracle per Model...")

b1_configs = {
    "Qwen3": ["Qwen3_Baseline", "Qwen3_RAG", "Qwen3_Oracle"],
    "SmolLM2": ["SmolLM2_Baseline", "SmolLM2_RAG", "SmolLM2_Oracle"]
}

fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=False)
for ax, (model_name, configs) in zip(axes, b1_configs.items()):
    data = []
    for cfg in configs:
        if cfg not in b2_results:
            print(f"[!] Plot 2: skipping {cfg} (no real metrics).")
            continue
        setting = cfg.split("_")[1]
        m = b2_results[cfg]
        for metric in ["EM", "subEM", "METEOR"]:
            data.append({"Setting": setting, "Metric": metric, "Score": m.get(metric, 0.0)})
    if not data:
        ax.set_visible(False)
        continue
    df_b1 = pd.DataFrame(data)
    sns.barplot(x="Setting", y="Score", hue="Metric", data=df_b1, palette="mako", ax=ax)
    ax.set_title(f"[B1] {model_name}: Baseline / RAG / Oracle", fontweight="bold")
    ax.set_ylabel("Score (%)")
    ax.set_xlabel("")
    ax.legend(title="Metric", loc="upper left")
    for p in ax.patches:
        h = p.get_height()
        if not np.isnan(h) and h > 0.5:
            ax.annotate(f"{h:.1f}", (p.get_x() + p.get_width() / 2., h),
                        ha="center", va="bottom", fontsize=8, fontweight="bold", xytext=(0, 3),
                        textcoords="offset points")

plt.suptitle("[B1] Per-Model Performance: Baseline vs RAG vs Oracle", fontsize=13, fontweight="bold")
plt.tight_layout()
b1_plot_path = os.path.join(images_dir, f"{group_name}_b1_settings_comparison.pdf")
plt.savefig(b1_plot_path, dpi=300, bbox_inches="tight")
plt.show()
print(f"[*] Saved B1 Settings Comparison plot to: {b1_plot_path}")


# ==========================================
# [B1] PLOT 3: QWEN3 vs SMOLLM2 — RAG head-to-head
# ==========================================
print("[*] Generating [B1] Plot 3: Qwen3 vs SmolLM2 RAG head-to-head...")

rag_configs = [c for c in ["Qwen3_RAG", "SmolLM2_RAG"] if c in b2_results]
data_rag = []
for cfg in rag_configs:
    m = b2_results[cfg]
    for metric in ["EM", "subEM", "METEOR"]:
        data_rag.append({"Model": cfg.replace("_RAG", ""), "Metric": metric, "Score": m.get(metric, 0.0)})

if not data_rag:
    raise RuntimeError("Plot 3: no RAG metrics available — run B2 automatic evaluation first.")
df_rag_cmp = pd.DataFrame(data_rag)
plt.figure(figsize=(8, 5))
ax = sns.barplot(x="Metric", y="Score", hue="Model", data=df_rag_cmp, palette="Set1")
ax.set_title("[B1] Model Comparison: Qwen3 vs SmolLM2 (RAG Setting)", fontweight="bold")
ax.set_ylabel("Score (%)")
ax.set_xlabel("")
for p in ax.patches:
    h = p.get_height()
    if not np.isnan(h) and h > 0.5:
        ax.annotate(f"{h:.2f}%", (p.get_x() + p.get_width() / 2., h),
                    ha="center", va="bottom", fontsize=9, fontweight="bold", xytext=(0, 3),
                    textcoords="offset points")
plt.legend(title="Model")
plt.tight_layout()
b1_head2head_path = os.path.join(images_dir, f"{group_name}_b1_qwen_vs_smollm2_rag.pdf")
plt.savefig(b1_head2head_path, dpi=300, bbox_inches="tight")
plt.show()
print(f"[*] Saved B1 Head-to-Head plot to: {b1_head2head_path}")


# ==========================================
# [B2] PLOT 4: AUTOMATIC METRICS — ALL CONFIGS (EM, subEM, METEOR)
# ==========================================
print("[*] Generating [B2] Plot 4: Automatic Metrics (all configs)...")
metrics_data = []
for config in plot_order:
    metrics = b2_results[config]
    metrics_data.append({"Config": config, "Metric": "EM", "Score": metrics.get("EM", 0.0)})
    metrics_data.append({"Config": config, "Metric": "subEM", "Score": metrics.get("subEM", 0.0)})
    metrics_data.append({"Config": config, "Metric": "METEOR", "Score": metrics.get("METEOR", 0.0)})

df_metrics = pd.DataFrame(metrics_data)

plt.figure(figsize=(12, 6))
ax = sns.barplot(
    x="Config",
    y="Score",
    hue="Metric",
    data=df_metrics,
    palette="mako"
)
ax.set_title("[B2] Automatic Evaluation Metrics Comparison across All Configurations", fontweight="bold")
ax.set_ylabel("Score (%)")
ax.set_xlabel("")
plt.xticks(rotation=35, ha="right")
plt.legend(title="Metrics", loc="upper left")

plt.tight_layout()
metrics_plot_path = os.path.join(images_dir, f"{group_name}_automatic_metrics.pdf")
plt.savefig(metrics_plot_path, dpi=300, bbox_inches="tight")
plt.show()
print(f"[*] Saved [B2] Automatic Metrics plot to: {metrics_plot_path}")


# ==========================================
# [B2] PLOT 5: BERTSCORE F1 — ALL CONFIGS
# ==========================================
print("[*] Generating [B2] Plot 5: BERTScore F1...")
if not bert_order:
    print("[!] Skipping Plot 5: no BERTScore results available (run A2 BERTScore cell first).")
if bert_order:
    f1_scores = [bertscore_results[c]["BERTScore_F1"] for c in bert_order]
    df_bert = pd.DataFrame({"Configuration": bert_order, "BERTScore F1": f1_scores})

    plt.figure(figsize=(10, 6))
    ax = sns.barplot(
        x="BERTScore F1",
        y="Configuration",
        data=df_bert,
        palette="crest",
        hue="Configuration",
        legend=False
    )
    ax.set_title("[B2] Semantic Similarity: BERTScore F1 Comparison", fontweight="bold")
    ax.set_xlim(80, 95)
    ax.set_xlabel("BERTScore F1 (%)")
    ax.set_ylabel("")

    for i, v in enumerate(df_bert["BERTScore F1"]):
        ax.text(v + 0.1, i, f"{v:.2f}%", va="center", fontweight="bold")

    plt.tight_layout()
    bert_plot_path = os.path.join(images_dir, f"{group_name}_bertscore.pdf")
    plt.savefig(bert_plot_path, dpi=300)
    plt.show()
    print(f"[*] Saved [B2] BERTScore plot to: {bert_plot_path}")


# ==========================================
# [B2] PLOT 6: LLM-AS-A-JUDGE — SCORE DISTRIBUTION
# ==========================================
print("[*] Generating [B2] Plot 6: LLM-as-a-Judge score distribution...")
csv_judge_base_path = os.path.join(results_dir, f"{group_name}_human_annotation_samples.csv")
if os.path.exists(csv_judge_base_path):
    df_judge = pd.read_csv(csv_judge_base_path)
    if "llm_judge_a" in df_judge.columns:
        judge_counts = df_judge["llm_judge_a"].value_counts().sort_index()
        plt.figure(figsize=(6, 4))
        x_labels = judge_counts.index.astype(str).map({"0": "Incorrect (0)", "1": "Correct (1)"})
        
        # Wrapped in a DataFrame to avoid Seaborn palette/hue warnings
        df_plot_6 = pd.DataFrame({
            "LLM Judge Score": x_labels,
            "Count": judge_counts.values
        })
        
        ax = sns.barplot(
            data=df_plot_6,
            x="LLM Judge Score",
            y="Count",
            hue="LLM Judge Score",
            palette=["#E74C3C", "#2ECC71"],
            legend=False
        )
        ax.set_title("[B2] LLM-as-a-Judge Score Distribution (Best RAG Model)", fontweight="bold")
        ax.set_xlabel("LLM Judge Score")
        ax.set_ylabel("Count")
        for p in ax.patches:
            ax.annotate(f"{int(p.get_height())}", (p.get_x() + p.get_width() / 2., p.get_height()),
                        ha="center", va="bottom", fontweight="bold")
        plt.tight_layout()
        judge_dist_path = os.path.join(images_dir, f"{group_name}_b2_judge_distribution.pdf")
        plt.savefig(judge_dist_path, dpi=300)
        plt.show()
        print(f"[*] Saved [B2] LLM Judge Distribution plot to: {judge_dist_path}")
    else:
        print("[!] llm_judge_a column not found in annotation CSV.")
else:
    print(f"[!] Cannot generate [B2] LLM Judge distribution: {csv_judge_base_path} not found.")


# ==========================================
# [B2] PLOT 7: CONFUSION MATRIX (Human Annotator 1 vs LLM Judge B)
# ==========================================
csv_judge_path = os.path.join(results_dir, f"{group_name}_human_annotation_samples_multi_judge.csv")
if os.path.exists(csv_judge_path):
    df_eval = pd.read_csv(csv_judge_path)
    if "annotator_1" in df_eval.columns and "llm_judge_b" in df_eval.columns:
        h1 = pd.to_numeric(df_eval["annotator_1"], errors="coerce").fillna(0).astype(int)
        llm = pd.to_numeric(df_eval["llm_judge_b"], errors="coerce").fillna(0).astype(int)

        cm = confusion_matrix(h1, llm, labels=[0, 1])

        plt.figure(figsize=(6, 5))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False,
                    xticklabels=["LLM says NO (0)", "LLM says YES (1)"],
                    yticklabels=["Human says NO (0)", "Human says YES (1)"],
                    annot_kws={"size": 16, "weight": "bold"})

        plt.title("[B2] Confusion Matrix: Human Annotator 1 vs Qwen-3B Judge", fontweight="bold", pad=15)
        plt.ylabel("Human Annotator 1")
        plt.xlabel("LLM Judge (Human-Aligned)")

        plt.tight_layout()
        cm_path = os.path.join(images_dir, f"{group_name}_confusion_matrix.pdf")
        plt.savefig(cm_path, dpi=300)
        plt.show()
        print(f"[*] Saved [B2] Confusion Matrix to: {cm_path}")
else:
    print(f"[!] Cannot generate [B2] Confusion Matrix: {csv_judge_path} not found.")


# ==========================================
# [B2] PLOT 8: COHEN'S KAPPA — HUMAN INTER-ANNOTATOR AGREEMENT
# ==========================================
print("[*] Generating [B2] Plot 8: Cohen's Kappa Human Agreement...")
completed_csv_path = os.path.join(results_dir, f"{group_name}_human_annotation_samples.csv")
if os.path.exists(completed_csv_path):
    df_kappa_base = pd.read_csv(completed_csv_path)
    if "annotator_1" in df_kappa_base.columns and "annotator_2" in df_kappa_base.columns:
        from sklearn.metrics import cohen_kappa_score
        a1 = pd.to_numeric(df_kappa_base["annotator_1"], errors="coerce").dropna().astype(int)
        a2 = pd.to_numeric(df_kappa_base["annotator_2"], errors="coerce").dropna().astype(int)
        shared_idx = a1.index.intersection(a2.index)
        if len(shared_idx) > 0:
            kappa_human = cohen_kappa_score(a1[shared_idx], a2[shared_idx])
            plt.figure(figsize=(5, 4))
            x_labels = ["Annotator 1 vs Annotator 2"]
            
            # Wrapped in a DataFrame to avoid Seaborn palette/hue warnings
            df_plot_8 = pd.DataFrame({
                "Agreement": x_labels,
                "Kappa Score": [kappa_human]
            })
            
            ax = sns.barplot(
                data=df_plot_8,
                x="Agreement",
                y="Kappa Score",
                hue="Agreement",
                palette=["#3498DB"],
                legend=False
            )
            ax.set_title("[B2] Inter-Annotator Agreement (Cohen's Kappa)", fontweight="bold")
            ax.set_ylabel("Kappa Score")
            ax.set_ylim(0, 1.0)
            ax.annotate(f"{kappa_human:.4f}", (0, kappa_human + 0.02), ha="center", fontweight="bold", fontsize=13)
            plt.tight_layout()
            kappa_human_path = os.path.join(images_dir, f"{group_name}_b2_kappa_human.pdf")
            plt.savefig(kappa_human_path, dpi=300)
            plt.show()
            print(f"[*] Saved [B2] Human Kappa plot to: {kappa_human_path}")
        else:
            print("[!] Not enough shared annotations to compute kappa.")
    else:
        print("[!] annotator_1 / annotator_2 columns not found.")
else:
    print(f"[!] Cannot generate [B2] Human Kappa: {completed_csv_path} not found.")


# ==========================================
# [B1/B2] PLOT 9: TRADE-OFF — EFFICIENCY vs ACCURACY
# ==========================================
print("[*] Generating [B1/B2] Plot 9: Trade-off Efficiency vs Accuracy...")
tradeoff_data = []
for config in plot_order:
    if config not in parsed_times:
        continue
    tradeoff_data.append({
        "Model": config,
        "Inference Time (s)": parsed_times[config],
        "Exact Match (%)": b2_results[config]["EM"]
    })
if not tradeoff_data:
    raise RuntimeError("Plot 9: no configurations with both timing and metrics available.")
df_trade = pd.DataFrame(tradeoff_data)

plt.figure(figsize=(10, 6))
ax = sns.scatterplot(
    data=df_trade,
    x="Inference Time (s)",
    y="Exact Match (%)",
    hue="Model",
    s=250,
    palette="tab10",
    edgecolor="black"
)

for i, row in df_trade.iterrows():
    label_name = row["Model"].replace("_", "\n")
    plt.text(
        row["Inference Time (s)"] + 6.0,
        row["Exact Match (%)"] - 0.2,
        label_name,
        fontsize=9,
        fontweight="bold"
    )

ax.set_title("[B1/B2] Trade-off: Inference Time vs Exact Match Accuracy", fontweight="bold")
ax.set_xlabel("Inference Time (seconds)")
ax.set_ylabel("Exact Match (%)")
plt.legend(bbox_to_anchor=(1.05, 1), loc="upper left")
plt.tight_layout()

tradeoff_path = os.path.join(images_dir, f"{group_name}_tradeoff_scatter.pdf")
plt.savefig(tradeoff_path, dpi=300, bbox_inches="tight")
plt.show()
print(f"[*] Saved [B1/B2] Trade-off plot to: {tradeoff_path}")


# ==========================================
# [A1] PLOT 10: FEW-SHOT vs ZERO-SHOT RAG
# ==========================================
print("[*] Generating [A1] Plot 10: Few-Shot vs Zero-Shot RAG...")
a1_configs = [c for c in ["SmolLM2_RAG", "SmolLM2_FewShot"] if c in b2_results]
if len(a1_configs) < 2:
    print(f"[!] Plot 10: missing metrics for {set(['SmolLM2_RAG', 'SmolLM2_FewShot']) - set(a1_configs)} — plot may be partial.")
data_a1 = []
for cfg in a1_configs:
    m = b2_results[cfg]
    label = "Zero-Shot RAG" if cfg == "SmolLM2_RAG" else "Few-Shot RAG"
    for metric in ["EM", "subEM", "METEOR"]:
        data_a1.append({"Prompting Strategy": label, "Metric": metric, "Score": m.get(metric, 0.0)})

if not data_a1:
    raise RuntimeError("Plot 10: no A1 metrics available — run the A1 evaluation cell first.")
df_a1 = pd.DataFrame(data_a1)
plt.figure(figsize=(9, 5))
ax = sns.barplot(x="Metric", y="Score", hue="Prompting Strategy", data=df_a1, palette="Set2")
ax.set_title("[A1] Few-Shot vs Zero-Shot Prompting (SmolLM2)", fontweight="bold")
ax.set_ylabel("Score (%)")
ax.set_xlabel("")
for p in ax.patches:
    h = p.get_height()
    if not np.isnan(h) and h > 0.5:
        ax.annotate(f"{h:.2f}%", (p.get_x() + p.get_width() / 2., h),
                    ha="center", va="bottom", fontsize=9, fontweight="bold", xytext=(0, 3),
                    textcoords="offset points")
plt.legend(title="Strategy")
plt.tight_layout()
a1_plot_path = os.path.join(images_dir, f"{group_name}_a1_fewshot_vs_zeroshot.pdf")
plt.savefig(a1_plot_path, dpi=300, bbox_inches="tight")
plt.show()
print(f"[*] Saved [A1] Few-Shot plot to: {a1_plot_path}")


# ==========================================
# [A2] PLOT 11: COHEN'S KAPPA EVOLUTION (LLM Judge improvement)
# ==========================================
print("[*] Generating [A2] Plot 11: Cohen's Kappa Evolution...")
kappa_light_path = os.path.join(results_dir, f"{group_name}_a2_kappa_scores_alt_judge.json")
kappa_heavy_path = os.path.join(results_dir, f"{group_name}_a2_kappa_scores_alt_judge_heavy.json")
kappa_data = []

if os.path.exists(kappa_light_path):
    with open(kappa_light_path, "r", encoding="utf-8") as f:
        data = json.load(f)
        if "Avg_Human_LLMB_Agreement" in data:
            kappa_data.append({"Judge Model": "RewardBert (Encoder)", "Kappa Score": data["Avg_Human_LLMB_Agreement"]})

if os.path.exists(kappa_heavy_path):
    with open(kappa_heavy_path, "r", encoding="utf-8") as f:
        data = json.load(f)
        if "Avg_Human_LLMB_Agreement" in data:
            kappa_data.append({"Judge Model": "Qwen-3B (Heavy Human-Aligned)", "Kappa Score": data["Avg_Human_LLMB_Agreement"]})

if kappa_data:
    df_kappa = pd.DataFrame(kappa_data)
    plt.figure(figsize=(8, 5))
    ax = sns.barplot(
        x="Judge Model",
        y="Kappa Score",
        data=df_kappa,
        palette="viridis",
        hue="Judge Model",
        legend=False
    )
    ax.set_title("[A2] Improvement of Human-LLM Agreement (Cohen's Kappa)", fontweight="bold")
    ax.set_ylabel("Kappa Score")
    ax.set_ylim(0, 1.0)

    for i, v in enumerate(df_kappa["Kappa Score"]):
        ax.text(i, v + 0.02, f"{v:.4f}", ha="center", fontweight="bold", fontsize=12)

    plt.tight_layout()
    kappa_plot_path = os.path.join(images_dir, f"{group_name}_kappa_evolution.pdf")
    plt.savefig(kappa_plot_path, dpi=300)
    plt.show()
    print(f"[*] Saved [A2] Kappa Evolution plot to: {kappa_plot_path}")
else:
    print("[!] No kappa data found for [A2] evolution plot.")


# ==========================================
# [A2] PLOT 12: FAITHFULNESS DISTRIBUTION (Pie Chart)
# ==========================================
csv_faith_path = os.path.join(results_dir, f"{group_name}_human_annotation_samples_final_a2.csv")
if os.path.exists(csv_faith_path):
    df_faith = pd.read_csv(csv_faith_path)
    if "llm_faithfulness_score" in df_faith.columns:
        scores = pd.to_numeric(df_faith["llm_faithfulness_score"], errors="coerce")
        faithful_count = (scores == 1).sum()
        hallucinated_count = (scores == 0).sum()
        invalid_count = scores.isna().sum()

        plt.figure(figsize=(7, 7))
        labels = ["Faithful (Supported by Context)", "Hallucinated (External/New Info)", "Invalid judge output"]
        sizes = [faithful_count, hallucinated_count, invalid_count]
        colors = ["#2ECC71", "#E74C3C", "#95A5A6"]
        explode = (0.05, 0, 0)

        plt.pie(sizes, explode=explode, labels=labels, colors=colors,
                autopct="%1.1f%%", shadow=True, startangle=140,
                textprops={"fontsize": 12, "weight": "bold"})

        plt.title("[A2] RAG Faithfulness Distribution (SmolLM2)", fontweight="bold", pad=20)

        plt.tight_layout()
        pie_path = os.path.join(images_dir, f"{group_name}_faithfulness_pie.pdf")
        plt.savefig(pie_path, dpi=300)
        plt.show()
        print(f"[*] Saved [A2] Faithfulness Pie Chart to: {pie_path}")
    else:
        print("[!] llm_faithfulness_score column not found.")
else:
    print(f"[!] Cannot generate [A2] Faithfulness plot: {csv_faith_path} not found.")


# ==========================================
# [A2] PLOT 13: BERTSCORE vs STANDARD METRICS — RANKING CONSISTENCY
# ==========================================
print("[*] Generating [A2] Plot 13: BERTScore vs EM ranking consistency...")
rag_oracle_configs = [c for c in ["Qwen3_RAG", "Qwen3_Oracle", "SmolLM2_RAG", "SmolLM2_Oracle"]
                      if c in b2_results and c in bert_order]
data_consistency = []
for cfg in rag_oracle_configs:
    m = b2_results[cfg]
    data_consistency.append({
        "Config": cfg,
        "EM": m.get("EM", 0.0),
        "METEOR": m.get("METEOR", 0.0),
        "BERTScore_F1": bertscore_results[cfg]["BERTScore_F1"]
    })
if not data_consistency:
    raise RuntimeError("Plot 13: no configurations with both standard metrics and BERTScore available.")
df_consist = pd.DataFrame(data_consistency)
df_melt = df_consist.melt(id_vars="Config", var_name="Metric", value_name="Score")

# Normalise EM and METEOR to 0-100 scale already; BERTScore already in ~85-92 range — rescale for visual comparison
df_melt.loc[df_melt["Metric"] == "BERTScore_F1", "Score"] = (
    df_melt.loc[df_melt["Metric"] == "BERTScore_F1", "Score"] - 80
)

plt.figure(figsize=(10, 5))
ax = sns.barplot(x="Config", y="Score", hue="Metric", data=df_melt, palette="Set3")
ax.set_title("[A2] Metric Comparison: EM / METEOR / BERTScore (RAG & Oracle Configs)\n(BERTScore shown as offset from 80%)", fontweight="bold")
ax.set_ylabel("Score")
ax.set_xlabel("")
plt.xticks(rotation=20, ha="right")
plt.legend(title="Metric")
plt.tight_layout()
consist_path = os.path.join(images_dir, f"{group_name}_a2_metric_consistency.pdf")
plt.savefig(consist_path, dpi=300, bbox_inches="tight")
plt.show()
print(f"[*] Saved [A2] Metric Consistency plot to: {consist_path}")


# ==========================================
# [A3] PLOT 14: WIKIDATA KNOWLEDGE GRAPH IMPACT
# ==========================================
print("[*] Generating [A3] Plot 14: Wikidata Impact...")
a3_required = ["SmolLM2_RAG", "SmolLM2_Wikidata"]
a3_available = [c for c in a3_required if c in b2_results and c in bert_order]
if a3_available != a3_required:
    print(f"[!] Plot 14: missing real results for {set(a3_required) - set(a3_available)} — plot may be partial.")
metrics_a3_data = []
for config in a3_available:
    metrics = b2_results[config]
    metrics_a3_data.append({"Config": config, "Metric": "EM", "Score": metrics.get("EM", 0.0)})
    metrics_a3_data.append({"Config": config, "Metric": "subEM", "Score": metrics.get("subEM", 0.0)})
    metrics_a3_data.append({"Config": config, "Metric": "METEOR", "Score": metrics.get("METEOR", 0.0)})
    metrics_a3_data.append({"Config": config, "Metric": "BERTScore_F1", "Score": bertscore_results[config]["BERTScore_F1"] - 80})

if not metrics_a3_data:
    raise RuntimeError("Plot 14: no A3 metrics available — run the A3 cells first.")
df_a3 = pd.DataFrame(metrics_a3_data)
df_a3["Config"] = df_a3["Config"].replace({
    "SmolLM2_RAG": "Standard RAG\n(Wikipedia only)",
    "SmolLM2_Wikidata": "Enriched RAG\n(Wikipedia + Wikidata)"
})

plt.figure(figsize=(10, 6))
ax = sns.barplot(
    x="Metric",
    y="Score",
    hue="Config",
    data=df_a3,
    palette="Set2"
)
ax.set_title("[A3] Standard RAG vs Knowledge Graph Augmented RAG\n(BERTScore shown as offset from 80%)", fontweight="bold", pad=15)
ax.set_ylabel("Score (%)")
ax.set_xlabel("")

for p in ax.patches:
    height = p.get_height()
    if not np.isnan(height) and height > 0:
        ax.annotate(f"{height:.2f}",
                    (p.get_x() + p.get_width() / 2., height),
                    ha="center", va="bottom", fontsize=10, fontweight="bold", xytext=(0, 5),
                    textcoords="offset points")

plt.legend(title="Context Source", loc="upper left")
ax.set_ylim(0, df_a3["Score"].max() * 1.15)
plt.tight_layout()

a3_plot_path = os.path.join(images_dir, f"{group_name}_wikidata_impact.pdf")
plt.savefig(a3_plot_path, dpi=300, bbox_inches="tight")
plt.show()
print(f"[*] Saved [A3] Wikidata Impact plot to: {a3_plot_path}")


# ==========================================
# [A3] PLOT 14b: WIKIDATA IMPACT ON THE INJECTED SUBSET ONLY
# ==========================================
# The full-set Plot 14 dilutes the KG effect: ~95% of test queries receive no
# facts (Enriched == Standard there by construction), so any real gain averages
# out to ~0. This plot isolates the queries that actually received Wikidata facts.
print("[*] Generating [A3] Plot 14b: Wikidata impact on injected subset only...")
a3_subset_path = os.path.join(results_dir, f"{group_name}_a3_wikidata_subset.json")
if os.path.exists(a3_subset_path):
    try:
        with open(a3_subset_path, "r", encoding="utf-8") as f:
            a3_subset = json.load(f)
    except Exception as e:
        print(f"[!] Plot 14b: could not read {a3_subset_path}: {e}")
        a3_subset = {}

    n_inj = a3_subset.get("n_injected", 0)
    std = a3_subset.get("standard", {})
    enr = a3_subset.get("enriched", {})

    rows_sub = []
    for metric in ["EM", "subEM", "METEOR"]:
        if metric in std:
            rows_sub.append({"Context Source": "Standard RAG\n(Wikipedia only)",
                             "Metric": metric, "Score": std[metric]})
        if metric in enr:
            rows_sub.append({"Context Source": "Enriched RAG\n(Wikipedia + Wikidata)",
                             "Metric": metric, "Score": enr[metric]})

    if rows_sub and n_inj > 0:
        df_sub = pd.DataFrame(rows_sub)
        plt.figure(figsize=(10, 5.5))
        ax = sns.barplot(x="Metric", y="Score", hue="Context Source", data=df_sub, palette="Set2")
        ax.set_title(
            f"[A3] Knowledge Graph Impact on Injected Subset Only (N={n_inj} queries)\n"
            "Fair isolation: queries receiving no Wikidata facts are excluded",
            fontweight="bold", pad=12)
        ax.set_ylabel("Score (%)")
        ax.set_xlabel("")
        for p in ax.patches:
            h = p.get_height()
            if not np.isnan(h) and h > 0:
                ax.annotate(f"{h:.2f}", (p.get_x() + p.get_width() / 2., h),
                            ha="center", va="bottom", fontsize=10, fontweight="bold",
                            xytext=(0, 4), textcoords="offset points")
        ax.set_ylim(0, max(1.0, df_sub["Score"].max()) * 1.25)
        # legend moved OUTSIDE the axes (top-right) so it cannot cover any bar label
        ax.legend(title="Context Source", loc="upper left",
                  bbox_to_anchor=(1.02, 1.0), borderaxespad=0.0, frameon=True)
        plt.tight_layout()
        a3_subset_plot_path = os.path.join(images_dir, f"{group_name}_a3_wikidata_subset_impact.pdf")
        plt.savefig(a3_subset_plot_path, dpi=300, bbox_inches="tight")
        plt.show()
        print(f"[*] Saved [A3] Wikidata Subset Impact plot to: {a3_subset_plot_path}")
    else:
        print("[!] Plot 14b skipped: subset JSON present but empty or N=0.")
else:
    print(f"[!] Plot 14b skipped: {a3_subset_path} not found "
          "(run the updated A3 evaluation cell first).")



# ==========================================
# [A4] CINECA FINE-TUNING RESULTS (Qwen3-1.7B, LoRA)
# ==========================================

def _load_a4_cineca(filename):
    """Robustly locate a CINECA A4 result file across the expected dirs."""
    candidates = [
        os.path.join(json_dir, filename),
        os.path.join(results_dir, filename),
        os.path.join(output_dir, "json", filename),
        os.path.join(output_dir, "results", filename),
    ]
    seen = set()
    for path in candidates:
        norm = os.path.normpath(path)
        if norm in seen:
            continue
        seen.add(norm)
        if os.path.exists(norm):
            try:
                with open(norm, "r", encoding="utf-8") as f:
                    return json.load(f), norm
            except Exception as e:
                print(f"[!] A4: failed to read {norm}: {e}")
    return None, None

a4_base, a4_base_path = _load_a4_cineca("qwen3_1_7b_prefinetune_test.json")
a4_ft, a4_ft_path = _load_a4_cineca("qwen3_1_7b_finetuned_test.json")

# Ordered dict: base first, fine-tuned second (consistent bar ordering).
a4_cineca = {}
if a4_base is not None:
    a4_cineca["Qwen3-1.7B Base"] = a4_base
    print(f"[*] A4: loaded pre-finetune metrics from {a4_base_path}")
else:
    print("[!] A4: 'qwen3_1_7b_prefinetune_test.json' not found in output/json or output/results — base bars skipped.")
if a4_ft is not None:
    a4_cineca["Qwen3-1.7B Fine-Tuned (LoRA)"] = a4_ft
    print(f"[*] A4: loaded fine-tuned metrics from {a4_ft_path}")
else:
    print("[!] A4: 'qwen3_1_7b_finetuned_test.json' not found in output/json or output/results — fine-tuned bars skipped.")

EM_METRICS = ["EM", "subEM", "METEOR"]
BS_METRICS = [("BERTScore_Precision", "Precision"), ("BERTScore_Recall", "Recall"), ("BERTScore_F1", "F1")]


# ==========================================
# [A4] PLOT 15: BASE vs FINE-TUNED (Qwen3-1.7B) — ALL METRICS
# ==========================================
if a4_cineca:
    print("[*] Generating [A4] Plot 15: Qwen3-1.7B Base vs Fine-Tuned...")
    a4_labels = list(a4_cineca.keys())

    em_rows, bs_rows = [], []
    for lbl in a4_labels:
        for met in EM_METRICS:
            if met in a4_cineca[lbl]:
                em_rows.append({"Model": lbl, "Metric": met, "Score": a4_cineca[lbl][met]})
        for key, short in BS_METRICS:
            if key in a4_cineca[lbl]:
                bs_rows.append({"Model": lbl, "Metric": short, "Score": a4_cineca[lbl][key]})

    fig, axes = plt.subplots(1, 2, figsize=(15, 5))

    if em_rows:
        df_em = pd.DataFrame(em_rows)
        sns.barplot(data=df_em, x="Metric", y="Score", hue="Model", palette="flare", ax=axes[0])
        axes[0].set_title("[A4] Lexical & METEOR: Base vs Fine-Tuned", fontweight="bold")
        axes[0].set_ylabel("Score (%)")
        axes[0].set_xlabel("")
        axes[0].legend(title="", loc="upper left", fontsize=9)
        for p in axes[0].patches:
            h = p.get_height()
            if not np.isnan(h) and h > 0.5:
                axes[0].annotate(f"{h:.1f}", (p.get_x() + p.get_width() / 2., h),
                                 ha="center", va="bottom", fontsize=8, fontweight="bold",
                                 xytext=(0, 3), textcoords="offset points")
    else:
        axes[0].set_visible(False)

    if bs_rows:
        df_bs = pd.DataFrame(bs_rows)
        sns.barplot(data=df_bs, x="Metric", y="Score", hue="Model", palette="crest", ax=axes[1])
        axes[1].set_title("[A4] BERTScore: Base vs Fine-Tuned", fontweight="bold")
        axes[1].set_ylabel("Score (%)")
        axes[1].set_xlabel("")
        lo = max(0.0, min(r["Score"] for r in bs_rows) - 2.0)
        hi = min(100.0, max(r["Score"] for r in bs_rows) + 2.0)
        axes[1].set_ylim(lo, hi)
        axes[1].legend(title="", loc="upper left", fontsize=9)
        for p in axes[1].patches:
            h = p.get_height()
            if not np.isnan(h) and h > 0:
                axes[1].annotate(f"{h:.2f}", (p.get_x() + p.get_width() / 2., h),
                                 ha="center", va="bottom", fontsize=8, fontweight="bold",
                                 xytext=(0, 3), textcoords="offset points")
    else:
        axes[1].set_visible(False)

    plt.suptitle("[A4] Effect of LoRA Fine-Tuning on Qwen3-1.7B (Test Set)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    a4_plot_path = os.path.join(images_dir, f"{group_name}_a4_finetuned_vs_base.pdf")
    plt.savefig(a4_plot_path, dpi=300, bbox_inches="tight")
    plt.show()
    print(f"[*] Saved [A4] Base vs Fine-Tuned plot to: {a4_plot_path}")

    # Quantified fine-tuning effect (printed table, no fabricated values).
    if a4_ft is not None and a4_base is not None:
        print("\n=== [A4] FINE-TUNING DELTA (Fine-Tuned - Base) ===")
        for met in ["EM", "subEM", "METEOR", "BERTScore_F1", "BERTScore_Precision", "BERTScore_Recall"]:
            if met in a4_ft and met in a4_base:
                d = a4_ft[met] - a4_base[met]
                print(f"{met:<20s}: {a4_base[met]:6.2f} -> {a4_ft[met]:6.2f}  (delta {d:+.2f})")
        print("==================================================\n")
else:
    print("[!] Skipping all [A4] plots: neither CINECA result file was found.")


# ==========================================
# [A4] PLOT 16: FRONTIER vs PREVIOUS CONFIGS — EM / subEM / METEOR
# ==========================================
if a4_cineca:
    print("[*] Generating [A4] Plot 16: Frontier vs previous configurations (lexical & METEOR)...")
    prev_configs = [c for c in ["Qwen3_RAG", "Qwen3_Oracle", "SmolLM2_RAG",
                                 "SmolLM2_Oracle", "SmolLM2_FewShot", "SmolLM2_Wikidata"]
                    if c in b2_results]
    data_frontier = []
    for cfg in prev_configs:
        m = b2_results[cfg]
        for metric in EM_METRICS:
            data_frontier.append({"Config": cfg.replace("_", "\n"), "Metric": metric,
                                  "Score": m.get(metric, 0.0)})
    for lbl in a4_cineca:
        short = "Qwen3-1.7B\nBase" if "Base" in lbl else "Qwen3-1.7B\nFine-Tuned"
        for metric in EM_METRICS:
            if metric in a4_cineca[lbl]:
                data_frontier.append({"Config": short, "Metric": metric,
                                      "Score": a4_cineca[lbl][metric]})

    if data_frontier:
        df_fr = pd.DataFrame(data_frontier)
        plt.figure(figsize=(13, 5.5))
        ax = sns.barplot(data=df_fr, x="Config", y="Score", hue="Metric", palette="rocket")
        ax.set_title("[A4] Fine-Tuned Qwen3-1.7B vs Previous Configurations - Lexical & METEOR",
                     fontweight="bold")
        ax.set_ylabel("Score (%)")
        ax.set_xlabel("")
        plt.xticks(rotation=15, ha="right")
        plt.legend(title="Metric", loc="upper left")
        for p in ax.patches:
            h = p.get_height()
            if not np.isnan(h) and h > 0.5:
                ax.annotate(f"{h:.0f}", (p.get_x() + p.get_width() / 2., h),
                            ha="center", va="bottom", fontsize=7, fontweight="bold",
                            xytext=(0, 2), textcoords="offset points")
        plt.tight_layout()
        frontier_path = os.path.join(images_dir, f"{group_name}_a4_frontier_comparison.pdf")
        plt.savefig(frontier_path, dpi=300, bbox_inches="tight")
        plt.show()
        print(f"[*] Saved [A4] Frontier Comparison plot to: {frontier_path}")
    else:
        print("[!] Plot 16 skipped: no comparison data available.")


# ==========================================
# [A4] PLOT 17: BERTSCORE FRONTIER vs PREVIOUS CONFIGS
# ==========================================
if a4_cineca:
    print("[*] Generating [A4] Plot 17: BERTScore F1 frontier vs previous configurations...")
    bs_frontier = []
    for cfg in [c for c in ["Qwen3_RAG", "Qwen3_Oracle", "SmolLM2_RAG",
                            "SmolLM2_Oracle", "SmolLM2_FewShot", "SmolLM2_Wikidata"]
                if c in bertscore_results and "BERTScore_F1" in bertscore_results[c]]:
        bs_frontier.append({"Config": cfg.replace("_", "\n"),
                            "BERTScore F1": bertscore_results[cfg]["BERTScore_F1"]})
    for lbl in a4_cineca:
        if "BERTScore_F1" in a4_cineca[lbl]:
            short = "Qwen3-1.7B\nBase" if "Base" in lbl else "Qwen3-1.7B\nFine-Tuned"
            bs_frontier.append({"Config": short, "BERTScore F1": a4_cineca[lbl]["BERTScore_F1"]})

    if bs_frontier:
        df_bsf = pd.DataFrame(bs_frontier)
        lo = max(0.0, df_bsf["BERTScore F1"].min() - 2.0)
        hi = min(100.0, df_bsf["BERTScore F1"].max() + 2.0)
        plt.figure(figsize=(11, 5.5))
        ax = sns.barplot(data=df_bsf, x="Config", y="BERTScore F1", hue="Config",
                         palette="crest", legend=False)
        ax.set_title("[A4] BERTScore F1: Fine-Tuned Qwen3-1.7B vs Previous Configurations",
                     fontweight="bold")
        ax.set_ylabel("BERTScore F1 (%)")
        ax.set_xlabel("")
        ax.set_ylim(lo, hi)
        plt.xticks(rotation=15, ha="right")
        for p in ax.patches:
            h = p.get_height()
            if not np.isnan(h) and h > 0:
                ax.annotate(f"{h:.2f}", (p.get_x() + p.get_width() / 2., h),
                            ha="center", va="bottom", fontsize=8, fontweight="bold",
                            xytext=(0, 2), textcoords="offset points")
        plt.tight_layout()
        bsf_path = os.path.join(images_dir, f"{group_name}_a4_bertscore_frontier.pdf")
        plt.savefig(bsf_path, dpi=300, bbox_inches="tight")
        plt.show()
        print(f"[*] Saved [A4] BERTScore Frontier plot to: {bsf_path}")
    else:
        print("[!] Plot 17 skipped: no BERTScore comparison data available.")


print("[*] All visualizations completed!")

# %% [markdown]
# ## A4 Fine-Tuning Plots
# 
# These plots compare the A4 Qwen3-1.7B variants using both automatic QA metrics and RAGAS metrics. Automatic metrics reward exact or lexical overlap with the short gold answer, while RAGAS captures faithfulness, answer relevance, and retrieval-context quality. The trade-off plot highlights when an adapter becomes more conversational/relevant while losing exact-match behavior.
# 

# %%
# =============================================================
# [A4] Fine-tuning comparison plots: automatic metrics + RAGAS
# =============================================================
import os
import json
import tempfile
import numpy as np
import pandas as pd

# Keep Matplotlib/font caches in a writable location when this cell is run
# outside a managed notebook environment.
os.environ.setdefault("MPLCONFIGDIR", os.path.join(tempfile.gettempdir(), "matplotlib_cache"))
os.environ.setdefault("XDG_CACHE_HOME", tempfile.gettempdir())

import matplotlib

# In notebooks, figures are shown inline. In terminal smoke tests, use a
# non-interactive backend so plt.show() cannot block execution.
if "get_ipython" not in globals():
    matplotlib.use("Agg")
import matplotlib.pyplot as plt


def _show_or_close(fig):
    if "get_ipython" in globals():
        plt.show()
    else:
        plt.close(fig)


print("[*] Generating [A4] plots: automatic metrics, RAGAS metrics, and trade-offs...")

# Standalone path resolution, so this cell also works if run by itself.
if 'root_dir' not in globals():
    current_dir = os.getcwd()
    root_dir = os.path.abspath(os.path.join(current_dir, "..")) if os.path.basename(current_dir) == "src" else os.path.abspath(current_dir)
    output_dir = os.path.join(root_dir, "output")
    results_dir = os.path.join(output_dir, "results")
    images_dir = os.path.join(output_dir, "images")
else:
    output_dir = os.path.join(root_dir, "output")
    results_dir = os.path.join(output_dir, "results")
    images_dir = os.path.join(output_dir, "images")

ragas_dir = os.path.join(results_dir, "ragas")
os.makedirs(images_dir, exist_ok=True)
group_name = globals().get("group_name", "Better_Than_C-3PO")

# File names mirror the final A4 runs:
# - PreFineTune: base Qwen3-1.7B RAG before LoRA.
# - Gold Answer: LoRA trained on short gold answers.
# - KD Teacher: LoRA trained only on filtered llama.cpp/MiMo teacher labels.
a4_runs = {
    "PreFineTune": {
        "label": "Pre fine-tune",
        "automatic": os.path.join(results_dir, "qwen3_1_7b_prefinetune_test.json"),
        "ragas": os.path.join(ragas_dir, "qwen17b_prefinetune_test_ragas_results.json"),
    },
    "GoldAnswer": {
        "label": "Gold answer",
        "automatic": os.path.join(results_dir, "qwen3_1_7b_gold-answer_test.json"),
        "ragas": os.path.join(ragas_dir, "qwen17b_ft_gold_answer_test_ragas_results.json"),
    },
    "KDTeacher": {
        "label": "KD teacher",
        "automatic": os.path.join(results_dir, "qwen3_1_7b_qwen3-1.7b-teacher-only_test.json"),
        "ragas": os.path.join(ragas_dir, "qwen17b_ft_teacher_only_test_ragas_results.json"),
    },
}

automatic_metrics = ["EM", "subEM", "METEOR", "BERTScore_F1", "BERTScore_Precision", "BERTScore_Recall"]
ragas_metrics = ["faithfulness", "answer_relevancy", "context_precision", "context_recall"]


def _load_json(path):
    if not os.path.exists(path):
        print(f"[!] Missing file, skipping: {path}")
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _ragas_means(path):
    rows = _load_json(path)
    if rows is None:
        return {}, {}
    if isinstance(rows, dict):
        means = {
            metric: float(rows.get(metric, np.nan)) * 100
            for metric in ragas_metrics
        }
        counts = {
            f"{metric}_valid": int(not np.isnan(means[metric]))
            for metric in ragas_metrics
        }
        counts.update({
            f"{metric}_nan": int(np.isnan(means[metric]))
            for metric in ragas_metrics
        })
        return means, counts
    df = pd.DataFrame(rows)
    means, counts = {}, {}
    for metric in ragas_metrics:
        values = pd.to_numeric(df.get(metric, pd.Series(dtype=float)), errors="coerce")
        means[metric] = float(values.mean() * 100) if values.notna().any() else np.nan
        counts[f"{metric}_valid"] = int(values.notna().sum())
        counts[f"{metric}_nan"] = int(values.isna().sum())
    return means, counts

summary_rows = []
ragas_count_rows = []
for run_key, cfg in a4_runs.items():
    auto = _load_json(cfg["automatic"])
    if auto is None:
        continue
    ragas_means, ragas_counts = _ragas_means(cfg["ragas"])
    row = {"run": run_key, "label": cfg["label"]}
    for metric in automatic_metrics:
        row[metric] = float(auto.get(metric, np.nan))
    for metric in ragas_metrics:
        row[metric] = ragas_means.get(metric, np.nan)
    summary_rows.append(row)
    ragas_count_rows.append({"run": run_key, "label": cfg["label"], **ragas_counts})

a4_summary_df = pd.DataFrame(summary_rows)
a4_ragas_counts_df = pd.DataFrame(ragas_count_rows)
if a4_summary_df.empty:
    raise FileNotFoundError("No A4 metric files were found. Run A4 compare/RAGAS first or copy the result JSON files into output/results.")

# Composite scores are only for visualization of trade-offs, not official metrics.
a4_summary_df["Automatic overlap score"] = a4_summary_df[["subEM", "METEOR", "BERTScore_F1"]].mean(axis=1)
a4_summary_df["RAGAS answer score"] = a4_summary_df[["faithfulness", "answer_relevancy"]].mean(axis=1)
a4_summary_df["RAGAS context score"] = a4_summary_df[["context_precision", "context_recall"]].mean(axis=1)
a4_summary_df["Faithful relevance trade-off"] = a4_summary_df["RAGAS answer score"] - a4_summary_df["Automatic overlap score"]

summary_csv_path = os.path.join(results_dir, "a4_combined_automatic_ragas_metrics.csv")
a4_summary_df.to_csv(summary_csv_path, index=False)
print(f"[*] Saved A4 combined metrics table: {summary_csv_path}")

try:
    display(a4_summary_df.round(2))
except NameError:
    print(a4_summary_df.round(2).to_string(index=False))

colors = {
    "Pre fine-tune": "#4C78A8",
    "Gold answer": "#59A14F",
    "KD teacher": "#B07AA1",
}


def _save_a4_figure(fig, pdf_path):
    """Save an A4 plot as a report-ready vector PDF."""
    fig.savefig(pdf_path, bbox_inches="tight")
    print(f"[*] Saved: {pdf_path}")
    return pdf_path

# -------------------------------------------------------------
# Plot 1: all automatic + RAGAS metrics in one heatmap.
# -------------------------------------------------------------
heatmap_metrics = automatic_metrics + ragas_metrics
heatmap_df = a4_summary_df.set_index("label")[heatmap_metrics]
fig, ax = plt.subplots(figsize=(13.5, 4.8))
im = ax.imshow(heatmap_df.values, aspect="auto", cmap="viridis", vmin=0, vmax=100)
ax.set_title("A4: Automatic Metrics and RAGAS Metrics")
ax.set_xlabel("Metric")
ax.set_ylabel("Run")
ax.set_xticks(np.arange(len(heatmap_metrics)))
ax.set_xticklabels(heatmap_metrics, rotation=35, ha="right")
ax.set_yticks(np.arange(len(heatmap_df.index)))
ax.set_yticklabels(heatmap_df.index)
for i in range(heatmap_df.shape[0]):
    for j in range(heatmap_df.shape[1]):
        val = heatmap_df.iloc[i, j]
        text_color = "white" if val < 55 else "black"
        ax.text(j, i, f"{val:.1f}", ha="center", va="center", fontsize=8, color=text_color)
cbar = fig.colorbar(im, ax=ax)
cbar.set_label("score (%)")
fig.tight_layout()
heatmap_path = os.path.join(images_dir, f"{group_name}_a4_auto_ragas_metrics_heatmap.pdf")
_save_a4_figure(fig, heatmap_path)
_show_or_close(fig)

# -------------------------------------------------------------
# Plot 2: grouped bars, split by metric family for readability.
# -------------------------------------------------------------
def grouped_bar(ax, data, metrics, title, show_legend=False):
    labels = data["label"].tolist()
    x = np.arange(len(metrics))
    width = 0.18
    offsets = np.linspace(-width * 1.5, width * 1.5, len(labels))
    for offset, (_, row) in zip(offsets, data.iterrows()):
        vals = [row[m] for m in metrics]
        ax.bar(x + offset, vals, width, label=row["label"], color=colors.get(row["label"], None))
    ax.set_title(title)
    ax.set_xticks(x)
    ax.set_xticklabels(metrics, rotation=25, ha="right")
    ax.set_ylim(0, 100)
    ax.grid(axis="y", alpha=0.25)
    if show_legend:
        ax.legend(title="Run", bbox_to_anchor=(1.02, 1), loc="upper left")

fig, axes = plt.subplots(1, 2, figsize=(15, 4.8), sharey=True)
grouped_bar(axes[0], a4_summary_df, ["EM", "subEM", "METEOR", "BERTScore_F1"], "Automatic QA Metrics")
axes[0].set_ylabel("score (%)")
grouped_bar(axes[1], a4_summary_df, ragas_metrics, "RAGAS Metrics", show_legend=True)
fig.tight_layout()
bars_path = os.path.join(images_dir, f"{group_name}_a4_auto_vs_ragas_grouped_bars.pdf")
_save_a4_figure(fig, bars_path)
_show_or_close(fig)

# -------------------------------------------------------------
# Plot 3: trade-off view. X = overlap with gold answer, Y = RAGAS answer quality.
# Bubble size shows faithfulness; color identifies the training recipe.
# -------------------------------------------------------------
fig, ax = plt.subplots(figsize=(7.8, 5.8))
for _, row in a4_summary_df.iterrows():
    size = 80 + 4.5 * row["faithfulness"] if not np.isnan(row["faithfulness"]) else 180
    ax.scatter(
        row["Automatic overlap score"],
        row["RAGAS answer score"],
        s=size,
        color=colors.get(row["label"], "gray"),
        edgecolor="black",
        linewidth=0.8,
        label=row["label"],
        alpha=0.9,
    )
    ax.text(row["Automatic overlap score"] + 0.4, row["RAGAS answer score"] + 0.4, row["label"], fontsize=9)
min_axis = min(a4_summary_df["Automatic overlap score"].min(), a4_summary_df["RAGAS answer score"].min()) - 5
max_axis = max(a4_summary_df["Automatic overlap score"].max(), a4_summary_df["RAGAS answer score"].max()) + 8
ax.plot([min_axis, max_axis], [min_axis, max_axis], linestyle="--", color="gray", linewidth=1, alpha=0.7)
ax.set_title("A4 Trade-off: Gold-Answer Overlap vs RAGAS Answer Quality")
ax.set_xlabel("Automatic overlap score = mean(subEM, METEOR, BERTScore F1) [%]")
ax.set_ylabel("RAGAS answer score = mean(faithfulness, answer relevancy) [%]")
ax.set_xlim(max(0, a4_summary_df["Automatic overlap score"].min() - 5), min(100, a4_summary_df["Automatic overlap score"].max() + 8))
ax.set_ylim(max(0, a4_summary_df["RAGAS answer score"].min() - 5), min(100, a4_summary_df["RAGAS answer score"].max() + 8))
ax.grid(alpha=0.25)
handles, labels = ax.get_legend_handles_labels()
by_label = dict(zip(labels, handles))
ax.legend(by_label.values(), by_label.keys(), title="Run", bbox_to_anchor=(1.02, 1), loc="upper left")
fig.tight_layout()
tradeoff_path = os.path.join(images_dir, f"{group_name}_a4_overlap_vs_ragas_tradeoff.pdf")
_save_a4_figure(fig, tradeoff_path)
_show_or_close(fig)

# -------------------------------------------------------------
# Plot 4: deltas against pre-fine-tune, to make the trade-off explicit.
# -------------------------------------------------------------
base = a4_summary_df[a4_summary_df["run"] == "PreFineTune"]
if not base.empty:
    base_row = base.iloc[0]
    delta_df = a4_summary_df[a4_summary_df["run"] != "PreFineTune"].copy()
    delta_metrics = ["EM", "subEM", "METEOR", "BERTScore_F1", "faithfulness", "answer_relevancy"]
    for metric in delta_metrics:
        delta_df[metric] = delta_df[metric] - base_row[metric]

    labels = delta_df["label"].tolist()
    x = np.arange(len(delta_metrics))
    width = 0.24
    offsets = np.linspace(-width, width, len(labels))
    fig, ax = plt.subplots(figsize=(12.5, 4.8))
    for offset, (_, row) in zip(offsets, delta_df.iterrows()):
        ax.bar(x + offset, [row[m] for m in delta_metrics], width, label=row["label"], color=colors.get(row["label"], None))
    ax.axhline(0, color="black", linewidth=1)
    ax.set_title("A4 Delta vs Pre Fine-Tune")
    ax.set_xticks(x)
    ax.set_xticklabels(delta_metrics, rotation=25, ha="right")
    ax.set_ylabel("delta (percentage points)")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(title="Run", bbox_to_anchor=(1.02, 1), loc="upper left")
    fig.tight_layout()
    delta_path = os.path.join(images_dir, f"{group_name}_a4_delta_vs_prefinetune.pdf")
    _save_a4_figure(fig, delta_path)
    _show_or_close(fig)

print("[*] A4 plots complete.")


# %% [markdown]
# # Additional

# %%
# =============================================================
# GLOBAL TIMER STOP
# =============================================================

PIPELINE_END_TIME = time.time()
total_time_seconds = PIPELINE_END_TIME - PIPELINE_START_TIME

hours = int(total_time_seconds // 3600)
minutes = int((total_time_seconds % 3600) // 60)
seconds = total_time_seconds % 60

print(f"\n=============================================================")
print(f"[*] FULL PIPELINE EXECUTION COMPLETED")
print(f"[*] Total Execution Time: {hours:02d}h {minutes:02d}m {seconds:05.2f}s")
print(f"=============================================================\n")

# %% [markdown]
# # [B4] Submission Validator

# %%
import os, json, glob

# locate the json output dir
_dirs = []
if 'json_dir' in globals(): _dirs.append(json_dir)
if 'output_dir' in globals(): _dirs.append(os.path.join(output_dir, "json"))
_dirs.append(os.path.join("output", "json"))
JSON_DIR = next((d for d in _dirs if os.path.isdir(d)), None)
assert JSON_DIR, f"json output dir not found. Tried: {_dirs}"
GROUP = group_name if 'group_name' in globals() else "Better_Than_C-3PO"

EXPECT_ROWS = {"all-test": 2000, "blind": 1322, "judge-subset": 200}
PRED_FIELDS = {"query_id", "retrieved_chunks", "augmented_prompt", "generated_answer"}
JUDGE_FIELDS = PRED_FIELDS | {"llm_judge_a", "annotator_1", "annotator_2"}

def classify(fname):
    if "wikidata-info" in fname: return "info"          # not a prediction file
    if "judge-subset" in fname:  return "judge-subset"
    if "all-test" in fname:      return "all-test"
    if "-blind-" in fname or fname.split(GROUP+"-")[-1].startswith("blind"): return "blind"
    return "other"

files = sorted(glob.glob(os.path.join(JSON_DIR, f"{GROUP}*")))
print(f"[*] Scanning {JSON_DIR}  ({len(files)} files matching '{GROUP}*')\n")

rows = []          # (filename, status, detail)
stems = {}         # stem-without-ext -> [filenames]  (collision detection)

for path in files:
    fname = os.path.basename(path)
    kind = classify(fname)
    stem = os.path.splitext(fname)[0]
    stems.setdefault(stem, []).append(fname)

    problems = []
    # extension
    if not fname.endswith(".jsonl"):
        problems.append(f"EXT (not .jsonl: '{os.path.splitext(fname)[1]}')")
    if kind == "info":
        rows.append((fname, "SKIP", "wikidata-info (not a prediction file)")); continue

    # parse + checks
    try:
        seen, dup, n, bad_json, missing = set(), 0, 0, 0, set()
        req = JUDGE_FIELDS if kind == "judge-subset" else PRED_FIELDS
        unfilled_annot = 0
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line: continue
                n += 1
                try:
                    obj = json.loads(line)
                except Exception:
                    bad_json += 1; continue
                missing |= (req - set(obj.keys()))
                qid = obj.get("query_id")
                if qid in seen: dup += 1
                seen.add(qid)
                if kind == "judge-subset":
                    if obj.get("annotator_1") in ("", None) or obj.get("annotator_2") in ("", None):
                        unfilled_annot += 1
        if bad_json: problems.append(f"{bad_json} unparsable lines")
        if missing:  problems.append(f"missing fields {sorted(missing)}")
        if dup:      problems.append(f"{dup} duplicate query_id")
        exp = EXPECT_ROWS.get(kind)
        if exp and n != exp: problems.append(f"rows={n} (expected {exp})")
        if kind == "judge-subset" and unfilled_annot:
            problems.append(f"{unfilled_annot} rows w/ empty annotator")
    except Exception as e:
        problems.append(f"READ ERROR {e}")

    rows.append((fname, "FAIL" if problems else "PASS", "; ".join(problems) or f"{n} rows OK"))

# report
print(f"{'STATUS':6} | FILE")
print("-"*90)
for fname, status, detail in rows:
    mark = {"PASS": "[OK]  ", "FAIL": "[FAIL]", "SKIP": "[skip]"}[status]
    print(f"{mark} | {fname}")
    print(f"        {detail}")

# naming-collision detection (same stem, e.g. .json AND .jsonl, or two models same name)
print("\n=== NAMING COLLISIONS ===")
by_noext = {}
for path in files:
    base = os.path.basename(path)
    by_noext.setdefault(os.path.splitext(base)[0], set()).add(base)
hit = {s: v for s, v in by_noext.items() if len(v) > 1}
if hit:
    for s, v in hit.items():
        print(f"  [!!] '{s}' has multiple files: {sorted(v)}  -> rename so each model is distinct")
else:
    print("  none detected by stem.")
print("\n  Reminder: A4 fine-tuned blind output must NOT reuse 'blind-qwen-rag'")
print("  (that is the 0.6B B1 file). Use e.g. 'blind-qwen3-1.7b-finetuned-rag.jsonl'.")

n_fail = sum(1 for _,s,_ in rows if s == "FAIL")
print(f"\n[*] DONE: {n_fail} file(s) need fixing." if n_fail else "\n[*] DONE: all prediction files valid.")

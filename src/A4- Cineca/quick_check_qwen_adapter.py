import argparse
import importlib.util
import os
import random
import re
import threading

import torch
from datasets import load_from_disk
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, TextIteratorStreamer


MODEL_NAME = "Qwen/Qwen3-1.7B"
NO_ANSWER_TARGET = "Not present in the provided documents."


def select_device(requested_device):
    if requested_device != "auto":
        return requested_device
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def apply_chat_template(tokenizer, messages, *, add_generation_prompt, enable_thinking=False):
    try:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
            enable_thinking=enable_thinking,
        )
    except TypeError:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
        )


def build_rag_prompt(query, chunks):
    chunks = list(chunks[:3]) + [""] * (3 - len(chunks))
    return """You are a precise question answering assistant. Read the information below and answer the question with a very short phrase, name, date, or number. Do not write full sentences. Do not repeat the question. Provide only the direct answer. If the answer is not present in the information, reply exactly: {no_answer_target}

Information:
1. {chunks[0]}
2. {chunks[1]}
3. {chunks[2]}

Question: {query}
Answer:""".format(chunks=chunks, query=query, no_answer_target=NO_ANSWER_TARGET)


def split_thinking_and_answer(text):
    text = str(text).strip()
    thinking = ""
    answer = text

    closed_think = re.search(r"<think>(.*?)</think>", text, flags=re.DOTALL | re.IGNORECASE)
    if closed_think:
        thinking = closed_think.group(1).strip()
        answer = (text[:closed_think.start()] + text[closed_think.end():]).strip()
    elif re.search(r"<think>", text, flags=re.IGNORECASE):
        parts = re.split(r"<think>", text, maxsplit=1, flags=re.IGNORECASE)
        thinking = parts[-1].strip()
        answer = ""

    answer = re.sub(r"</?think>", "", answer, flags=re.IGNORECASE).strip()
    if answer.lower().startswith("assistant"):
        answer = answer[len("assistant") :].strip()
    if thinking.lower().startswith("assistant"):
        thinking = thinking[len("assistant") :].strip()
    return thinking, answer


def get_ground_truth_string(row):
    short_answer = row.get("short_answer")
    if isinstance(short_answer, list):
        return short_answer[0] if short_answer else row.get("answer", "")
    return short_answer or row.get("answer", "")


def load_model(adapter_path, device, quantization):
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, padding_side="left")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    if quantization and device != "cuda":
        raise SystemExit(
            f"{quantization} quantization uses bitsandbytes and requires CUDA. "
            "It is not supported on MPS/Mac in this Transformers path."
        )
    if quantization and importlib.util.find_spec("bitsandbytes") is None:
        raise SystemExit(
            "bitsandbytes is not installed. Install it on a CUDA machine with:\n"
            "  pip install bitsandbytes"
        )

    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    model_kwargs = {
        "torch_dtype": dtype,
        "attn_implementation": "sdpa",
    }
    if device == "cuda":
        model_kwargs["device_map"] = "auto"
    if quantization == "8bit":
        model_kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
    elif quantization == "4bit":
        model_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
        )

    base_model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, **model_kwargs)
    model = PeftModel.from_pretrained(base_model, adapter_path)
    if device in {"mps", "cpu"}:
        model.to(device)
    model.eval()
    return model, tokenizer


def generate_answer(
    model,
    tokenizer,
    query,
    chunks,
    max_new_tokens,
    do_sample=False,
    temperature=0.7,
    top_p=0.8,
    top_k=20,
    min_p=0.0,
    enable_thinking=False,
    return_parts=False,
):
    prompt = build_rag_prompt(query, chunks)
    chat_prompt = apply_chat_template(
        tokenizer,
        [{"role": "user", "content": prompt}],
        add_generation_prompt=True,
        enable_thinking=enable_thinking,
    )
    inputs = tokenizer([chat_prompt], return_tensors="pt", padding=True).to(model.device)
    generation_kwargs = {
        "max_new_tokens": max_new_tokens,
        "do_sample": do_sample,
    }
    if do_sample:
        generation_kwargs.update(
            {
                "temperature": temperature,
                "top_p": top_p,
                "top_k": top_k,
                "min_p": min_p,
            }
        )
    with torch.inference_mode():
        outputs = model.generate(**inputs, **generation_kwargs)
    generated_tokens = outputs[0][len(inputs.input_ids[0]) :]
    raw_answer = tokenizer.decode(generated_tokens, skip_special_tokens=True).strip()
    thinking, answer = split_thinking_and_answer(raw_answer)
    if return_parts:
        return {
            "answer": answer,
            "thinking": thinking,
            "raw_answer": raw_answer,
            "prompt": prompt,
        }
    return answer, prompt


def stream_generate_answer(
    model,
    tokenizer,
    query,
    chunks,
    max_new_tokens,
    do_sample=False,
    temperature=0.7,
    top_p=0.8,
    top_k=20,
    min_p=0.0,
    enable_thinking=False,
):
    prompt = build_rag_prompt(query, chunks)
    chat_prompt = apply_chat_template(
        tokenizer,
        [{"role": "user", "content": prompt}],
        add_generation_prompt=True,
        enable_thinking=enable_thinking,
    )
    inputs = tokenizer([chat_prompt], return_tensors="pt", padding=True).to(model.device)
    streamer = TextIteratorStreamer(
        tokenizer,
        skip_prompt=True,
        skip_special_tokens=True,
    )
    generation_kwargs = {
        **inputs,
        "streamer": streamer,
        "max_new_tokens": max_new_tokens,
        "do_sample": do_sample,
    }
    if do_sample:
        generation_kwargs.update(
            {
                "temperature": temperature,
                "top_p": top_p,
                "top_k": top_k,
                "min_p": min_p,
            }
        )

    errors = []

    def run_generation():
        try:
            with torch.inference_mode():
                model.generate(**generation_kwargs)
        except Exception as exc:
            errors.append(exc)

    thread = threading.Thread(target=run_generation, daemon=True)
    thread.start()

    pieces = []
    for piece in streamer:
        pieces.append(piece)
        yield {"type": "token", "text": piece}

    thread.join()
    if errors:
        raise errors[0]

    raw_answer = "".join(pieces).strip()
    thinking, answer = split_thinking_and_answer(raw_answer)
    yield {
        "type": "final",
        "answer": answer,
        "thinking": thinking,
        "raw_answer": raw_answer,
        "prompt": prompt,
    }


def find_row(dataset, query_id):
    for split_name in dataset.keys():
        for row in dataset[split_name]:
            if str(row["query_id"]) == str(query_id):
                return split_name, row
    raise SystemExit(f"query_id not found: {query_id}")


def row_chunks(row, use_gold):
    candidates = list(row["candidate_chunks"])
    if use_gold:
        gold_idx = row.get("answer_pos")
        chunks = [row["answer"]]
        for idx, chunk in enumerate(candidates):
            if idx != gold_idx and chunk != row["answer"]:
                chunks.append(chunk)
            if len(chunks) == 3:
                break
        return chunks
    return candidates[:3]


def main():
    parser = argparse.ArgumentParser(description="Quickly inspect Qwen3 LoRA RAG answers.")
    parser.add_argument("--adapter", default="output/models/qwen3-1.7b-rag-lora")
    parser.add_argument("--dataset", default="data/hw2_dataset")
    parser.add_argument("--split", default="test", choices=["train", "dev", "test", "blind"])
    parser.add_argument("--query-id")
    parser.add_argument("--query")
    parser.add_argument("--chunk", action="append", default=[], help="Context chunk. Pass up to 3 times.")
    parser.add_argument("--random", action="store_true", help="Use a random row from --split.")
    parser.add_argument("--index", type=int, help="Use row index from --split.")
    parser.add_argument("--gold", action="store_true", help="Use gold chunk first for dataset rows.")
    parser.add_argument("--max-new-tokens", type=int, default=50)
    parser.add_argument("--sample", action="store_true")
    parser.add_argument("--temperature", type=float)
    parser.add_argument("--top-p", type=float)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--min-p", type=float, default=0.0)
    parser.add_argument("--thinking", action="store_true")
    parser.add_argument("--show-prompt", action="store_true")
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "cpu"])
    quant_group = parser.add_mutually_exclusive_group()
    quant_group.add_argument("--load-in-8bit", action="store_true")
    quant_group.add_argument("--load-in-4bit", action="store_true")
    args = parser.parse_args()

    root_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    adapter_path = args.adapter if os.path.isabs(args.adapter) else os.path.join(root_dir, args.adapter)
    dataset_path = args.dataset if os.path.isabs(args.dataset) else os.path.join(root_dir, args.dataset)

    if not os.path.exists(os.path.join(adapter_path, "adapter_config.json")):
        raise SystemExit(f"Adapter not found: {adapter_path}")

    row = None
    split_name = args.split
    if args.query:
        query = args.query
        chunks = args.chunk[:3]
        if not chunks:
            raise SystemExit("For --query, pass context with --chunk at least once.")
    else:
        dataset = load_from_disk(dataset_path)
        if args.query_id:
            split_name, row = find_row(dataset, args.query_id)
        elif args.index is not None:
            row = dataset[args.split][args.index]
        else:
            row = random.choice(list(dataset[args.split]))

        query = row["query"]
        chunks = row_chunks(row, args.gold)

    device = select_device(args.device)
    quantization = "4bit" if args.load_in_4bit else "8bit" if args.load_in_8bit else None
    print(f"[*] Loading model + adapter: {adapter_path}")
    print(
        f"[*] Device: {device} "
        f"(cuda={torch.cuda.is_available()}, mps={torch.backends.mps.is_available()})"
    )
    print(f"[*] Quantization: {quantization or 'none'}")
    model, tokenizer = load_model(adapter_path, device, quantization)

    temperature = args.temperature if args.temperature is not None else 0.6 if args.thinking else 0.7
    top_p = args.top_p if args.top_p is not None else 0.95 if args.thinking else 0.8

    answer, prompt = generate_answer(
        model,
        tokenizer,
        query,
        chunks,
        args.max_new_tokens,
        do_sample=args.sample,
        temperature=temperature,
        top_p=top_p,
        top_k=args.top_k,
        min_p=args.min_p,
        enable_thinking=args.thinking,
    )

    print("\n=== INPUT ===")
    print(f"split: {split_name}")
    if row is not None:
        print(f"query_id: {row['query_id']}")
    print(f"query: {query}")
    for i, chunk in enumerate(chunks, start=1):
        print(f"\nchunk {i}: {chunk}")

    if row is not None and split_name != "blind":
        print(f"\ngold short answer: {get_ground_truth_string(row)}")

    print("\n=== MODEL ANSWER ===")
    print(answer)

    if args.show_prompt:
        print("\n=== PROMPT ===")
        print(prompt)


if __name__ == "__main__":
    main()

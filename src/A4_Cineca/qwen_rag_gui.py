import os
import queue
import re
import threading
import tkinter as tk
from tkinter import messagebox, ttk

from nltk.tokenize import sent_tokenize

from quick_check_qwen_adapter import load_model, select_device, stream_generate_answer


STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "in",
    "is", "it", "of", "on", "or", "that", "the", "to", "was", "were", "what",
    "when", "where", "which", "who", "whom", "whose", "why", "with",
}


def tokenize(text):
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOPWORDS]


def nltk_sentences(text):
    try:
        return [s.strip() for s in sent_tokenize(text) if s.strip()]
    except LookupError as exc:
        raise RuntimeError(
            "Missing NLTK sentence tokenizer data. Run:\n"
            "  python -c \"import nltk; nltk.download('punkt'); nltk.download('punkt_tab')\""
        ) from exc


def split_document(text, sentences_per_chunk=5, overlap=2):
    sentences = nltk_sentences(text)
    if not sentences:
        return []

    sentences_per_chunk = max(1, sentences_per_chunk)
    overlap = max(0, min(overlap, sentences_per_chunk - 1))
    stride = sentences_per_chunk - overlap

    chunks = []
    for start in range(0, len(sentences), stride):
        chunk_sentences = sentences[start:start + sentences_per_chunk]
        if not chunk_sentences:
            break
        chunks.append(" ".join(chunk_sentences))
        if start + sentences_per_chunk >= len(sentences):
            break
    return chunks


def select_chunks(document, question, top_k=3, sentences_per_chunk=5, overlap=2):
    chunks = split_document(document, sentences_per_chunk=sentences_per_chunk, overlap=overlap)
    question_terms = set(tokenize(question))
    if not chunks:
        return []
    if not question_terms:
        return chunks[:top_k]

    scored = []
    for index, chunk in enumerate(chunks):
        chunk_terms = tokenize(chunk)
        chunk_set = set(chunk_terms)
        overlap = len(question_terms & chunk_set)
        density = overlap / max(len(chunk_set), 1)
        scored.append((overlap, density, -index, chunk))

    scored.sort(reverse=True)
    return [chunk for overlap, _, _, chunk in scored[:top_k] if overlap > 0] or chunks[:top_k]


class QwenRagGui:
    def __init__(self, root):
        self.root = root
        self.root.title("Qwen3 RAG QA")
        self.root.geometry("980x760")

        self.model = None
        self.tokenizer = None
        self.worker_queue = queue.Queue()

        self.project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
        self.adapter_var = tk.StringVar(
            value=os.path.join(self.project_root, "output/models/qwen3-1.7b-rag-lora")
        )
        self.device_var = tk.StringVar(value="auto")
        self.quant_var = tk.StringVar(value="none")
        self.max_tokens_var = tk.StringVar(value="50")
        self.chunk_sentences_var = tk.StringVar(value="5")
        self.chunk_overlap_var = tk.StringVar(value="2")
        self.sample_var = tk.BooleanVar(value=False)
        self.thinking_var = tk.BooleanVar(value=False)
        self.temperature_var = tk.StringVar(value="0.7")
        self.top_p_var = tk.StringVar(value="0.8")
        self.top_k_var = tk.StringVar(value="20")
        self.min_p_var = tk.StringVar(value="0.0")
        self.status_var = tk.StringVar(value="Model not loaded")

        self._build_ui()
        self.root.after(100, self._poll_worker_queue)

    def _build_ui(self):
        outer = ttk.Frame(self.root, padding=12)
        outer.pack(fill=tk.BOTH, expand=True)

        top = ttk.Frame(outer)
        top.pack(fill=tk.X)

        ttk.Label(top, text="Adapter").grid(row=0, column=0, sticky="w")
        adapter_entry = ttk.Entry(top, textvariable=self.adapter_var)
        adapter_entry.grid(row=0, column=1, sticky="ew", padx=(8, 12))

        ttk.Label(top, text="Device").grid(row=0, column=2, sticky="w")
        ttk.Combobox(
            top,
            textvariable=self.device_var,
            values=["auto", "mps", "cuda", "cpu"],
            width=8,
            state="readonly",
        ).grid(row=0, column=3, sticky="w", padx=(8, 12))

        ttk.Label(top, text="Quant").grid(row=0, column=4, sticky="w")
        ttk.Combobox(
            top,
            textvariable=self.quant_var,
            values=["none", "4bit", "8bit"],
            width=8,
            state="readonly",
        ).grid(row=0, column=5, sticky="w", padx=(8, 12))

        ttk.Button(top, text="Load Model", command=self.load_model).grid(row=0, column=6, sticky="e")
        top.columnconfigure(1, weight=1)

        ttk.Label(outer, textvariable=self.status_var).pack(fill=tk.X, pady=(8, 10))

        panes = ttk.PanedWindow(outer, orient=tk.VERTICAL)
        panes.pack(fill=tk.BOTH, expand=True)

        doc_frame = ttk.Labelframe(panes, text="Document")
        self.document_text = tk.Text(doc_frame, wrap=tk.WORD, height=18, undo=True)
        doc_scroll = ttk.Scrollbar(doc_frame, orient=tk.VERTICAL, command=self.document_text.yview)
        self.document_text.configure(yscrollcommand=doc_scroll.set)
        self.document_text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        doc_scroll.pack(side=tk.RIGHT, fill=tk.Y)
        panes.add(doc_frame, weight=3)

        qa_frame = ttk.Frame(panes)
        panes.add(qa_frame, weight=2)

        question_row = ttk.Frame(qa_frame)
        question_row.pack(fill=tk.X, pady=(0, 8))
        ttk.Label(question_row, text="Question").pack(side=tk.LEFT)
        self.question_entry = ttk.Entry(question_row)
        self.question_entry.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=8)
        self.question_entry.bind("<Return>", lambda _event: self.answer_question())
        ttk.Label(question_row, text="Max tokens").pack(side=tk.LEFT)
        ttk.Entry(question_row, textvariable=self.max_tokens_var, width=6).pack(side=tk.LEFT, padx=(8, 12))
        ttk.Label(question_row, text="Chunk sentences").pack(side=tk.LEFT)
        ttk.Entry(question_row, textvariable=self.chunk_sentences_var, width=4).pack(side=tk.LEFT, padx=(8, 12))
        ttk.Label(question_row, text="Overlap").pack(side=tk.LEFT)
        ttk.Entry(question_row, textvariable=self.chunk_overlap_var, width=4).pack(side=tk.LEFT, padx=(8, 12))
        ttk.Button(question_row, text="Answer", command=self.answer_question).pack(side=tk.RIGHT)

        sampling_row = ttk.Frame(qa_frame)
        sampling_row.pack(fill=tk.X, pady=(0, 8))
        ttk.Checkbutton(sampling_row, text="Sampling", variable=self.sample_var).pack(side=tk.LEFT)
        ttk.Checkbutton(
            sampling_row,
            text="Thinking",
            variable=self.thinking_var,
            command=self._apply_thinking_defaults,
        ).pack(side=tk.LEFT, padx=(12, 0))
        ttk.Label(sampling_row, text="Temp").pack(side=tk.LEFT, padx=(12, 4))
        ttk.Entry(sampling_row, textvariable=self.temperature_var, width=5).pack(side=tk.LEFT)
        ttk.Label(sampling_row, text="Top-p").pack(side=tk.LEFT, padx=(12, 4))
        ttk.Entry(sampling_row, textvariable=self.top_p_var, width=5).pack(side=tk.LEFT)
        ttk.Label(sampling_row, text="Top-k").pack(side=tk.LEFT, padx=(12, 4))
        ttk.Entry(sampling_row, textvariable=self.top_k_var, width=5).pack(side=tk.LEFT)
        ttk.Label(sampling_row, text="Min-p").pack(side=tk.LEFT, padx=(12, 4))
        ttk.Entry(sampling_row, textvariable=self.min_p_var, width=5).pack(side=tk.LEFT)

        lower = ttk.PanedWindow(qa_frame, orient=tk.HORIZONTAL)
        lower.pack(fill=tk.BOTH, expand=True)

        chunks_frame = ttk.Labelframe(lower, text="Selected Context Chunks")
        self.chunks_text = tk.Text(chunks_frame, wrap=tk.WORD, height=10)
        self.chunks_text.pack(fill=tk.BOTH, expand=True)
        lower.add(chunks_frame, weight=1)

        answer_frame = ttk.Labelframe(lower, text="Model Output")
        output_tabs = ttk.Notebook(answer_frame)
        answer_tab = ttk.Frame(output_tabs)
        thinking_tab = ttk.Frame(output_tabs)
        stream_tab = ttk.Frame(output_tabs)
        output_tabs.add(answer_tab, text="Answer")
        output_tabs.add(thinking_tab, text="Thinking")
        output_tabs.add(stream_tab, text="Stream")
        output_tabs.pack(fill=tk.BOTH, expand=True)

        self.answer_text = tk.Text(answer_tab, wrap=tk.WORD, height=10)
        self.answer_text.pack(fill=tk.BOTH, expand=True)
        self.thinking_text = tk.Text(thinking_tab, wrap=tk.WORD, height=10)
        self.thinking_text.pack(fill=tk.BOTH, expand=True)
        self.stream_text = tk.Text(stream_tab, wrap=tk.WORD, height=10)
        self.stream_text.pack(fill=tk.BOTH, expand=True)
        lower.add(answer_frame, weight=1)

    def load_model(self):
        if self.model is not None:
            messagebox.showinfo("Model", "Model already loaded.")
            return

        adapter_path = self.adapter_var.get().strip()
        if not os.path.exists(os.path.join(adapter_path, "adapter_config.json")):
            messagebox.showerror("Adapter not found", adapter_path)
            return

        device = select_device(self.device_var.get())
        quantization = None if self.quant_var.get() == "none" else self.quant_var.get()
        self.status_var.set(f"Loading model on {device}...")

        def worker():
            try:
                model, tokenizer = load_model(adapter_path, device, quantization)
                self.worker_queue.put(("model_loaded", model, tokenizer, device))
            except Exception as exc:
                self.worker_queue.put(("error", str(exc)))

        threading.Thread(target=worker, daemon=True).start()

    def _apply_thinking_defaults(self):
        if self.thinking_var.get():
            if self.temperature_var.get().strip() in {"", "0.7"}:
                self.temperature_var.set("0.6")
            if self.top_p_var.get().strip() in {"", "0.8"}:
                self.top_p_var.set("0.95")
            if self.top_k_var.get().strip() == "":
                self.top_k_var.set("20")
            if self.min_p_var.get().strip() == "":
                self.min_p_var.set("0.0")
        else:
            if self.temperature_var.get().strip() in {"", "0.6"}:
                self.temperature_var.set("0.7")
            if self.top_p_var.get().strip() in {"", "0.95"}:
                self.top_p_var.set("0.8")
            if self.top_k_var.get().strip() == "":
                self.top_k_var.set("20")
            if self.min_p_var.get().strip() == "":
                self.min_p_var.set("0.0")

    def answer_question(self):
        if self.model is None:
            messagebox.showwarning("Model not loaded", "Click Load Model first.")
            return

        document = self.document_text.get("1.0", tk.END).strip()
        question = self.question_entry.get().strip()
        if not document:
            messagebox.showwarning("Missing document", "Paste a document first.")
            return
        if not question:
            messagebox.showwarning("Missing question", "Type a question first.")
            return

        try:
            max_new_tokens = int(self.max_tokens_var.get())
        except ValueError:
            messagebox.showerror("Invalid max tokens", "Max tokens must be an integer.")
            return
        try:
            sentences_per_chunk = int(self.chunk_sentences_var.get())
            overlap = int(self.chunk_overlap_var.get())
        except ValueError:
            messagebox.showerror("Invalid chunk settings", "Chunk sentences and overlap must be integers.")
            return
        try:
            temperature = float(self.temperature_var.get())
            top_p = float(self.top_p_var.get())
            top_k = int(self.top_k_var.get())
            min_p = float(self.min_p_var.get())
        except ValueError:
            messagebox.showerror("Invalid sampling settings", "Sampling settings must be numeric.")
            return

        try:
            chunks = select_chunks(
                document,
                question,
                sentences_per_chunk=sentences_per_chunk,
                overlap=overlap,
            )
        except RuntimeError as exc:
            messagebox.showerror("NLTK error", str(exc))
            return
        self._set_text(self.chunks_text, "\n\n---\n\n".join(chunks))
        self._set_text(self.answer_text, "Generating...")
        self._set_text(self.thinking_text, "Generating...")
        self._set_text(self.stream_text, "")
        self.status_var.set("Generating answer...")

        def worker():
            try:
                for event in stream_generate_answer(
                        self.model,
                        self.tokenizer,
                        question,
                        chunks,
                        max_new_tokens,
                        do_sample=self.sample_var.get(),
                        temperature=temperature,
                        top_p=top_p,
                        top_k=top_k,
                        min_p=min_p,
                        enable_thinking=self.thinking_var.get(),
                ):
                    if event["type"] == "token":
                        self.worker_queue.put(("token", event["text"]))
                    elif event["type"] == "final":
                        self.worker_queue.put(("answer", event["answer"], event["thinking"], event["raw_answer"]))
            except Exception as exc:
                self.worker_queue.put(("error", str(exc)))

        threading.Thread(target=worker, daemon=True).start()

    def _poll_worker_queue(self):
        try:
            while True:
                item = self.worker_queue.get_nowait()
                kind = item[0]
                if kind == "model_loaded":
                    _, self.model, self.tokenizer, device = item
                    self.status_var.set(f"Model loaded on {device}")
                elif kind == "token":
                    self.stream_text.insert(tk.END, item[1])
                    self.stream_text.see(tk.END)
                elif kind == "answer":
                    self._set_text(self.answer_text, item[1])
                    thinking = item[2].strip() or "(no thinking block emitted)"
                    self._set_text(self.thinking_text, thinking)
                    self.status_var.set("Ready")
                elif kind == "error":
                    self.status_var.set("Error")
                    messagebox.showerror("Error", item[1])
        except queue.Empty:
            pass
        self.root.after(100, self._poll_worker_queue)

    @staticmethod
    def _set_text(widget, text):
        widget.delete("1.0", tk.END)
        widget.insert("1.0", text)


def main():
    root = tk.Tk()
    QwenRagGui(root)
    root.mainloop()


if __name__ == "__main__":
    main()

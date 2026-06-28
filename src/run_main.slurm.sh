#!/bin/bash
# Run from the project root:
#   mkdir -p logs
#   sbatch src/run_main.slurm.sh
#
# One-time preparation on a login node (internet required):
#   PROJECT_DIR=$HOME/mnlp_hw2 bash src/run_main.slurm.sh --download-only

#SBATCH --job-name=mnlp_main
#SBATCH --output=logs/main-%x-%j.out
#SBATCH --error=logs/main-%x-%j.err
#SBATCH -A IscrC_MNLP26
#SBATCH -p boost_usr_prod
#SBATCH --time=04:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1

set -euo pipefail

PROJECT_DIR=${PROJECT_DIR:-$HOME/mnlp_hw2}
VENV_DIR=${VENV_DIR:-$PROJECT_DIR/.venv}

setup_runtime() {
    module load profile/deeplrn cuda/12.1

    if [[ ! -f "$VENV_DIR/bin/activate" ]]; then
        echo "[FATAL] Virtual environment not found: $VENV_DIR" >&2
        exit 1
    fi
    source "$VENV_DIR/bin/activate"

    : "${SCRATCH:?SCRATCH is not set}"
    export HF_HOME=${HF_HOME:-$SCRATCH/hf_cache}
    export HUGGINGFACE_HUB_CACHE=${HUGGINGFACE_HUB_CACHE:-$HF_HOME/hub}
    export HF_DATASETS_CACHE=${HF_DATASETS_CACHE:-$HF_HOME/datasets}
    export NLTK_DATA=${NLTK_DATA:-$SCRATCH/nltk_data}
    export MPLCONFIGDIR=${MPLCONFIGDIR:-$SCRATCH/matplotlib_cache}
    export MPLBACKEND=Agg
    export TOKENIZERS_PARALLELISM=true
    export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

    mkdir -p "$HF_HOME" "$HUGGINGFACE_HUB_CACHE" "$HF_DATASETS_CACHE"
    mkdir -p "$NLTK_DATA" "$MPLCONFIGDIR" "$PROJECT_DIR/output"
}

download_repo() {
    local repo_id=$1
    echo "[*] Downloading $repo_id"
    if command -v hf >/dev/null 2>&1; then
        hf download "$repo_id"
    else
        huggingface-cli download "$repo_id"
    fi
}

download_assets() {
    unset HF_HUB_OFFLINE TRANSFORMERS_OFFLINE
    download_repo Qwen/Qwen3-0.6B
    download_repo HuggingFaceTB/SmolLM2-360M-Instruct
    download_repo Qwen/Qwen2.5-3B-Instruct
    download_repo roberta-large
    download_repo IntelligenceLab/RewardPreferenceBert

    python - <<'PY'
import os
import nltk

for package in ("punkt", "punkt_tab", "wordnet", "omw-1.4"):
    nltk.download(package, download_dir=os.environ["NLTK_DATA"], raise_on_error=True)
PY
    echo "[*] Runtime assets are ready in $HF_HOME"
}

preflight() {
    local required_file
    for required_file in \
        "$PROJECT_DIR/data/hw2_dataset" \
        "$PROJECT_DIR/data/Better_Than_C-3PO-test-all-MiniLM-L6-v2-mnrl.jsonl" \
        "$PROJECT_DIR/data/Better_Than_C-3PO-blind-all-MiniLM-L6-v2-mnrl.jsonl"; do
        if [[ ! -e "$required_file" ]]; then
            echo "[FATAL] Required input not found: $required_file" >&2
            exit 1
        fi
    done

    python - <<'PY'
import importlib
import nltk
import torch
from huggingface_hub import snapshot_download

modules = (
    "accelerate", "bert_score", "datasets", "matplotlib", "nltk", "numpy",
    "pandas", "qa_metrics", "requests", "seaborn", "sklearn", "tqdm",
    "transformers",
)
missing = []
for module in modules:
    try:
        importlib.import_module(module)
    except Exception as exc:
        missing.append(f"{module}: {exc}")
if missing:
    raise SystemExit("[FATAL] Missing/broken Python dependencies:\n  " + "\n  ".join(missing))

repos = (
    "Qwen/Qwen3-0.6B",
    "HuggingFaceTB/SmolLM2-360M-Instruct",
    "Qwen/Qwen2.5-3B-Instruct",
    "roberta-large",
    "IntelligenceLab/RewardPreferenceBert",
)
missing_repos = []
for repo_id in repos:
    try:
        snapshot_download(repo_id, local_files_only=True)
    except Exception as exc:
        missing_repos.append(f"{repo_id}: {exc}")
if missing_repos:
    raise SystemExit(
        "[FATAL] Models missing from the offline cache. Run --download-only on a login node:\n  "
        + "\n  ".join(missing_repos)
    )

for resource in ("tokenizers/punkt", "tokenizers/punkt_tab", "corpora/wordnet.zip"):
    try:
        nltk.data.find(resource)
    except LookupError as exc:
        raise SystemExit(
            f"[FATAL] Missing NLTK resource {resource}. "
            "Run --download-only on a login node."
        ) from exc

if not torch.cuda.is_available():
    raise SystemExit("[FATAL] CUDA is not available to PyTorch")

props = torch.cuda.get_device_properties(0)
print(f"[*] PyTorch {torch.__version__}; CUDA {torch.version.cuda}")
print(f"[*] GPU: {props.name}; VRAM: {props.total_memory / 2**30:.1f} GiB")
print(f"[*] BF16 supported: {torch.cuda.is_bf16_supported()}")
PY
}

setup_runtime

if [[ "${1:-}" == "--download-only" ]]; then
    download_assets
    exit 0
fi

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_HUB_DISABLE_TELEMETRY=1
export WANDB_MODE=offline
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}

# A100 64 GB defaults. Lower a single value at submission time if a future
# dataset revision contains substantially longer contexts.
export MAIN_GENERATION_BATCH_SIZE=${MAIN_GENERATION_BATCH_SIZE:-64}
export MAIN_LONG_PROMPT_BATCH_SIZE=${MAIN_LONG_PROMPT_BATCH_SIZE:-64}
export MAIN_JUDGE_BATCH_SIZE=${MAIN_JUDGE_BATCH_SIZE:-64}
export MAIN_REWARD_BATCH_SIZE=${MAIN_REWARD_BATCH_SIZE:-128}
export MAIN_A3_BATCH_SIZE=${MAIN_A3_BATCH_SIZE:-128}
export MAIN_BERTSCORE_BATCH_SIZE=${MAIN_BERTSCORE_BATCH_SIZE:-64}
export MAIN_MAX_NEW_TOKENS=${MAIN_MAX_NEW_TOKENS:-48}
export MAIN_FEWSHOT_MAX_NEW_TOKENS=${MAIN_FEWSHOT_MAX_NEW_TOKENS:-64}
export MAIN_A3_MAX_NEW_TOKENS=${MAIN_A3_MAX_NEW_TOKENS:-48}

cd "$PROJECT_DIR/src"
preflight
nvidia-smi

echo "[*] Starting main.py on ${SLURM_JOB_NODELIST:-local host}"
python -u main.py

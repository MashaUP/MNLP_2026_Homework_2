#!/bin/bash
# ============================================================================
# SLURM script for [A4] LoRA fine-tuning on CINECA Leonardo (Booster)
# Based on the NLP 2025 CINECA HPC guidelines (slides 20, 23-24, 28-29).
#
# ONE-TIME SETUP — run on a LOGIN node (login nodes HAVE internet,
# compute nodes DO NOT):
#
#   # 1. Modules + virtual environment (slide 20)
#   module load profile/deeplrn cuda/12.1
#   cd $HOME/mnlp_hw2
#   python -m venv .env
#   source .env/bin/activate
#   pip install "transformers>=4.51.0" torch datasets peft accelerate nltk bert_score tqdm
#
#   # 2. Pre-download EVERYTHING the compute node will need
#   #    (same file, but run with bash on a LOGIN node, not with sbatch)
#   bash src/run_a4_training.slurm.sh --download-only
#   test -d $HOME/mnlp_hw2/output/models/minilm-all-nli-mnrl/final
#
#   # 3. The log folder MUST exist or the job dies silently (slide 29)
#   mkdir -p $HOME/mnlp_hw2/logs
#
# SUBMIT:    sbatch run_a4_training.slurm.sh
# MONITOR:   squeue --me        (budget: saldo -b ; 1 GPU hour = 8 CPU hours)
# CANCEL:    scancel <job_id>
# ============================================================================

#SBATCH --job-name=a4_qwen3_1_7b_train
#SBATCH --output=logs/a4_train-%x-%j.out
#SBATCH --error=logs/a4_train-%x-%j.err
#SBATCH -A IscrC_MNLP26              # project account (saldo -b to check)
#SBATCH -p boost_usr_prod            # booster partition (slide 24)
#SBATCH --qos=boost_qos_dbg
#SBATCH --time=00:30:00
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --gres=gpu:4                 # Use the full 4x A100 booster node for faster eval/train batching

set -euo pipefail

PROJECT_DIR=${PROJECT_DIR:-$HOME/mnlp_hw2}
cd "$PROJECT_DIR"
mkdir -p logs "${SCRATCH:?SCRATCH is not set}/mnlp_hw2/logs"

setup_runtime_env() {
    module load profile/deeplrn cuda/12.1

    source "$PROJECT_DIR/.venv/bin/activate"

    export HF_HOME=$SCRATCH/hf_cache
    export TRANSFORMERS_CACHE=$SCRATCH/hf_cache
    export HUGGINGFACE_HUB_CACHE=$SCRATCH/hf_cache/hub
    export HF_DATASETS_CACHE=$SCRATCH/hf_cache/datasets
    export NLTK_DATA=$SCRATCH/nltk_data
    export MPLCONFIGDIR=$SCRATCH/matplotlib_cache

    mkdir -p "$HF_HOME" "$HUGGINGFACE_HUB_CACHE" "$HF_DATASETS_CACHE" "$NLTK_DATA" "$MPLCONFIGDIR"
}

download_hf_repo() {
    local repo_id=$1
    if command -v hf >/dev/null 2>&1; then
        hf download "$repo_id"
    else
        huggingface-cli download "$repo_id"
    fi
}

download_runtime_assets() {
    unset HF_HUB_OFFLINE
    unset TRANSFORMERS_OFFLINE

    echo "[*] Downloading Hugging Face assets into HF_HOME=$HF_HOME"
    download_hf_repo Qwen/Qwen3-1.7B
    download_hf_repo roberta-large

    echo "[*] Downloading NLTK assets into NLTK_DATA=$NLTK_DATA"
    python - <<'PY'
import os
import nltk

download_dir = os.environ["NLTK_DATA"]
for package in ["punkt", "punkt_tab", "wordnet", "omw-1.4"]:
    nltk.download(package, download_dir=download_dir)
PY

    echo "[*] Download/setup complete."
}

setup_runtime_env

if [[ "${1:-}" == "--download-only" ]]; then
    download_runtime_assets
    exit 0
fi

# --- Modules (slide 28) ---
# Already loaded by setup_runtime_env().

# --- Virtual environment ---
# Already activated by setup_runtime_env().

# --- All heavy caches on SCRATCH (slides 16-17) ---
# Already exported by setup_runtime_env().

# --- Local MiniLM retriever from HW1. If the train rankings do not exist,
#     run_a4_train.py will generate them here and then reuse them. ---
export A4_RETRIEVER_MODEL_PATH=$PROJECT_DIR/output/models/minilm-all-nli-mnrl
export A4_TRAIN_RETRIEVER_PATH=$PROJECT_DIR/output/json/Better_Than_C-3PO-train-all-MiniLM-L6-v2-mnrl.jsonl
export A4_DEV_RETRIEVER_PATH=$PROJECT_DIR/output/json/Better_Than_C-3PO-dev-all-MiniLM-L6-v2-mnrl.jsonl
export A4_RETRIEVER_BATCH_SIZE=2048
export A4_RETRIEVER_MAX_LENGTH=256

# --- Compute nodes have NO internet (slides 9-10): fail fast instead of
#     hanging on download attempts. The script's preflight_checks() will
#     print exactly what is missing and how to fetch it on a login node. ---
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export WANDB_MODE=offline

# --- CINECA training length: 2 epochs, validation every 0.1 epoch, early stopping ---
export A4_MAX_STEPS=-1
export A4_NUM_TRAIN_EPOCHS=2
export A4_EVAL_FRACTION_OF_EPOCH=0.1
export A4_EARLY_STOPPING_PATIENCE=3
export A4_EARLY_STOPPING_THRESHOLD=0.0
export A4_MAX_LENGTH=1024
export A4_ADAPTER_NAME=${A4_ADAPTER_NAME:-qwen3-1.7b-rag-lora-teacher-only}
export A4_NO_ANSWER_TARGET="Not present in the provided documents."
export A4_NO_ANSWER_AUG_PROB=${A4_NO_ANSWER_AUG_PROB:-0.25}
export A4_GOLD_POSITION_AUG_PROB=${A4_GOLD_POSITION_AUG_PROB:-0.0}
export A4_AUGMENT_DEV=0
export A4_TEACHER_LAYOUT_SEED=42
export A4_TEACHER_DISTILLATION_PATH=${A4_TEACHER_DISTILLATION_PATH-$SCRATCH/mnlp_hw2/output/json/Better_Than_C-3PO-train-mimo-v2-flash-Q4_K_M-llamacpp-teacher-filtered-teacher-only-thinking.jsonl}
export A4_DEV_TEACHER_DISTILLATION_PATH=${A4_DEV_TEACHER_DISTILLATION_PATH-$SCRATCH/mnlp_hw2/output/json/Better_Than_C-3PO-dev-mimo-v2-flash-Q4_K_M-llamacpp-teacher-filtered-teacher-only-thinking.jsonl}
export A4_SKIP_MISSING_TEACHER_TARGETS=${A4_SKIP_MISSING_TEACHER_TARGETS:-1}
export A4_TRAIN_ENABLE_THINKING=1
export A4_INFERENCE_ENABLE_THINKING=1
export A4_INFERENCE_MAX_NEW_TOKENS=256
export A4_INFERENCE_BATCH_SIZE=128
export A4_TRAIN_BATCH_SIZE=16
export A4_EVAL_BATCH_SIZE=16
export A4_GRADIENT_ACCUMULATION_STEPS=1

# --- Run ---
echo "[*] Train adapter name: $A4_ADAPTER_NAME"
echo "[*] Teacher distillation path: ${A4_TEACHER_DISTILLATION_PATH:-<none>}"
echo "[*] Dev teacher distillation path: ${A4_DEV_TEACHER_DISTILLATION_PATH:-<none>}"
echo "[*] Skip missing teacher targets: $A4_SKIP_MISSING_TEACHER_TARGETS"
nvidia-smi
python - <<'PY'
import torch

print(
    f"[*] Slurm torch check: version={torch.__version__}, "
    f"cuda_version={torch.version.cuda}, cuda_available={torch.cuda.is_available()}, "
    f"device_count={torch.cuda.device_count()}",
    flush=True
)
if not torch.cuda.is_available():
    raise SystemExit("[PREFLIGHT FAILED] PyTorch cannot see CUDA. Reinstall CUDA-enabled torch in this venv.")
PY
python -u "$PROJECT_DIR/src/run_a4_train.py"

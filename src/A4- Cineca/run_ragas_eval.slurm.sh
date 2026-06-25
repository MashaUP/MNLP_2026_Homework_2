#!/bin/bash
# ============================================================================
# SLURM script for Ragas evaluation on CINECA Leonardo.
#
# Submit smoke test:
#   sbatch src/run_ragas_eval.slurm.sh
#
# Submit full run:
#   RAGAS_LIMIT=0 sbatch src/run_ragas_eval.slurm.sh
#
# Monitor:
#   tail -f $SCRATCH/mnlp_hw2/logs/ragas_eval-ragas_qwen25_32b-<JOBID>.out
# ============================================================================

#SBATCH --job-name=ragas_qwen25_32b
#SBATCH --output=/leonardo_scratch/large/userexternal/lzualdi0/mnlp_hw2/logs/ragas_eval-%x-%j.out
#SBATCH --error=/leonardo_scratch/large/userexternal/lzualdi0/mnlp_hw2/logs/ragas_eval-%x-%j.err
#SBATCH -A IscrC_MNLP26
#SBATCH -p boost_usr_prod
#SBATCH --time=04:00:00
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:4

set -euo pipefail

PROJECT_DIR=${PROJECT_DIR:-$HOME/mnlp_hw2}
SCRATCH_DIR=${SCRATCH:-/leonardo_scratch/large/userexternal/lzualdi0}
LOG_DIR=$SCRATCH_DIR/mnlp_hw2/logs

mkdir -p "$LOG_DIR"

module load profile/deeplrn cuda/12.1
source "$PROJECT_DIR/.venv/bin/activate"

export HF_HOME=$SCRATCH_DIR/hf_cache
export TRANSFORMERS_CACHE=$SCRATCH_DIR/hf_cache
export HUGGINGFACE_HUB_CACHE=$SCRATCH_DIR/hf_cache/hub
export HF_DATASETS_CACHE=$SCRATCH_DIR/hf_cache/datasets
export MPLCONFIGDIR=$SCRATCH_DIR/matplotlib_cache
export TOKENIZERS_PARALLELISM=false

mkdir -p "$HF_HOME" "$HUGGINGFACE_HUB_CACHE" "$HF_DATASETS_CACHE" "$MPLCONFIGDIR"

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

    echo "[*] Downloading Ragas judge/assets into HF_HOME=$HF_HOME"
    download_hf_repo "${RAGAS_JUDGE_MODEL:-Qwen/Qwen2.5-32B-Instruct}"
    download_hf_repo "${RAGAS_EMBEDDING_MODEL:-BAAI/bge-base-en-v1.5}"
    echo "[*] Download/setup complete."
}

if [[ "${1:-}" == "--download-only" ]]; then
    download_runtime_assets
    exit 0
fi

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

RAGAS_JUDGE_MODEL=${RAGAS_JUDGE_MODEL:-Qwen/Qwen2.5-32B-Instruct}
RAGAS_EMBEDDING_MODEL=${RAGAS_EMBEDDING_MODEL:-BAAI/bge-base-en-v1.5}
RAGAS_LIMIT=${RAGAS_LIMIT:-100}
RAGAS_BATCH_SIZE=${RAGAS_BATCH_SIZE:-4}
RAGAS_OUTPUT_DIR=${RAGAS_OUTPUT_DIR:-$SCRATCH_DIR/mnlp_hw2/output/results/ragas}
RAGAS_METRICS=${RAGAS_METRICS:-faithfulness,response_relevancy,context_precision,context_recall}
RAGAS_RUNS=${RAGAS_RUNS:-teacher_only=output/json/Better_Than_C-3PO-all-test-qwen3-1.7b-finetuned.jsonl}

echo "[*] Ragas evaluation"
echo "[*] Project:          $PROJECT_DIR"
echo "[*] Judge model:      $RAGAS_JUDGE_MODEL"
echo "[*] Embedding model:  $RAGAS_EMBEDDING_MODEL"
echo "[*] Metrics:          $RAGAS_METRICS"
echo "[*] Limit:            $RAGAS_LIMIT"
echo "[*] Batch size:       $RAGAS_BATCH_SIZE"
echo "[*] Output dir:       $RAGAS_OUTPUT_DIR"
echo "[*] Runs:             $RAGAS_RUNS"

nvidia-smi
python - <<'PY'
import torch
print(
    f"[*] Torch check: version={torch.__version__}, "
    f"cuda_version={torch.version.cuda}, cuda_available={torch.cuda.is_available()}, "
    f"device_count={torch.cuda.device_count()}",
    flush=True,
)
if not torch.cuda.is_available() or torch.cuda.device_count() < 4:
    raise SystemExit("[PREFLIGHT FAILED] Expected 4 visible CUDA GPUs.")
PY

cmd=(
    python -u "$PROJECT_DIR/src/run_ragas_eval.py"
    --metrics "$RAGAS_METRICS"
    --judge-model "$RAGAS_JUDGE_MODEL"
    --embedding-model "$RAGAS_EMBEDDING_MODEL"
    --device cuda
    --batch-size "$RAGAS_BATCH_SIZE"
    --output-dir "$RAGAS_OUTPUT_DIR"
)

if [[ "$RAGAS_LIMIT" != "0" ]]; then
    cmd+=(--limit "$RAGAS_LIMIT")
fi

IFS=',' read -r -a run_items <<< "$RAGAS_RUNS"
for run_item in "${run_items[@]}"; do
    cmd+=(--run "$run_item")
done

echo "[*] Command: ${cmd[*]}"
"${cmd[@]}"

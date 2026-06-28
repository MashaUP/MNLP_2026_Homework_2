#!/bin/bash
# ============================================================================
# SLURM script for RAGAS evaluation (ragas_evaluation.py) on CINECA Leonardo.
#
# ONE-TIME SETUP -- run on a LOGIN node (login nodes HAVE internet,
# compute nodes DO NOT):
#
#   module load profile/deeplrn cuda/12.1
#   cd $HOME/mnlp_hw2
#   source .venv/bin/activate
#   pip install ragas langchain-huggingface
#
#   # Pre-download judge + embeddings into HF_HOME (same file, bash on LOGIN node):
#   bash src/run_ragas_evaluation.slurm.sh --download-only
#
#   mkdir -p $HOME/mnlp_hw2/logs
#
# NOTE: ragas_evaluation.py reads every prediction file from
#       $PROJECT_DIR/output/json. The A4 outputs are already there (generated on
#       CINECA), but the B1/A1/A3 test files were produced locally -- copy them up
#       first, e.g.:
#         Better_Than_C-3PO-all-test-qwen-rag.jsonl
#         Better_Than_C-3PO-all-test-smollm2-rag.jsonl
#         Better_Than_C-3PO-all-test-smollm2-fewshot.jsonl
#         Better_Than_C-3PO-all-test-smollm2-wikidata.jsonl
#         Better_Than_C-3PO-judge-subset-qwen3-rag.jsonl
#
# SUBMIT smoke test (first 20 of the 200-subset, per run):
#   sbatch src/run_ragas_evaluation.slurm.sh
#
# SUBMIT full run (all 200-subset, per run):
#   RAGAS_LIMIT=0 sbatch src/run_ragas_evaluation.slurm.sh
#
# MONITOR:  squeue --me ; tail -f logs/ragas_eval-*.out
# CANCEL:   scancel <job_id>
# ============================================================================

#SBATCH --job-name=ragas_evaluation
#SBATCH --output=logs/ragas_eval-%x-%j.out
#SBATCH --error=logs/ragas_eval-%x-%j.err
#SBATCH -A IscrC_MNLP26
#SBATCH -p boost_usr_prod
#SBATCH --time=03:00:00
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:4

set -euo pipefail

PROJECT_DIR=${PROJECT_DIR:-$HOME/mnlp_hw2}
cd "$PROJECT_DIR"
SCRATCH_DIR=${SCRATCH:?SCRATCH is not set}
LOG_DIR=$SCRATCH_DIR/mnlp_hw2/logs

mkdir -p logs "$LOG_DIR"

module load profile/deeplrn cuda/12.1
source "$PROJECT_DIR/.venv/bin/activate"

export HF_HOME=$SCRATCH_DIR/hf_cache
export TRANSFORMERS_CACHE=$SCRATCH_DIR/hf_cache
export HUGGINGFACE_HUB_CACHE=$SCRATCH_DIR/hf_cache/hub
export HF_DATASETS_CACHE=$SCRATCH_DIR/hf_cache/datasets
export MPLCONFIGDIR=$SCRATCH_DIR/matplotlib_cache
export TOKENIZERS_PARALLELISM=false

mkdir -p "$HF_HOME" "$HUGGINGFACE_HUB_CACHE" "$HF_DATASETS_CACHE" "$MPLCONFIGDIR"

# --- Judge / embeddings (open-weight; no commercial models) ---
export RAGAS_JUDGE_MODEL=${RAGAS_JUDGE_MODEL:-Qwen/Qwen2.5-32B-Instruct}
export RAGAS_EMBEDDING_MODEL=${RAGAS_EMBEDDING_MODEL:-BAAI/bge-base-en-v1.5}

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
    echo "[*] Downloading judge/embedding assets into HF_HOME=$HF_HOME"
    download_hf_repo "$RAGAS_JUDGE_MODEL"
    download_hf_repo "$RAGAS_EMBEDDING_MODEL"
    echo "[*] Download/setup complete."
}

if [[ "${1:-}" == "--download-only" ]]; then
    download_runtime_assets
    exit 0
fi

# --- Compute nodes have NO internet: fail fast instead of hanging on downloads ---
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

# --- ragas_evaluation.py config (env-driven) ---
export PROJECT_DIR
export RAGAS_DEVICE=cuda
export RAGAS_BATCH_SIZE=${RAGAS_BATCH_SIZE:-4}
export RAGAS_METRICS=${RAGAS_METRICS:-faithfulness,response_relevancy,context_precision}
export RAGAS_OUTPUT_DIR=${RAGAS_OUTPUT_DIR:-$SCRATCH_DIR/mnlp_hw2/output/results/ragas}
export RAGAS_SUBSET_FILE=${RAGAS_SUBSET_FILE:-$PROJECT_DIR/output/json/Better_Than_C-3PO-judge-subset-qwen3-rag.jsonl}
export RAGAS_LIMIT=${RAGAS_LIMIT:-20}   # smoke test by default; full subset: RAGAS_LIMIT=0
export RAGAS_RAISE_EXCEPTIONS=${RAGAS_RAISE_EXCEPTIONS:-0}
# Optional: override the systems to evaluate (default = the 8 RUNS in ragas_evaluation.py)
#   export RAGAS_RUNS="qwen06b_rag=output/json/Better_Than_C-3PO-all-test-qwen-rag.jsonl,..."

echo "[*] RAGAS evaluation"
echo "[*] Project:          $PROJECT_DIR"
echo "[*] Judge model:      $RAGAS_JUDGE_MODEL"
echo "[*] Embedding model:  $RAGAS_EMBEDDING_MODEL"
echo "[*] Metrics:          $RAGAS_METRICS"
echo "[*] Subset file:      $RAGAS_SUBSET_FILE"
echo "[*] Limit:            $RAGAS_LIMIT"
echo "[*] Batch size:       $RAGAS_BATCH_SIZE"
echo "[*] Output dir:       $RAGAS_OUTPUT_DIR"
echo "[*] Runs override:    ${RAGAS_RUNS:-<default 8 systems>}"
echo "[*] Raise exceptions: $RAGAS_RAISE_EXCEPTIONS"

nvidia-smi
python - <<'PY'
import torch
print(
    f"[*] Torch check: version={torch.__version__}, "
    f"cuda_version={torch.version.cuda}, cuda_available={torch.cuda.is_available()}, "
    f"device_count={torch.cuda.device_count()}",
    flush=True,
)
if not torch.cuda.is_available():
    raise SystemExit("[PREFLIGHT FAILED] PyTorch cannot see CUDA.")
PY

python -u "$PROJECT_DIR/src/ragas_evaluation.py"

#!/bin/bash
# Separate CINECA experiment: Qwen3-1.7B LoRA + LLM-JEPA + SIGReg.
# It does not call or modify the standard A4 training pipeline.
#
# One-time setup on a login node:
#   cd "$HOME/mnlp_hw2"
#   source .venv/bin/activate
#   uv pip install lejepa
#
# Submit:
#   sbatch "src/A4- Cineca/run_a4_jepa_train.slurm.sh"
# Smoke test (2 steps, separate checkpoint/adapter, debug QoS):
#   sbatch --qos=boost_qos_dbg --time=00:30:00 \
#     --export=ALL,A4_JEPA_SMOKE=1 "src/A4- Cineca/run_a4_jepa_train.slurm.sh"
# Monitor:
#   tail -f "$SCRATCH/mnlp_hw2/logs/a4_jepa-a4_qwen3_jepa-<JOBID>.out"

#SBATCH --job-name=a4_qwen3_jepa
#SBATCH --output=/leonardo_scratch/large/userexternal/%u/mnlp_hw2/logs/a4_jepa-%x-%j.out
#SBATCH --error=/leonardo_scratch/large/userexternal/%u/mnlp_hw2/logs/a4_jepa-%x-%j.err
#SBATCH -A IscrC_MNLP26
#SBATCH -p boost_usr_prod
#SBATCH --qos=boost_qos_dbg
#SBATCH --time=00:30:00
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --gres=gpu:4

set -euo pipefail

PROJECT_DIR=${PROJECT_DIR:-$HOME/mnlp_hw2}
# Slurm copies this submission file to /var/spool/slurmd before executing it,
# therefore BASH_SOURCE does not point back to the project. Resolve the Python
# entry point from PROJECT_DIR, where the upload command places it.
SCRIPT_PATH=${A4_JEPA_SCRIPT_PATH:-$PROJECT_DIR/src/run_a4_jepa_train.py}

cd "$PROJECT_DIR"
mkdir -p "${SCRATCH:?SCRATCH is not set}/mnlp_hw2/logs"

module load profile/deeplrn cuda/12.1
source "$PROJECT_DIR/.venv/bin/activate"

export HF_HOME=$SCRATCH/hf_cache
export HUGGINGFACE_HUB_CACHE=$HF_HOME/hub
export HF_DATASETS_CACHE=$HF_HOME/datasets
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export WANDB_MODE=offline
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=8

# Paper-matched choice for Qwen3-1.7B on GSM8K: lambda=1 and k=0.
# k=0 means the tied-weight predictor is the identity, exactly as defined by
# LLM-JEPA; no separate predictor network is introduced.
export A4_JEPA_K=${A4_JEPA_K:-0}
export A4_JEPA_LAMBDA=${A4_JEPA_LAMBDA:-1.0}

# SIGReg uses the official LeJEPA Epps-Pulley implementation. The mix controls
# the balance inside the latent objective; CE remains active for generation.
export A4_JEPA_SIGREG_MIX=${A4_JEPA_SIGREG_MIX:-0.01}
export A4_JEPA_SIGREG_SLICES=${A4_JEPA_SIGREG_SLICES:-1024}
export A4_JEPA_SIGREG_POINTS=${A4_JEPA_SIGREG_POINTS:-17}

export A4_JEPA_NUM_EPOCHS=${A4_JEPA_NUM_EPOCHS:-2}
export A4_JEPA_MAX_LENGTH=${A4_JEPA_MAX_LENGTH:-2048}
export A4_JEPA_VIEW_MAX_LENGTH=${A4_JEPA_VIEW_MAX_LENGTH:-2048}
export A4_JEPA_COT_MAX_LENGTH=${A4_JEPA_COT_MAX_LENGTH:-512}
export A4_JEPA_TRAIN_BATCH_SIZE=${A4_JEPA_TRAIN_BATCH_SIZE:-4}
export A4_JEPA_EVAL_BATCH_SIZE=${A4_JEPA_EVAL_BATCH_SIZE:-4}
export A4_JEPA_GRAD_ACCUM=${A4_JEPA_GRAD_ACCUM:-1}
export A4_JEPA_LEARNING_RATE=${A4_JEPA_LEARNING_RATE:-2e-4}
export A4_JEPA_EVAL_FRACTION=${A4_JEPA_EVAL_FRACTION:-0.1}
export A4_JEPA_EARLY_STOPPING_PATIENCE=${A4_JEPA_EARLY_STOPPING_PATIENCE:-10}
export A4_JEPA_LAYOUT_SEED=${A4_JEPA_LAYOUT_SEED:-42}
export A4_JEPA_NO_ANSWER_AUG_PROB=${A4_JEPA_NO_ANSWER_AUG_PROB:-0.25}
export A4_JEPA_SMOKE=${A4_JEPA_SMOKE:-0}

if [[ "$A4_JEPA_SMOKE" == "1" ]]; then
    export A4_JEPA_MAX_STEPS=${A4_JEPA_MAX_STEPS:-2}
    export A4_JEPA_SMOKE_TRAIN_EXAMPLES=${A4_JEPA_SMOKE_TRAIN_EXAMPLES:-32}
    export A4_JEPA_SMOKE_DEV_EXAMPLES=${A4_JEPA_SMOKE_DEV_EXAMPLES:-16}
    echo "[*] Smoke mode: max_steps=$A4_JEPA_MAX_STEPS, separate -smoke adapter"
fi

if [[ ! -f "$SCRIPT_PATH" ]]; then
    echo "[!] JEPA script not found: $SCRIPT_PATH" >&2
    exit 1
fi

python - <<'PY'
import torch
import lejepa

# Exercise the exact GitHub API before torchrun loads one model per GPU.
sigreg = lejepa.multivariate.SlicingUnivariateTest(
    univariate_test=lejepa.univariate.EppsPulley(n_points=17),
    num_slices=4,
).cuda()
sigreg_value = sigreg(torch.randn(8, 16, device="cuda"))

print(
    f"[*] Preflight: torch={torch.__version__}, cuda={torch.version.cuda}, "
    f"available={torch.cuda.is_available()}, devices={torch.cuda.device_count()}, "
    f"lejepa={getattr(lejepa, '__version__', 'installed')}, "
    f"sigreg_test={sigreg_value.item():.6f}",
    flush=True,
)
if not torch.cuda.is_available() or torch.cuda.device_count() < 4:
    raise SystemExit("[!] This experiment expects all four GPUs of one Booster node.")
PY

echo "[*] Starting 4-GPU DDP JEPA experiment"
echo "[*] Script: $SCRIPT_PATH"
echo "[*] k=$A4_JEPA_K lambda=$A4_JEPA_LAMBDA sigreg_mix=$A4_JEPA_SIGREG_MIX"

torchrun \
    --standalone \
    --nnodes=1 \
    --nproc_per_node=4 \
    "$SCRIPT_PATH"

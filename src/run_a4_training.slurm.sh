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
#   pip install torch transformers datasets peft accelerate nltk bert_score
#
#   # 2. Pre-download EVERYTHING the compute node will need
#   #    (caches go on SCRATCH: HOME quota is small; note SCRATCH data
#   #     is purged after 40 days — slide 17)
#   export HF_HOME=$SCRATCH/hf_cache
#   export NLTK_DATA=$SCRATCH/nltk_data
#   huggingface-cli download HuggingFaceTB/SmolLM2-360M-Instruct
#   huggingface-cli download roberta-large           # needed by BERTScore
#   python -c "import nltk; [nltk.download(p) for p in ['punkt','punkt_tab','wordnet','omw-1.4']]"
#
#   # 3. The log folder MUST exist or the job dies silently (slide 29)
#   mkdir -p $HOME/mnlp_hw2/logs
#
# SUBMIT:    sbatch run_a4_training.slurm.sh
# MONITOR:   squeue --me        (budget: saldo -b ; 1 GPU hour = 8 CPU hours)
# CANCEL:    scancel <job_id>
# ============================================================================

#SBATCH --job-name=a4_smollm2_lora
#SBATCH --output=logs/a4_lora-%x-%j.out
#SBATCH --error=logs/a4_lora-%x-%j.err
#SBATCH -A <ACCOUNT_NAME>            # <-- project account (saldo -b to check)
#SBATCH -p boost_usr_prod            # booster partition (slide 24)
#SBATCH --time=04:00:00              # max 24:00:00 on boost_usr_prod
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1                 # 1x A100 64GB is plenty for a 360M model

# --- Modules (slide 28) ---
module load profile/deeplrn cuda/12.1

# --- Virtual environment ---
source $HOME/mnlp_hw2/.env/bin/activate

# --- All heavy caches on SCRATCH (slides 16-17) ---
export HF_HOME=$SCRATCH/hf_cache
export TRANSFORMERS_CACHE=$SCRATCH/hf_cache
export HUGGINGFACE_HUB_CACHE=$SCRATCH/hf_cache/hub
export HF_DATASETS_CACHE=$SCRATCH/hf_cache/datasets
export NLTK_DATA=$SCRATCH/nltk_data

# --- Compute nodes have NO internet (slides 9-10): fail fast instead of
#     hanging on download attempts. The script's preflight_checks() will
#     print exactly what is missing and how to fetch it on a login node. ---
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export WANDB_MODE=offline

# --- Optional: longer training than the quick 80-step default
#     (~500 steps ≈ 1 epoch with effective batch size 16) ---
# export A4_MAX_STEPS=500

# --- Run ---
python $HOME/mnlp_hw2/src/run_a4_training.py

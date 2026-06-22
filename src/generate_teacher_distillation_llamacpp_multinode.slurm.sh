#!/bin/bash
#SBATCH -A IscrC_MNLP26
#SBATCH -p boost_usr_prod
#SBATCH --qos=boost_qos_dbg
#SBATCH --job-name=mimo_gguf
#SBATCH --nodes=8
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=00:30:00
#SBATCH --output=/leonardo_scratch/large/userexternal/lzualdi0/mnlp_hw2/logs/%x-%j.out
#SBATCH --error=/leonardo_scratch/large/userexternal/lzualdi0/mnlp_hw2/logs/%x-%j.err

set -euo pipefail

PROJECT_DIR=${PROJECT_DIR:-$HOME/mnlp_hw2}
cd "$PROJECT_DIR"

module purge
module load profile/deeplrn gcc/12 cuda/12.2 nccl/2.22.3-1--gcc--12.2.0-cuda-12.2-spack0.22
LD_LIBRARY_PATH=$(printf "%s" "${LD_LIBRARY_PATH:-}" | tr ':' '\n' | grep -vE 'cuda-stubs|/lib64/stubs$' | paste -sd ':' -)
NCCL_LIB=$(find ${NCCL_HOME:-/leonardo/prod} -name "libnccl.so.2*" 2>/dev/null | head -n 1)
if [ -z "$NCCL_LIB" ]; then
    echo "[!] libnccl.so.2 was not found after loading the NCCL module."
    exit 1
fi
NCCL_LIB_DIR=$(dirname "$NCCL_LIB")
export LD_LIBRARY_PATH="$NCCL_LIB_DIR:${LD_LIBRARY_PATH:-}"
echo "[*] NCCL lib:           $NCCL_LIB"
echo "[*] LD_LIBRARY_PATH:    $LD_LIBRARY_PATH"

GGUF_DIR=${GGUF_DIR:-$SCRATCH/mnlp_hw2/models/gguf/mimo}
GGUF_QUANT=${GGUF_QUANT:-Q4_K_M}
LLAMA_SERVER_BIN=${LLAMA_SERVER_BIN:-$SCRATCH/mnlp_hw2/llama.cpp/build/bin/llama-server}
LLAMA_PORT=${LLAMA_PORT:-30000}
LLAMA_CTX=${LLAMA_CTX:-4096}
LLAMA_N_GPU_LAYERS=${LLAMA_N_GPU_LAYERS:-999}
LLAMA_PARALLEL=${LLAMA_PARALLEL:-1}
LLAMA_BATCH=${LLAMA_BATCH:-512}
LLAMA_UBATCH=${LLAMA_UBATCH:-128}
TEACHER_NUM_SHARDS=${TEACHER_NUM_SHARDS:-${SLURM_JOB_NUM_NODES:-8}}
SHARD_START=${SHARD_START:-0}
SHARDS_PER_JOB=${SHARDS_PER_JOB:-${SLURM_JOB_NUM_NODES:-8}}
SHARD_END=$((SHARD_START + SHARDS_PER_JOB - 1))
MERGE_SHARDS=${MERGE_SHARDS:-auto}
RANKINGS_PATH=${RANKINGS_PATH:-$PROJECT_DIR/output/json/Better_Than_C-3PO-train-all-MiniLM-L6-v2-mnrl.jsonl}
OPENAI_CONCURRENCY=${OPENAI_CONCURRENCY:-1}
OUTPUT_STEM=${OUTPUT_STEM:-Better_Than_C-3PO-train-mimo-v2-flash-${GGUF_QUANT}-llamacpp-teacher-reasoning-answer-v2}
LOG_DIR=${LOG_DIR:-${SCRATCH:-$PROJECT_DIR}/mnlp_hw2/logs}

export HF_HOME=${HF_HOME:-$SCRATCH/hf_cache}
export HUGGINGFACE_HUB_CACHE=${HUGGINGFACE_HUB_CACHE:-$SCRATCH/hf_cache/hub}
export HF_DATASETS_CACHE=${HF_DATASETS_CACHE:-$SCRATCH/hf_cache/datasets}
export TOKENIZERS_PARALLELISM=false
mkdir -p "$LOG_DIR" "$PROJECT_DIR/output/json/teacher_shards" "$HF_HOME" "$HF_DATASETS_CACHE"

if [ ! -x "$LLAMA_SERVER_BIN" ]; then
    if command -v llama-server >/dev/null 2>&1; then
        LLAMA_SERVER_BIN=$(command -v llama-server)
    else
        echo "[!] llama-server not found."
        echo "[!] Build llama.cpp first, for example:"
        echo "    mkdir -p $SCRATCH/mnlp_hw2"
        echo "    cd $SCRATCH/mnlp_hw2"
        echo "    git clone https://github.com/ggml-org/llama.cpp.git"
        echo "    cd llama.cpp"
        echo "    cmake -B build -DGGML_CUDA=ON"
        echo "    cmake --build build -j --target llama-server"
        exit 1
    fi
fi

GGUF_MODEL=$(find "$GGUF_DIR" -type f \( \
    -name "*${GGUF_QUANT}*00001-of-*.gguf" -o \
    -name "*${GGUF_QUANT}*.gguf" \
\) | sort | head -n 1)

if [ -z "$GGUF_MODEL" ]; then
    echo "[!] No GGUF model for quant $GGUF_QUANT found under $GGUF_DIR."
    echo "[!] Download it with:"
    echo "    mkdir -p $GGUF_DIR"
    echo "    hf download bartowski/XiaomiMiMo_MiMo-V2-Flash-GGUF \\"
    echo "      --include \"XiaomiMiMo_MiMo-V2-Flash-${GGUF_QUANT}/*\" \\"
    echo "      --local-dir $GGUF_DIR"
    exit 1
fi

if [ "$SHARD_START" -lt 0 ] || [ "$SHARDS_PER_JOB" -lt 1 ] || [ "$SHARD_END" -ge "$TEACHER_NUM_SHARDS" ]; then
    echo "[!] Invalid shard window: SHARD_START=$SHARD_START SHARDS_PER_JOB=$SHARDS_PER_JOB TEACHER_NUM_SHARDS=$TEACHER_NUM_SHARDS"
    exit 1
fi

if [ "$MERGE_SHARDS" = "auto" ]; then
    if [ "$SHARD_START" -eq 0 ] && [ "$SHARDS_PER_JOB" -eq "$TEACHER_NUM_SHARDS" ]; then
        MERGE_SHARDS=1
    else
        MERGE_SHARDS=0
    fi
fi

echo "[*] llama.cpp GGUF multi-node teacher generation"
echo "[*] Nodes allocated:    ${SLURM_JOB_NUM_NODES:-unknown}"
echo "[*] Shards:             $TEACHER_NUM_SHARDS"
echo "[*] Shard window:       $SHARD_START..$SHARD_END"
echo "[*] Merge shards:       $MERGE_SHARDS"
echo "[*] GGUF quant:         $GGUF_QUANT"
echo "[*] GGUF model:         $GGUF_MODEL"
echo "[*] llama-server:       $LLAMA_SERVER_BIN"
echo "[*] llama port:         $LLAMA_PORT"
echo "[*] ctx/n_gpu_layers:   $LLAMA_CTX / $LLAMA_N_GPU_LAYERS"
echo "[*] batch/ubatch:       $LLAMA_BATCH / $LLAMA_UBATCH"
echo "[*] parallel:           $LLAMA_PARALLEL"
echo "[*] client concurrency: $OPENAI_CONCURRENCY"
echo "[*] Rankings:           $RANKINGS_PATH"
if [ -n "${TEACHER_LIMIT:-}" ]; then
    echo "[*] Smoke-test limit per shard after sharding: $TEACHER_LIMIT"
fi

run_shard() {
    local shard_index="$1"
    local output_path="$PROJECT_DIR/output/json/teacher_shards/${OUTPUT_STEM}-shard-${shard_index}-of-${TEACHER_NUM_SHARDS}.jsonl"
    local server_log="$LOG_DIR/llamacpp-shard-${shard_index}-of-${TEACHER_NUM_SHARDS}.log"
    local server_url="http://127.0.0.1:${LLAMA_PORT}"

    echo "[*] Starting llama.cpp shard ${shard_index}/${TEACHER_NUM_SHARDS} on $(hostname)"
    cd "$PROJECT_DIR"
    module purge
    module load profile/deeplrn gcc/12 cuda/12.2 nccl/2.22.3-1--gcc--12.2.0-cuda-12.2-spack0.22
    LD_LIBRARY_PATH=$(printf "%s" "${LD_LIBRARY_PATH:-}" | tr ':' '\n' | grep -vE 'cuda-stubs|/lib64/stubs$' | paste -sd ':' -)
    NCCL_LIB=$(find ${NCCL_HOME:-/leonardo/prod} -name "libnccl.so.2*" 2>/dev/null | head -n 1)
    if [ -z "$NCCL_LIB" ]; then
        echo "[!] libnccl.so.2 was not found after loading the NCCL module."
        exit 1
    fi
    NCCL_LIB_DIR=$(dirname "$NCCL_LIB")
    export LD_LIBRARY_PATH="$NCCL_LIB_DIR:${LD_LIBRARY_PATH:-}"
    echo "[*] Worker NCCL lib: $NCCL_LIB"
    ldd "$LLAMA_SERVER_BIN" | grep -E "nccl|cuda" || true

    if [ -f "$PROJECT_DIR/.venv/bin/activate" ]; then
        source "$PROJECT_DIR/.venv/bin/activate"
    else
        echo "[!] Missing virtualenv: $PROJECT_DIR/.venv"
        exit 1
    fi

    "$LLAMA_SERVER_BIN" \
        --model "$GGUF_MODEL" \
        --host 127.0.0.1 \
        --port "$LLAMA_PORT" \
        --ctx-size "$LLAMA_CTX" \
        --n-gpu-layers "$LLAMA_N_GPU_LAYERS" \
        --split-mode layer \
        --main-gpu 0 \
        --parallel "$LLAMA_PARALLEL" \
        --batch-size "$LLAMA_BATCH" \
        --ubatch-size "$LLAMA_UBATCH" \
        --no-webui \
        > "$server_log" 2>&1 &
    local server_pid=$!

    cleanup() {
        kill "$server_pid" 2>/dev/null || true
        wait "$server_pid" 2>/dev/null || true
    }
    trap cleanup EXIT

    extra_args=()
    if [ -n "${TEACHER_LIMIT:-}" ]; then
        extra_args+=(--limit "$TEACHER_LIMIT")
    fi

    python -u "$PROJECT_DIR/src/generate_teacher_distillation_sglang.py" \
        --dataset "$PROJECT_DIR/data/hw2_dataset" \
        --split train \
        --rankings "$RANKINGS_PATH" \
        --model "mimo-v2-flash-${GGUF_QUANT}-gguf" \
        --teacher-backend llamacpp \
        --server-url "$server_url" \
        --endpoint completions \
        --output "$output_path" \
        --num-shards "$TEACHER_NUM_SHARDS" \
        --shard-index "$shard_index" \
        --concurrency "$OPENAI_CONCURRENCY" \
        --max-new-tokens 128 \
        --temperature 0.0 \
        --top-p 1.0 \
        --stop $'\n\n' \
        --request-timeout 600 \
        --server-timeout 2400 \
        --progress-interval 100 \
        --resume \
        --require-reasoning \
        "${extra_args[@]}"

    cleanup
    trap - EXIT
    echo "[*] Finished llama.cpp shard ${shard_index}/${TEACHER_NUM_SHARDS} on $(hostname)"
}

export PROJECT_DIR GGUF_DIR GGUF_QUANT GGUF_MODEL LLAMA_SERVER_BIN LLAMA_PORT
export LLAMA_CTX LLAMA_N_GPU_LAYERS LLAMA_PARALLEL LLAMA_BATCH LLAMA_UBATCH
export TEACHER_NUM_SHARDS SHARD_START SHARDS_PER_JOB SHARD_END MERGE_SHARDS
export RANKINGS_PATH OPENAI_CONCURRENCY OUTPUT_STEM LOG_DIR
export HF_HOME HUGGINGFACE_HUB_CACHE HF_DATASETS_CACHE TOKENIZERS_PARALLELISM
export LD_LIBRARY_PATH
export TEACHER_LIMIT="${TEACHER_LIMIT:-}"

RUN_SHARD_DEF=$(declare -f run_shard)
for shard_index in $(seq "$SHARD_START" "$SHARD_END"); do
    srun \
        --export=ALL,PROJECT_DIR,GGUF_DIR,GGUF_QUANT,GGUF_MODEL,LLAMA_SERVER_BIN,LLAMA_PORT,LLAMA_CTX,LLAMA_N_GPU_LAYERS,LLAMA_PARALLEL,LLAMA_BATCH,LLAMA_UBATCH,TEACHER_NUM_SHARDS,SHARD_START,SHARDS_PER_JOB,SHARD_END,MERGE_SHARDS,RANKINGS_PATH,OPENAI_CONCURRENCY,OUTPUT_STEM,LOG_DIR,HF_HOME,HUGGINGFACE_HUB_CACHE,HF_DATASETS_CACHE,TOKENIZERS_PARALLELISM,LD_LIBRARY_PATH,TEACHER_LIMIT,SCRATCH \
        --exclusive --nodes=1 --ntasks=1 --gres=gpu:4 \
        bash -lc "$RUN_SHARD_DEF; run_shard $shard_index" &
done

wait
echo "[*] All llama.cpp shards completed."

if [ "$MERGE_SHARDS" != "1" ]; then
    echo "[*] Merge skipped for partial shard window."
    echo "[*] After all shard windows complete, merge with:"
    echo "    python -u $PROJECT_DIR/src/merge_teacher_shards.py \\"
    echo "      --pattern '$PROJECT_DIR/output/json/teacher_shards/${OUTPUT_STEM}-shard-*-of-${TEACHER_NUM_SHARDS}.jsonl' \\"
    echo "      --output '$PROJECT_DIR/output/json/${OUTPUT_STEM}.jsonl' \\"
    echo "      --expected-rows 6800"
    exit 0
fi

if [ -f "$PROJECT_DIR/.venv/bin/activate" ]; then
    source "$PROJECT_DIR/.venv/bin/activate"
else
    echo "[!] Missing virtualenv: $PROJECT_DIR/.venv"
    exit 1
fi

MERGED_OUTPUT="$PROJECT_DIR/output/json/${OUTPUT_STEM}.jsonl"
SHARD_PATTERN="$PROJECT_DIR/output/json/teacher_shards/${OUTPUT_STEM}-shard-*-of-${TEACHER_NUM_SHARDS}.jsonl"
EXPECTED_ROWS=${EXPECTED_ROWS:-6800}
if [ -n "${TEACHER_LIMIT:-}" ]; then
    EXPECTED_ROWS=$((TEACHER_LIMIT * TEACHER_NUM_SHARDS))
fi

python -u "$PROJECT_DIR/src/merge_teacher_shards.py" \
    --pattern "$SHARD_PATTERN" \
    --output "$MERGED_OUTPUT" \
    --expected-rows "$EXPECTED_ROWS"

echo "[*] Merged teacher labels: $MERGED_OUTPUT"
echo "[*] Filtering is intentionally not run here. Inspect merge statistics first."

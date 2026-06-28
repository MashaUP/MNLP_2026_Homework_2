#!/bin/bash
# Submit one independent RAGAS job per system on the shared 200-query subset.

set -euo pipefail

PROJECT_DIR=${PROJECT_DIR:-$HOME/mnlp_hw2}
SLURM_SCRIPT=${RAGAS_SLURM_SCRIPT:-$PROJECT_DIR/src/run_ragas_evaluation_slurm.sh}
WALLTIME=${RAGAS_JOB_WALLTIME:-03:00:00}

if [[ ! -f "$SLURM_SCRIPT" ]]; then
    echo "[!] Missing RAGAS Slurm script: $SLURM_SCRIPT" >&2
    exit 1
fi

cd "$PROJECT_DIR"

RUN_SPECS=(
    "qwen06b_rag=output/json/Better_Than_C-3PO-all-test-qwen-rag.jsonl"
    "smollm2_rag=output/json/Better_Than_C-3PO-all-test-smollm2-rag.jsonl"
    "smollm2_fewshot=output/json/Better_Than_C-3PO-all-test-smollm2-fewshot.jsonl"
    "smollm2_wikidata=output/json/Better_Than_C-3PO-all-test-smollm2-wikidata.jsonl"
    "qwen17b_prefinetune=output/json/Better_Than_C-3PO-all-test-qwen3-1.7b-prefinetune-rag.jsonl"
    "qwen17b_ft_gold_answer=output/json/Better_Than_C-3PO-all-test-qwen3-1.7b-gold-answer.jsonl"
    "qwen17b_ft_gold_thinking=output/json/Better_Than_C-3PO-all-test-qwen3-1.7b-gold-thinking.jsonl"
    "qwen17b_ft_teacher_only=output/json/Better_Than_C-3PO-all-test-qwen3-1.7b-qwen3-1.7b-teacher-only.jsonl"
)

# These exported values are inherited by sbatch. Avoid passing RAGAS_METRICS
# through --export because its comma-separated value would be parsed by Slurm.
export RAGAS_LIMIT=0
export RAGAS_METRICS=faithfulness,response_relevancy,context_precision,context_recall
export RAGAS_SUBSET_FILE=$PROJECT_DIR/output/json/Better_Than_C-3PO-judge-subset-qwen3-rag.jsonl

echo "[*] Submitting ${#RUN_SPECS[@]} independent RAGAS jobs"
echo "[*] Shared subset: $RAGAS_SUBSET_FILE"
echo "[*] Metrics: $RAGAS_METRICS"
echo "[*] Walltime per job: $WALLTIME"

for spec in "${RUN_SPECS[@]}"; do
    name=${spec%%=*}
    prediction_path=${spec#*=}
    if [[ ! -s "$PROJECT_DIR/$prediction_path" ]]; then
        echo "[!] Missing prediction file for $name: $PROJECT_DIR/$prediction_path" >&2
        exit 1
    fi

    export RAGAS_RUNS=$spec
    job_id=$(sbatch \
        --parsable \
        --job-name="ragas_${name}" \
        --time="$WALLTIME" \
        "$SLURM_SCRIPT")
    printf '%-28s %s\n' "$name" "$job_id"
done

unset RAGAS_RUNS RAGAS_LIMIT RAGAS_METRICS RAGAS_SUBSET_FILE

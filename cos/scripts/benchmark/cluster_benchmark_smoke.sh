#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
MAIN_SCRIPT="$SCRIPT_DIR/cluster_benchmark_main.sh"
COS_ROOT=$(cd "$SCRIPT_DIR/../.." && pwd)

if [[ ! -f "$MAIN_SCRIPT" ]]; then
    echo "missing main benchmark script: $MAIN_SCRIPT" >&2
    exit 1
fi

export DCD_BENCHMARK_DATASETS="${DCD_BENCHMARK_DATASETS:-gsm8k}"
export DCD_BENCHMARK_METHODS="${DCD_BENCHMARK_METHODS:-sglang_large sglang_small sglang_eagle sglang_cd sglang_ngram_dcd sglang_dcd sglang_dcd_full sglang_scd sglang_cos}"
export DCD_BENCHMARK_ALPHAS="${DCD_BENCHMARK_ALPHAS:-0.1}"
export DCD_BENCHMARK_DRAFT_TOKENS="${DCD_BENCHMARK_DRAFT_TOKENS:-5}"
export DCD_BENCHMARK_TEMPERATURES="${DCD_BENCHMARK_TEMPERATURES:-0}"
export DCD_BENCHMARK_REPEAT_RUNS="${DCD_BENCHMARK_REPEAT_RUNS:-1}"
export DCD_BENCHMARK_DATASET_SIZE="${DCD_BENCHMARK_DATASET_SIZE:-tiny}"
export DCD_BENCHMARK_OUTPUT_DIR="${DCD_BENCHMARK_OUTPUT_DIR:-$COS_ROOT/results/cluster_benchmark_smoke}"
export DCD_BENCHMARK_MODEL_KEYS="${DCD_BENCHMARK_MODEL_KEYS:-llama}"

exec "$MAIN_SCRIPT" "$@"

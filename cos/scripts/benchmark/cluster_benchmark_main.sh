#!/usr/bin/env bash

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "$SCRIPT_DIR/../release_common.sh"

set -u
set -o pipefail

show_usage() {
    cat <<'EOF'
Usage:
  ./cluster_benchmark_main.sh [submit] [--dry-run] [--skip-existing]

Modes:
  local                  Run jobs in the current machine (default)
  submit                 Submit jobs through the configured cluster command

Key environment variables:
    DCD_BENCHMARK_DATASETS         Space-separated datasets (default: gsm8k humaneval mmlu cnndm)
    DCD_BENCHMARK_METHODS          Space-separated methods (default: sglang_large sglang_small sglang_eagle sglang_cd sglang_ngram_dcd sglang_dcd sglang_dcd_full sglang_scd sglang_cos)
    DCD_BENCHMARK_ALPHAS           Space-separated alphas (default: 0.1)
    DCD_BENCHMARK_DRAFT_TOKENS     Space-separated draft token counts (default: 5)
    DCD_BENCHMARK_TEMPERATURES     Space-separated temperatures (default: 0)
    DCD_BENCHMARK_REPEAT_RUNS      Repeat count per setting (default: 3)
    DCD_BENCHMARK_DATASET_SIZE     Dataset size preset (default: small)
    DCD_BENCHMARK_OUTPUT_DIR       Output directory (default: <cos_root>/results/cluster_benchmark_main)
  DCD_BENCHMARK_MODEL_KEYS       Exact model keys to keep, e.g. "llama qwen8-2B"
  MODEL_FILTER                   Substring filter applied after model-key selection
  DATASET_FILTER                 Substring filter for datasets
  METHOD_FILTER                  Substring filter for methods
  ALPHA_FILTER                   Exact alpha filter
  DCD_CLUSTER_GPU_COUNT          GPU count passed to the cluster submit command (default: 1)
  DCD_CLUSTER_WORK_DIR           Working directory on the target machine (default: cos root)
  DCD_CLUSTER_SHELL_INIT         Optional shell init file to source before activation
  DCD_CLUSTER_CONDA_SH           Optional conda.sh path
  DCD_CLUSTER_CONDA_ENV          Optional Conda env name; otherwise use the active Python
  DCD_CLUSTER_CUDA_HOME          Optional CUDA_HOME override
  DCD_CLUSTER_SUBMIT_SCRIPT      Optional submit helper to source in submit mode
  DCD_CLUSTER_SUBMIT_CMD         Submit command name (default: rji)
EOF
}

load_array_from_env() {
    local env_name="$1"
    local -n arr_ref="$2"
    shift 2

    if [[ -n "${!env_name:-}" ]]; then
        IFS=' ' read -r -a arr_ref <<< "${!env_name}"
    else
        arr_ref=("$@")
    fi
}

contains_exact() {
    local needle="$1"
    shift
    local item

    for item in "$@"; do
        if [[ "$item" == "$needle" ]]; then
            return 0
        fi
    done

    return 1
}

RUN_MODE="local"
DRY_RUN=0
SKIP_EXISTING=0

for arg in "$@"; do
    case "$arg" in
        submit|--submit|-s)
            RUN_MODE="submit"
            ;;
        --dry-run|-n)
            DRY_RUN=1
            ;;
        --skip-existing|--skip)
            SKIP_EXISTING=1
            ;;
        local|--local|-l)
            RUN_MODE="local"
            ;;
        --help|-h)
            show_usage
            exit 0
            ;;
        *)
            echo "unknown argument: $arg" >&2
            show_usage >&2
            exit 1
            ;;
    esac
done

COS_ROOT=$DCD_COS_ROOT
CLUSTER_WORK_DIR=${DCD_CLUSTER_WORK_DIR:-$COS_ROOT}
CLUSTER_SHELL_INIT=${DCD_CLUSTER_SHELL_INIT:-}
CLUSTER_CONDA_SH=${DCD_CLUSTER_CONDA_SH:-}
CLUSTER_CONDA_ENV=${DCD_CLUSTER_CONDA_ENV:-}
CLUSTER_CUDA_HOME=${DCD_CLUSTER_CUDA_HOME:-}
CLUSTER_SUBMIT_SCRIPT=${DCD_CLUSTER_SUBMIT_SCRIPT:-}
CLUSTER_SUBMIT_CMD=${DCD_CLUSTER_SUBMIT_CMD:-rji}
GPU_COUNT=${DCD_CLUSTER_GPU_COUNT:-1}

MODEL_PAIRS=(
    "llama|meta-llama/Llama-3.1-8B-Instruct|yuhuili/EAGLE3-LLaMA3.1-Instruct-8B|meta-llama/Llama-3.2-1B-Instruct"
    "qwen8-2B|Qwen/Qwen3-8B|Tengyunw/qwen3_8b_eagle3|Qwen/Qwen3-1.7B"
    "llama-8b-instruct-and-base|meta-llama/Llama-3.1-8B-Instruct|yuhuili/EAGLE3-LLaMA3.1-Instruct-8B|meta-llama/Llama-3.1-8B"
)

load_array_from_env DCD_BENCHMARK_DATASETS DATASETS gsm8k humaneval mmlu cnndm
load_array_from_env DCD_BENCHMARK_METHODS METHODS sglang_large sglang_small sglang_eagle sglang_cd sglang_ngram_dcd sglang_dcd sglang_dcd_full sglang_scd sglang_cos
load_array_from_env DCD_BENCHMARK_ALPHAS ALPHAS 0.1
load_array_from_env DCD_BENCHMARK_DRAFT_TOKENS DRAFT_TOKENS 5
load_array_from_env DCD_BENCHMARK_TEMPERATURES TEMPERATURES 0
load_array_from_env DCD_BENCHMARK_MODEL_KEYS MODEL_KEYS

DATASET_SIZE=${DCD_BENCHMARK_DATASET_SIZE:-small}
REPEAT_RUNS=${DCD_BENCHMARK_REPEAT_RUNS:-3}
OUTPUT_DIR=${DCD_BENCHMARK_OUTPUT_DIR:-$COS_ROOT/results/cluster_benchmark_main}

TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
LOG_DIR="$OUTPUT_DIR/logs_${TIMESTAMP}"

RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m'

log_info() { echo -e "${BLUE}[INFO]${NC} $1"; }
log_success() { echo -e "${GREEN}[SUCCESS]${NC} $1"; }
log_warn() { echo -e "${YELLOW}[WARN]${NC} $1"; }
log_error() { echo -e "${RED}[ERROR]${NC} $1"; }

parse_model_pair() {
    local pair="$1"
    IFS='|' read -r MODEL_NAME LARGE_MODEL EAGLE_MODEL SMALL_MODEL <<< "$pair"
}

is_supported_method() {
    case "$1" in
        sglang_large|sglang_small|sglang_eagle|sglang_cd|sglang_ngram_dcd|sglang_dcd|sglang_dcd_full|sglang_scd|sglang_cos)
            return 0
            ;;
        *)
            return 1
            ;;
    esac
}

should_skip() {
    local dataset="$1"
    local model_name="$2"
    local method="$3"
    local alpha="$4"

    if [[ ${#MODEL_KEYS[@]} -gt 0 ]] && ! contains_exact "$model_name" "${MODEL_KEYS[@]}"; then
        return 0
    fi

    if [[ -n "${DATASET_FILTER:-}" && "$dataset" != *"$DATASET_FILTER"* ]]; then
        return 0
    fi

    if [[ -n "${MODEL_FILTER:-}" && "$model_name" != *"$MODEL_FILTER"* ]]; then
        return 0
    fi

    if [[ -n "${METHOD_FILTER:-}" && "$method" != *"$METHOD_FILTER"* ]]; then
        return 0
    fi

    if [[ -n "${ALPHA_FILTER:-}" && "$alpha" != "$ALPHA_FILTER" ]]; then
        return 0
    fi

    return 1
}

has_existing_result() {
    local job_name="$1"
    local job_prefix="${job_name%_[0-9]*_[0-9]*}"
    compgen -G "$OUTPUT_DIR/session_${job_prefix}_*.json" >/dev/null
}

generate_env_init() {
    local conda_sh="$CLUSTER_CONDA_SH"
    local pythonpath_value="$PYTHONPATH"

    if [[ -n "$CLUSTER_CONDA_ENV" && -z "$conda_sh" ]]; then
        conda_sh=$(dcd_find_default_conda_sh || true)
    fi

    cat <<ENVEOF
if [[ -n "$CLUSTER_SHELL_INIT" ]]; then
    if [[ ! -f "$CLUSTER_SHELL_INIT" ]]; then
        echo "missing DCD_CLUSTER_SHELL_INIT: $CLUSTER_SHELL_INIT" >&2
        exit 1
    fi
    source "$CLUSTER_SHELL_INIT"
fi

if [[ -n "$CLUSTER_CONDA_ENV" && -n "$conda_sh" ]]; then
    source "$conda_sh"
    set +u
    conda activate "$CLUSTER_CONDA_ENV"
    set -u
elif [[ -n "$CLUSTER_CONDA_ENV" ]]; then
    echo "unable to locate conda.sh for DCD_CLUSTER_CONDA_ENV=$CLUSTER_CONDA_ENV" >&2
    exit 1
elif ! command -v python >/dev/null 2>&1; then
    echo "python is not on PATH; activate the DCD environment first" >&2
    exit 1
fi

if [[ -n "$CLUSTER_CUDA_HOME" ]]; then
    export CUDA_HOME="$CLUSTER_CUDA_HOME"
    export CUDA_PATH="$CLUSTER_CUDA_HOME"
    export PATH="$CLUSTER_CUDA_HOME/bin:$PATH"
    export LD_LIBRARY_PATH="$CLUSTER_CUDA_HOME/lib64:$LD_LIBRARY_PATH"
fi

export SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN=1
export PYTHONPATH="$pythonpath_value"
cd "$CLUSTER_WORK_DIR"
ENVEOF
}

generate_test_cmd() {
    local method="$1"
    local dataset="$2"
    local large_model="$3"
    local eagle_model="$4"
    local small_model="$5"
    local alpha="$6"
    local draft_tokens="$7"
    local job_name="$8"
    local temperature="$9"

    local cmd="python \"$COS_ROOT/main_dataset_sglang.py\" \\"$'\n'
    cmd+="    dataset.name=$dataset \\"$'\n'
    cmd+="    dataset.size=$DATASET_SIZE \\"$'\n'
    cmd+="    report_dir=$OUTPUT_DIR \\"$'\n'
    cmd+="    session_name=$job_name \\"$'\n'

    case "$method" in
        sglang_large)
            cmd+="    method=sglang_large \\"$'\n'
            cmd+="    method.model=\"$large_model\" \\"$'\n'
            cmd+="    method.generate.temperature=$temperature"
            ;;
        sglang_small)
            cmd+="    method=sglang_small \\"$'\n'
            cmd+="    method.model=\"$small_model\" \\"$'\n'
            cmd+="    method.generate.temperature=$temperature"
            ;;
        sglang_eagle)
            cmd+="    method=sglang_eagle \\"$'\n'
            cmd+="    method.model=\"$large_model\" \\"$'\n'
            cmd+="    method.draft_model=\"$eagle_model\" \\"$'\n'
            cmd+="    method.generate.temperature=$temperature"
            ;;
        sglang_cd)
            cmd+="    method=sglang_cd \\"$'\n'
            cmd+="    method.model=\"$large_model\" \\"$'\n'
            cmd+="    method.small_model=\"$small_model\" \\"$'\n'
            cmd+="    method.generate.temperature=$temperature \\"$'\n'
            cmd+="    method.alpha=$alpha"
            ;;
        sglang_ngram_dcd)
            cmd+="    method=sglang_ngram_dcd \\"$'\n'
            cmd+="    method.model=\"$large_model\" \\"$'\n'
            cmd+="    method.small_model=\"$small_model\" \\"$'\n'
            cmd+="    method.generate.temperature=$temperature \\"$'\n'
            cmd+="    method.alpha=$alpha"
            ;;
        sglang_dcd|sglang_dcd_full)
            cmd+="    method=$method \\"$'\n'
            cmd+="    method.model=\"$large_model\" \\"$'\n'
            cmd+="    method.draft_model=\"$eagle_model\" \\"$'\n'
            cmd+="    method.small_model=\"$small_model\" \\"$'\n'
            cmd+="    method.generate.temperature=$temperature \\"$'\n'
            cmd+="    method.alpha=$alpha"
            ;;
        sglang_scd|sglang_cos)
            cmd+="    method=$method \\"$'\n'
            cmd+="    method.model=\"$large_model\" \\"$'\n'
            cmd+="    method.small_model=\"$small_model\" \\"$'\n'
            cmd+="    method.generate.temperature=$temperature \\"$'\n'
            cmd+="    method.alpha=$alpha"
            ;;
        *)
            log_error "unsupported method in generate_test_cmd: $method"
            exit 1
            ;;
    esac

    if [[ -n "$draft_tokens" ]]; then
        local num_draft_tokens=$((draft_tokens + 1))
        case "$method" in
            sglang_eagle)
                cmd+=" \\"$'\n'
                cmd+="    method.llm.speculative_num_draft_tokens=$num_draft_tokens \\"$'\n'
                cmd+="    method.llm.speculative_num_steps=$draft_tokens"
                ;;
            sglang_dcd)
                cmd+=" \\"$'\n'
                cmd+="    method.llm.speculative_num_draft_tokens=$num_draft_tokens \\"$'\n'
                cmd+="    method.llm.speculative_num_steps=$draft_tokens"
                ;;
            sglang_dcd_full)
                cmd+=" \\"$'\n'
                cmd+="    method.llm.speculative_num_steps=$draft_tokens"
                ;;
            sglang_ngram_dcd)
                cmd+=" \\"$'\n'
                cmd+="    method.llm.speculative_num_draft_tokens=$draft_tokens"
                ;;
            sglang_scd)
                cmd+=" \\"$'\n'
                cmd+="    +method.llm.speculative_num_draft_tokens=$num_draft_tokens \\"$'\n'
                cmd+="    +method.llm.speculative_eagle_topk=1 \\"$'\n'
                cmd+="    method.llm.speculative_num_steps=$draft_tokens"
                ;;
            sglang_cos)
                cmd+=" \\"$'\n'
                cmd+="    method.llm.speculative_num_draft_tokens=$num_draft_tokens \\"$'\n'
                cmd+="    method.llm.speculative_num_steps=$draft_tokens"
                ;;
        esac
    fi

    echo "$cmd"
}

run_or_submit() {
    local job_name="$1"
    local test_cmd="$2"
    local log_file="$3"
    local rc

    local runtime_log="$LOG_DIR/${job_name}_runtime.log"
    local output_log="$OUTPUT_DIR/${job_name}.log"
    local full_cmd="$(generate_env_init)"$'\n\n'

    full_cmd+="OUTPUT_LOG=\"$output_log\""$'\n'
    full_cmd+="{"$'\n'
    full_cmd+="echo '=========================================='"$'\n'
    full_cmd+="echo 'task: $job_name'"$'\n'
    full_cmd+="echo \"time: \$(date)\""$'\n'
    full_cmd+="echo \"host: \$(hostname)\""$'\n'
    full_cmd+="echo '=========================================='"$'\n'
    full_cmd+="echo ''"$'\n'
    full_cmd+="echo 'command:'"$'\n'
    full_cmd+="echo '$test_cmd'"$'\n'
    full_cmd+="echo ''"$'\n'
    full_cmd+="$test_cmd"$'\n'
    full_cmd+="EXIT_CODE=\$?"$'\n'
    full_cmd+="echo ''"$'\n'
    full_cmd+="echo 'exit_code: '\$EXIT_CODE"$'\n'
    full_cmd+="echo \"finished: \$(date)\""$'\n'
    full_cmd+="exit \$EXIT_CODE"$'\n'
    full_cmd+="} 2>&1 | tee \"\$OUTPUT_LOG\""$'\n'
    full_cmd+="exit \${PIPESTATUS[0]}"

    if [[ "$RUN_MODE" == "submit" ]]; then
        if [[ "$DRY_RUN" -eq 1 ]]; then
            log_info "[DRY-RUN] submit job: $job_name"
            echo "----------------------------------------"
            echo "$test_cmd"
            echo "----------------------------------------"
            echo ""
            return
        fi

        log_info "submit job: $job_name"
        log_info "  runtime log: $runtime_log"
        {
            echo "========================================="
            echo "job_name: $job_name"
            echo "submit_time: $(date)"
            echo "runtime_log: $runtime_log"
            echo "command:"
            echo "$test_cmd"
            echo "========================================="
        } >> "$log_file"
        "$CLUSTER_SUBMIT_CMD" "$GPU_COUNT" "$job_name" bash -c "$full_cmd" 2>&1 | tee -a "$runtime_log" &
        sleep 10
        return
    fi

    if [[ "$DRY_RUN" -eq 1 ]]; then
        log_info "[DRY-RUN] local job: $job_name"
        echo "----------------------------------------"
        echo "$test_cmd"
        echo "----------------------------------------"
        echo ""
        return
    fi

    log_info "local job: $job_name"
    echo "----------------------------------------"
    bash -c "$full_cmd" 2>&1 | tee -a "$log_file"
    rc=${PIPESTATUS[0]}
    echo "----------------------------------------"
    if [[ $rc -ne 0 ]]; then
        log_error "job failed: $job_name"
        exit "$rc"
    fi
    return "$rc"
}

for method in "${METHODS[@]}"; do
    if ! is_supported_method "$method"; then
        log_error "unsupported benchmark method: $method"
        exit 1
    fi
done

mkdir -p "$OUTPUT_DIR" "$LOG_DIR"
cp "$0" "$LOG_DIR/$(basename "$0" .sh)_${TIMESTAMP}.sh"

if [[ "$RUN_MODE" == "submit" ]]; then
    if [[ -n "$CLUSTER_SUBMIT_SCRIPT" ]]; then
        if [[ -f "$CLUSTER_SUBMIT_SCRIPT" ]]; then
            source "$CLUSTER_SUBMIT_SCRIPT"
            log_success "loaded cluster submit script: $CLUSTER_SUBMIT_SCRIPT"
        else
            log_error "missing cluster submit script: $CLUSTER_SUBMIT_SCRIPT"
            exit 1
        fi
    fi

    if ! command -v "$CLUSTER_SUBMIT_CMD" >/dev/null 2>&1; then
        log_error "missing cluster submit command: $CLUSTER_SUBMIT_CMD"
        exit 1
    fi
fi

TOTAL_JOBS=0
SUBMITTED_JOBS=0
SKIPPED_JOBS=0

echo "=========================================="
echo "DCD cluster benchmark (main experiment)"
echo "=========================================="
echo "run_mode: $RUN_MODE"
echo "dataset_size: $DATASET_SIZE"
echo "datasets: ${DATASETS[*]}"
echo "methods: ${METHODS[*]}"
echo "alphas: ${ALPHAS[*]}"
echo "draft_tokens: ${DRAFT_TOKENS[*]}"
echo "temperatures: ${TEMPERATURES[*]}"
echo "repeat_runs: $REPEAT_RUNS"
echo "output_dir: $OUTPUT_DIR"
echo "log_dir: $LOG_DIR"
echo "cluster_work_dir: $CLUSTER_WORK_DIR"
echo ""

for model_pair in "${MODEL_PAIRS[@]}"; do
    parse_model_pair "$model_pair"

    if [[ ${#MODEL_KEYS[@]} -gt 0 ]] && ! contains_exact "$MODEL_NAME" "${MODEL_KEYS[@]}"; then
        continue
    fi

    log_info "model pair: $MODEL_NAME"

    for dataset in "${DATASETS[@]}"; do
        for method in "${METHODS[@]}"; do
            case "$method" in
                sglang_large|sglang_small)
                    for temperature in "${TEMPERATURES[@]}"; do
                        for run_id in $(seq 1 "$REPEAT_RUNS"); do
                            if should_skip "$dataset" "$MODEL_NAME" "$method" ""; then
                                continue
                            fi

                            TOTAL_JOBS=$((TOTAL_JOBS + 1))
                            temp_str=$(echo "$temperature" | tr '.' 'p')
                            job_name="${MODEL_NAME}_${dataset}_${method}_t${temp_str}_run${run_id}_${TIMESTAMP}"

                            if [[ "$SKIP_EXISTING" -eq 1 ]] && has_existing_result "$job_name"; then
                                log_warn "skip existing: $job_name"
                                SKIPPED_JOBS=$((SKIPPED_JOBS + 1))
                                continue
                            fi

                            log_file="$LOG_DIR/${job_name}.log"
                            test_cmd=$(generate_test_cmd "$method" "$dataset" "$LARGE_MODEL" "$EAGLE_MODEL" "$SMALL_MODEL" "" "" "$job_name" "$temperature")
                            run_or_submit "$job_name" "$test_cmd" "$log_file"
                            SUBMITTED_JOBS=$((SUBMITTED_JOBS + 1))
                        done
                    done
                    ;;
                sglang_eagle)
                    for draft_tokens in "${DRAFT_TOKENS[@]}"; do
                        for temperature in "${TEMPERATURES[@]}"; do
                            for run_id in $(seq 1 "$REPEAT_RUNS"); do
                                if should_skip "$dataset" "$MODEL_NAME" "$method" ""; then
                                    continue
                                fi

                                TOTAL_JOBS=$((TOTAL_JOBS + 1))
                                temp_str=$(echo "$temperature" | tr '.' 'p')
                                job_name="${MODEL_NAME}_${dataset}_${method}_dt${draft_tokens}_t${temp_str}_run${run_id}_${TIMESTAMP}"

                                if [[ "$SKIP_EXISTING" -eq 1 ]] && has_existing_result "$job_name"; then
                                    log_warn "skip existing: $job_name"
                                    SKIPPED_JOBS=$((SKIPPED_JOBS + 1))
                                    continue
                                fi

                                log_file="$LOG_DIR/${job_name}.log"
                                test_cmd=$(generate_test_cmd "$method" "$dataset" "$LARGE_MODEL" "$EAGLE_MODEL" "$SMALL_MODEL" "" "$draft_tokens" "$job_name" "$temperature")
                                run_or_submit "$job_name" "$test_cmd" "$log_file"
                                SUBMITTED_JOBS=$((SUBMITTED_JOBS + 1))
                            done
                        done
                    done
                    ;;
                sglang_cd)
                    for alpha in "${ALPHAS[@]}"; do
                        for temperature in "${TEMPERATURES[@]}"; do
                            for run_id in $(seq 1 "$REPEAT_RUNS"); do
                                if should_skip "$dataset" "$MODEL_NAME" "$method" "$alpha"; then
                                    continue
                                fi

                                TOTAL_JOBS=$((TOTAL_JOBS + 1))
                                alpha_str=$(echo "$alpha" | tr '-' 'n' | tr '.' 'p')
                                temp_str=$(echo "$temperature" | tr '.' 'p')
                                job_name="${MODEL_NAME}_${dataset}_${method}_a${alpha_str}_t${temp_str}_run${run_id}_${TIMESTAMP}"

                                if [[ "$SKIP_EXISTING" -eq 1 ]] && has_existing_result "$job_name"; then
                                    log_warn "skip existing: $job_name"
                                    SKIPPED_JOBS=$((SKIPPED_JOBS + 1))
                                    continue
                                fi

                                log_file="$LOG_DIR/${job_name}.log"
                                test_cmd=$(generate_test_cmd "$method" "$dataset" "$LARGE_MODEL" "$EAGLE_MODEL" "$SMALL_MODEL" "$alpha" "" "$job_name" "$temperature")
                                run_or_submit "$job_name" "$test_cmd" "$log_file"
                                SUBMITTED_JOBS=$((SUBMITTED_JOBS + 1))
                            done
                        done
                    done
                    ;;
                sglang_ngram_dcd|sglang_dcd|sglang_dcd_full|sglang_scd|sglang_cos)
                    for alpha in "${ALPHAS[@]}"; do
                        for draft_tokens in "${DRAFT_TOKENS[@]}"; do
                            for temperature in "${TEMPERATURES[@]}"; do
                                for run_id in $(seq 1 "$REPEAT_RUNS"); do
                                    if should_skip "$dataset" "$MODEL_NAME" "$method" "$alpha"; then
                                        continue
                                    fi

                                    TOTAL_JOBS=$((TOTAL_JOBS + 1))
                                    alpha_str=$(echo "$alpha" | tr '-' 'n' | tr '.' 'p')
                                    temp_str=$(echo "$temperature" | tr '.' 'p')
                                    job_name="${MODEL_NAME}_${dataset}_${method}_a${alpha_str}_dt${draft_tokens}_t${temp_str}_run${run_id}_${TIMESTAMP}"

                                    if [[ "$SKIP_EXISTING" -eq 1 ]] && has_existing_result "$job_name"; then
                                        log_warn "skip existing: $job_name"
                                        SKIPPED_JOBS=$((SKIPPED_JOBS + 1))
                                        continue
                                    fi

                                    log_file="$LOG_DIR/${job_name}.log"
                                    test_cmd=$(generate_test_cmd "$method" "$dataset" "$LARGE_MODEL" "$EAGLE_MODEL" "$SMALL_MODEL" "$alpha" "$draft_tokens" "$job_name" "$temperature")
                                    run_or_submit "$job_name" "$test_cmd" "$log_file"
                                    SUBMITTED_JOBS=$((SUBMITTED_JOBS + 1))
                                done
                            done
                        done
                    done
                    ;;
            esac
        done
    done
done

echo ""
echo "=========================================="
echo "Summary"
echo "=========================================="
echo "total_jobs: $TOTAL_JOBS"
echo "submitted_or_ran: $SUBMITTED_JOBS"
echo "skipped_existing: $SKIPPED_JOBS"
echo "log_dir: $LOG_DIR"

if [[ "$RUN_MODE" == "submit" && "$DRY_RUN" -eq 0 ]]; then
    echo ""
    echo "Useful commands:"
    echo "  rjobs"
    echo "  rcancel --all"
    echo "  python generate_benchmark_report.py --report-dir $OUTPUT_DIR"
fi

echo ""
log_success "benchmark script finished"

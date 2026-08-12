#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "$SCRIPT_DIR/../release_common.sh"

repo_dir=$DCD_RELEASE_ROOT

methods_env=${DCD_SYSTEM_METHODS:-}
methods_env=${methods_env//,/ }
if [[ -n "$methods_env" ]]; then
  read -r -a methods <<<"$methods_env"
else
  methods=(
    sglang_large
    sglang_small
    sglang_eagle
    sglang_cd
    sglang_ngram_dcd
    sglang_scd
    sglang_cos
    sglang_dcd
    sglang_dcd_full
  )
fi

model_preset=${DCD_SYSTEM_MODEL_PRESET:-llama}
base_port=${DCD_SYSTEM_BASE_PORT:-31080}
allow_failures=${DCD_SYSTEM_ALLOW_FAILURES:-0}
fail_fast=${DCD_SYSTEM_FAIL_FAST:-0}
keep_artifacts=${DCD_SYSTEM_KEEP_ARTIFACTS:-1}
startup_timeout=${DCD_SYSTEM_STARTUP_TIMEOUT:-360}
request_timeout=${DCD_SYSTEM_REQUEST_TIMEOUT:-120}
max_new_tokens=${DCD_SYSTEM_MAX_NEW_TOKENS:-16}
temperature=${DCD_SYSTEM_TEMPERATURE:-0}
top_p=${DCD_SYSTEM_TOP_P:-1.0}
top_k=${DCD_SYSTEM_TOP_K:--1}
prompt=${DCD_SYSTEM_PROMPT:-The capital of France is}
context_length=${DCD_SYSTEM_CONTEXT_LENGTH:-1024}
mem_fraction_static=${DCD_SYSTEM_MEM_FRACTION_STATIC:-0.35}
speculative_steps=${DCD_SYSTEM_SPECULATIVE_STEPS:-}
speculative_num_draft_tokens=${DCD_SYSTEM_NUM_DRAFT_TOKENS:-}
artifact_root=${DCD_SYSTEM_ARTIFACT_ROOT:-$DCD_RELEASE_TEST_SYSTEM_OUTPUT_DIR/run_$(date +%Y%m%d_%H%M%S)}

mkdir -p "$artifact_root"
summary_tsv="$artifact_root/summary.tsv"
printf 'method\tstatus\texit_code\tport\tlog\n' >"$summary_tsv"

passed_count=0
failed_count=0

run_one_method() {
  local method=$1
  local port=$2
  local method_dir="$artifact_root/$method"
  local run_log="$method_dir/run.log"
  local rc
  local status
  local -a env_overrides

  mkdir -p "$method_dir"

  env_overrides=(
    "DCD_SMOKE_METHOD=$method"
    "DCD_SMOKE_MODEL_PRESET=$model_preset"
    "DCD_SMOKE_PORT=$port"
    "DCD_SMOKE_KEEP_ARTIFACTS=$keep_artifacts"
    "DCD_SMOKE_ARTIFACT_DIR=$method_dir"
    "DCD_SMOKE_STARTUP_TIMEOUT=$startup_timeout"
    "DCD_SMOKE_REQUEST_TIMEOUT=$request_timeout"
    "DCD_SMOKE_MAX_NEW_TOKENS=$max_new_tokens"
    "DCD_SMOKE_TEMPERATURE=$temperature"
    "DCD_SMOKE_TOP_P=$top_p"
    "DCD_SMOKE_TOP_K=$top_k"
    "DCD_SMOKE_PROMPT=$prompt"
    "DCD_SMOKE_CONTEXT_LENGTH=$context_length"
    "DCD_SMOKE_MEM_FRACTION_STATIC=$mem_fraction_static"
  )

  if [[ -n "$speculative_steps" ]]; then
    env_overrides+=("DCD_SMOKE_SPECULATIVE_STEPS=$speculative_steps")
  fi
  if [[ -n "$speculative_num_draft_tokens" ]]; then
    env_overrides+=("DCD_SMOKE_NUM_DRAFT_TOKENS=$speculative_num_draft_tokens")
  fi

  printf 'running %s on port %s\n' "$method" "$port"

  set +e
  (
    cd "$repo_dir"
    env "${env_overrides[@]}" "$SCRIPT_DIR/smoke_release_generation.sh"
  ) >"$run_log" 2>&1
  rc=$?
  set -e

  if [[ $rc -eq 0 ]]; then
    status=passed
    passed_count=$((passed_count + 1))
  else
    status=failed
    failed_count=$((failed_count + 1))
  fi

  printf '%s\t%s\t%s\t%s\t%s\n' "$method" "$status" "$rc" "$port" "$run_log" >>"$summary_tsv"
  printf '  %s -> %s (log: %s)\n' "$method" "$status" "$run_log"

  if [[ $rc -ne 0 && "$fail_fast" == "1" ]]; then
    return "$rc"
  fi

  return 0
}

for idx in "${!methods[@]}"; do
  port=$((base_port + idx))
  if ! run_one_method "${methods[$idx]}" "$port"; then
    break
  fi
done

printf '\nsummary: passed=%s failed=%s\n' "$passed_count" "$failed_count"
cat "$summary_tsv"

if [[ $failed_count -ne 0 && "$allow_failures" != "1" ]]; then
  exit 1
fi

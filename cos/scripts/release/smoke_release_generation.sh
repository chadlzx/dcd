#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "$SCRIPT_DIR/../release_common.sh"

repo_dir=$DCD_RELEASE_ROOT

if [[ -n "${DCD_SMOKE_HF_HOME:-}" ]]; then
  export HF_HOME="$DCD_SMOKE_HF_HOME"
fi
if [[ -z "${HF_HUB_CACHE:-}" && -n "${HF_HOME:-}" ]]; then
  export HF_HUB_CACHE="$HF_HOME/hub"
fi

conda_sh=${DCD_SMOKE_CONDA_SH:-${DCD_CONDA_SH:-}}
conda_env=${DCD_SMOKE_CONDA_ENV:-${DCD_CONDA_ENV:-}}
dcd_activate_python_environment "$conda_sh" "$conda_env" "smoke_release_generation.sh"

host=${DCD_SMOKE_HOST:-127.0.0.1}
port=${DCD_SMOKE_PORT:-31080}
method=${DCD_SMOKE_METHOD:-}
algorithm=${DCD_SMOKE_ALGORITHM:-}
model_preset=${DCD_SMOKE_MODEL_PRESET:-llama}
target_model=${DCD_SMOKE_TARGET_MODEL:-}
small_model=${DCD_SMOKE_SMALL_MODEL:-}
draft_model=${DCD_SMOKE_DRAFT_MODEL:-}
alpha=${DCD_SMOKE_ALPHA:-}
temperature=${DCD_SMOKE_TEMPERATURE:-0}
top_p=${DCD_SMOKE_TOP_P:-1.0}
top_k=${DCD_SMOKE_TOP_K:--1}
contrastive_temperature=${DCD_SMOKE_CONTRASTIVE_TEMPERATURE:-1.0}
plausibility_threshold=${DCD_SMOKE_PLAUSIBILITY_THRESHOLD:-0.1}
max_new_tokens=${DCD_SMOKE_MAX_NEW_TOKENS:-16}
context_length=${DCD_SMOKE_CONTEXT_LENGTH:-1024}
mem_fraction_static=${DCD_SMOKE_MEM_FRACTION_STATIC:-0.35}
startup_timeout=${DCD_SMOKE_STARTUP_TIMEOUT:-360}
request_timeout=${DCD_SMOKE_REQUEST_TIMEOUT:-120}
prompt=${DCD_SMOKE_PROMPT:-The capital of France is}
speculative_steps=${DCD_SMOKE_SPECULATIVE_STEPS:-}
speculative_num_draft_tokens=${DCD_SMOKE_NUM_DRAFT_TOKENS:-}
speculative_eagle_topk=${DCD_SMOKE_EAGLE_TOPK:-}
ngram_min_match_window_size=${DCD_SMOKE_NGRAM_MIN_MATCH_WINDOW_SIZE:-1}
ngram_max_match_window_size=${DCD_SMOKE_NGRAM_MAX_MATCH_WINDOW_SIZE:-12}
ngram_min_bfs_breadth=${DCD_SMOKE_NGRAM_MIN_BFS_BREADTH:-1}
ngram_max_bfs_breadth=${DCD_SMOKE_NGRAM_MAX_BFS_BREADTH:-1}
ngram_match_type=${DCD_SMOKE_NGRAM_MATCH_TYPE:-BFS}
ngram_branch_length=${DCD_SMOKE_NGRAM_BRANCH_LENGTH:-18}
ngram_capacity=${DCD_SMOKE_NGRAM_CAPACITY:-10000000}
require_meta=${DCD_SMOKE_REQUIRE_META:-1}
keep_artifacts=${DCD_SMOKE_KEEP_ARTIFACTS:-0}
artifact_dir=${DCD_SMOKE_ARTIFACT_DIR:-}
use_chat_template=${DCD_SMOKE_USE_CHAT_TEMPLATE:-auto}
allow_degenerate_small_model=${DCD_SMOKE_ALLOW_DEGENERATE_SMALL_MODEL:-0}

set_spec_defaults_if_empty() {
  local steps=$1
  local draft_tokens=$2
  local topk=$3

  if [[ -z "$speculative_steps" ]]; then
    speculative_steps=$steps
  fi
  if [[ -z "$speculative_num_draft_tokens" ]]; then
    speculative_num_draft_tokens=$draft_tokens
  fi
  if [[ -z "$speculative_eagle_topk" ]]; then
    speculative_eagle_topk=$topk
  fi
}

first_existing_dir() {
  local candidate
  for candidate in "$@"; do
    if [[ -n "$candidate" && -d "$candidate" ]]; then
      printf '%s\n' "$candidate"
      return 0
    fi
  done
  return 1
}

hf_snapshot_dir() {
  local model_id=$1
  local repo_dir
  local ref_file
  local ref_snapshot
  local snapshot_candidate
  local snapshot_root

  if [[ -z "${HF_HUB_CACHE:-}" || "$model_id" != */* || "$model_id" == /* ]]; then
    return 1
  fi

  repo_dir="$HF_HUB_CACHE/models--${model_id//\//--}"
  snapshot_root="$repo_dir/snapshots"
  if [[ ! -d "$snapshot_root" ]]; then
    return 1
  fi

  ref_file="$repo_dir/refs/main"
  if [[ -f "$ref_file" ]]; then
    ref_snapshot=$(<"$ref_file")
    snapshot_candidate="$snapshot_root/$ref_snapshot"
    if [[ -n "$ref_snapshot" && -f "$snapshot_candidate/config.json" ]]; then
      printf '%s\n' "$snapshot_candidate"
      return 0
    fi
  fi

  while IFS= read -r snapshot_candidate; do
    if [[ -f "$snapshot_candidate/config.json" ]]; then
      printf '%s\n' "$snapshot_candidate"
      return 0
    fi
  done < <(find "$snapshot_root" -mindepth 1 -maxdepth 1 -type d -printf '%T@ %p\n' | sort -nr | awk '{print $2}')

  return 1
}

resolve_preferred_model_ref() {
  local model_id=$1
  shift

  local resolved
  resolved=$(first_existing_dir "$@") || true
  if [[ -n "$resolved" ]]; then
    printf '%s\n' "$resolved"
    return 0
  fi

  resolved=$(hf_snapshot_dir "$model_id") || true
  if [[ -n "$resolved" ]]; then
    printf '%s\n' "$resolved"
    return 0
  fi

  printf '%s\n' "$model_id"
}

resolve_release_model_ref() {
  local model_id=$1

  resolve_preferred_model_ref "$model_id"
}

ensure_model_ref() {
  local label=$1
  local value=$2

  if [[ -z "$value" ]]; then
    echo "missing ${label}" >&2
    exit 1
  fi

  if [[ "$value" == /* && ! -d "$value" ]]; then
    echo "missing ${label}: $value" >&2
    exit 1
  fi
}

resolve_model_preset() {
  local resolved

  case "$model_preset" in
    llama)
      if [[ -z "$target_model" ]]; then
        target_model=$(resolve_release_model_ref "meta-llama/Llama-3.1-8B-Instruct")
      fi

      if [[ -z "$small_model" ]]; then
        small_model=$(resolve_release_model_ref "meta-llama/Llama-3.2-1B-Instruct")
      fi

      if [[ -z "$draft_model" ]]; then
        draft_model=$(resolve_release_model_ref "yuhuili/EAGLE3-LLaMA3.1-Instruct-8B")
      fi
      ;;
    qwen8-2b|qwen)
      if [[ -z "$target_model" ]]; then
        target_model=$(resolve_release_model_ref "Qwen/Qwen3-8B")
      fi

      if [[ -z "$small_model" ]]; then
        small_model=$(resolve_release_model_ref "Qwen/Qwen3-1.7B")
      fi

      if [[ -z "$draft_model" ]]; then
        draft_model=$(resolve_release_model_ref "Tengyunw/qwen3_8b_eagle3")
      fi
      ;;
    custom)
      ;;
    *)
      echo "unsupported DCD_SMOKE_MODEL_PRESET: $model_preset" >&2
      exit 1
      ;;
  esac
}

enable_scd_lazy_bonus=0
enable_scd_lookahead=0
contrastive_method=${DCD_SMOKE_CONTRASTIVE_METHOD:-}
resolved_model_path=

if [[ -n "$method" ]]; then
  case "$method" in
    sglang_large)
      algorithm=BASE
      resolved_model_path=target
      ;;
    sglang_small)
      algorithm=BASE
      resolved_model_path=small
      ;;
    sglang_eagle)
      algorithm=EAGLE3
      resolved_model_path=target
      set_spec_defaults_if_empty 1 1 1
      ;;
    sglang_cd)
      algorithm=PURE_CONTRASTIVE
      contrastive_method=${contrastive_method:-cd}
      alpha=${alpha:-0.1}
      resolved_model_path=target
      ;;
    sglang_ngram_dcd)
      algorithm=NGRAM_DCD
      alpha=${alpha:-0.1}
      resolved_model_path=target
      if [[ -z "$speculative_num_draft_tokens" ]]; then
        speculative_num_draft_tokens=5
      fi
      ;;
    sglang_scd)
      algorithm=SCD
      contrastive_method=${contrastive_method:-scd}
      alpha=${alpha:-0.0}
      enable_scd_lazy_bonus=1
      resolved_model_path=target
      set_spec_defaults_if_empty 1 1 1
      ;;
    sglang_cos)
      algorithm=SCD
      contrastive_method=${contrastive_method:-cos}
      alpha=${alpha:-0.0}
      enable_scd_lazy_bonus=1
      enable_scd_lookahead=1
      resolved_model_path=target
      set_spec_defaults_if_empty 1 1 1
      ;;
    sglang_dcd)
      algorithm=CONTRASTIVE
      contrastive_method=${contrastive_method:-dcd}
      alpha=${alpha:-0.1}
      resolved_model_path=target
      set_spec_defaults_if_empty 5 8 4
      ;;
    sglang_dcd_full)
      algorithm=CONTRASTIVE
      contrastive_method=${contrastive_method:-dcd}
      alpha=${alpha:-0.1}
      resolved_model_path=target
      set_spec_defaults_if_empty 5 20 4
      ;;
    *)
      echo "unsupported DCD_SMOKE_METHOD: $method" >&2
      exit 1
      ;;
  esac
else
  algorithm=${algorithm:-PURE_CONTRASTIVE}
  case "$algorithm" in
    BASE)
      method=sglang_large
      resolved_model_path=target
      ;;
    EAGLE3)
      method=sglang_eagle
      resolved_model_path=target
      set_spec_defaults_if_empty 1 1 1
      ;;
    PURE_CONTRASTIVE)
      method=sglang_cd
      contrastive_method=${contrastive_method:-cd}
      alpha=${alpha:-0.1}
      resolved_model_path=target
      ;;
    NGRAM_DCD)
      method=sglang_ngram_dcd
      alpha=${alpha:-0.1}
      resolved_model_path=target
      if [[ -z "$speculative_num_draft_tokens" ]]; then
        speculative_num_draft_tokens=5
      fi
      ;;
    SCD)
      method=sglang_scd
      contrastive_method=${contrastive_method:-scd}
      alpha=${alpha:-0.0}
      enable_scd_lazy_bonus=1
      resolved_model_path=target
      set_spec_defaults_if_empty 1 1 1
      ;;
    CONTRASTIVE)
      method=sglang_dcd
      contrastive_method=${contrastive_method:-dcd}
      alpha=${alpha:-0.1}
      resolved_model_path=target
      set_spec_defaults_if_empty 5 8 4
      ;;
    *)
      echo "unsupported DCD_SMOKE_ALGORITHM: $algorithm" >&2
      exit 1
      ;;
  esac
fi

resolve_model_preset

if [[ -z "$resolved_model_path" ]]; then
  resolved_model_path=target
fi

case "$resolved_model_path" in
  small)
    request_model_path=$small_model
    ;;
  *)
    request_model_path=$target_model
    ;;
esac

case "$algorithm" in
  BASE)
    ensure_model_ref "target model" "$request_model_path"
    ;;
  EAGLE3)
    ensure_model_ref "target model" "$request_model_path"
    ensure_model_ref "draft model" "$draft_model"
    ;;
  PURE_CONTRASTIVE|NGRAM_DCD|SCD)
    ensure_model_ref "target model" "$request_model_path"
    ensure_model_ref "small model" "$small_model"
    ;;
  CONTRASTIVE)
    ensure_model_ref "target model" "$request_model_path"
    ensure_model_ref "small model" "$small_model"
    ensure_model_ref "draft model" "$draft_model"
    ;;
esac

case "$algorithm" in
  PURE_CONTRASTIVE|NGRAM_DCD|SCD|CONTRASTIVE)
    if [[ "$small_model" == "$request_model_path" && "$allow_degenerate_small_model" != "1" ]]; then
      echo "contrastive smoke requires a distinct small model; set DCD_SMOKE_SMALL_MODEL or DCD_SMOKE_ALLOW_DEGENERATE_SMALL_MODEL=1" >&2
      exit 1
    fi
    ;;
esac

if [[ -z "$artifact_dir" && "$keep_artifacts" == "1" ]]; then
  artifact_dir="$DCD_RELEASE_TEST_SMOKE_OUTPUT_DIR/${method}_$(date +%Y%m%d_%H%M%S)"
fi

if [[ -n "$artifact_dir" ]]; then
  mkdir -p "$artifact_dir"
  tmp_dir=$artifact_dir
else
  tmp_dir=$(mktemp -d)
fi

server_log="$tmp_dir/server.log"
response_json="$tmp_dir/response.json"
request_json="$tmp_dir/request.json"
engine_log="$tmp_dir/offline_engine.log"

cleanup() {
  if [[ -z "$artifact_dir" ]]; then
    rm -rf "$tmp_dir"
  else
    printf 'artifacts_dir=%s\n' "$tmp_dir"
  fi
}
trap cleanup EXIT

offline_cmd=(
  python "$SCRIPT_DIR/offline_smoke_generation.py"
  --model-path "$request_model_path"
  --prompt "$prompt"
  --response-path "$response_json"
  --request-path "$request_json"
  --method "$method"
  --algorithm "$algorithm"
  --temperature "$temperature"
  --top-p "$top_p"
  --top-k "$top_k"
  --max-new-tokens "$max_new_tokens"
  --context-length "$context_length"
  --mem-fraction-static "$mem_fraction_static"
  --tp-size 1
  --use-chat-template "$use_chat_template"
)

if [[ "$require_meta" == "1" ]]; then
  offline_cmd+=(--require-meta)
fi

case "$algorithm" in
  BASE)
    ;;
  EAGLE3)
    offline_cmd+=(
      --speculative-algorithm EAGLE3
      --draft-model-path "$draft_model"
      --speculative-num-steps "$speculative_steps"
      --speculative-num-draft-tokens "$speculative_num_draft_tokens"
      --speculative-eagle-topk "$speculative_eagle_topk"
    )
    ;;
  PURE_CONTRASTIVE)
    offline_cmd+=(
      --speculative-algorithm PURE_CONTRASTIVE
      --contrastive-method "$contrastive_method"
      --small-model-path "$small_model"
      --contrastive-alpha "$alpha"
      --contrastive-temperature "$contrastive_temperature"
      --contrastive-plausibility-threshold "$plausibility_threshold"
    )
    ;;
  NGRAM_DCD)
    offline_cmd+=(
      --speculative-algorithm NGRAM_DCD
      --small-model-path "$small_model"
      --contrastive-alpha "$alpha"
      --contrastive-temperature "$contrastive_temperature"
      --contrastive-plausibility-threshold "$plausibility_threshold"
      --speculative-num-draft-tokens "$speculative_num_draft_tokens"
      --speculative-ngram-min-match-window-size "$ngram_min_match_window_size"
      --speculative-ngram-max-match-window-size "$ngram_max_match_window_size"
      --speculative-ngram-min-bfs-breadth "$ngram_min_bfs_breadth"
      --speculative-ngram-max-bfs-breadth "$ngram_max_bfs_breadth"
      --speculative-ngram-match-type "$ngram_match_type"
      --speculative-ngram-branch-length "$ngram_branch_length"
      --speculative-ngram-capacity "$ngram_capacity"
    )
    ;;
  SCD)
    offline_cmd+=(
      --speculative-algorithm SCD
      --contrastive-method "$contrastive_method"
      --small-model-path "$small_model"
      --contrastive-alpha "$alpha"
      --contrastive-temperature "$contrastive_temperature"
      --speculative-num-steps "$speculative_steps"
      --speculative-num-draft-tokens "$speculative_num_draft_tokens"
      --speculative-eagle-topk "$speculative_eagle_topk"
    )
    if [[ "$enable_scd_lazy_bonus" == "1" ]]; then
      offline_cmd+=(--scd-enable-lazy-bonus-forward)
    fi
    if [[ "$enable_scd_lookahead" == "1" ]]; then
      offline_cmd+=(--scd-enable-speculative-lookahead)
    fi
    ;;
  CONTRASTIVE)
    offline_cmd+=(
      --speculative-algorithm CONTRASTIVE
      --contrastive-method "$contrastive_method"
      --small-model-path "$small_model"
      --draft-model-path "$draft_model"
      --contrastive-alpha "$alpha"
      --contrastive-temperature "$contrastive_temperature"
      --contrastive-plausibility-threshold "$plausibility_threshold"
      --speculative-num-steps "$speculative_steps"
      --speculative-num-draft-tokens "$speculative_num_draft_tokens"
      --speculative-eagle-topk "$speculative_eagle_topk"
    )
    ;;
  *)
    echo "unsupported DCD_SMOKE_ALGORITHM: $algorithm" >&2
    exit 1
    ;;
esac

printf 'starting offline smoke generation\n'
printf '  method=%s\n' "$method"
printf '  algorithm=%s\n' "$algorithm"
if [[ -n "$contrastive_method" ]]; then
  printf '  contrastive_method=%s\n' "$contrastive_method"
fi
printf '  model_preset=%s\n' "$model_preset"
printf '  target=%s\n' "$request_model_path"
printf '  use_chat_template=%s\n' "$use_chat_template"
if [[ "$algorithm" == "PURE_CONTRASTIVE" || "$algorithm" == "NGRAM_DCD" || "$algorithm" == "SCD" || "$algorithm" == "CONTRASTIVE" ]]; then
  printf '  amateur=%s\n' "$small_model"
fi
if [[ "$algorithm" == "EAGLE3" || "$algorithm" == "CONTRASTIVE" ]]; then
  printf '  draft=%s\n' "$draft_model"
fi
printf '  log=%s\n' "$engine_log"

"${offline_cmd[@]}" 2>&1 | tee "$engine_log"

printf 'smoke_release_generation=ok\n'

#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "$SCRIPT_DIR/../release_common.sh"

repo_dir=$DCD_RELEASE_ROOT

if [[ -n "${DCD_STRESS_HF_HOME:-}" ]]; then
  export HF_HOME="$DCD_STRESS_HF_HOME"
fi
if [[ -z "${HF_HUB_CACHE:-}" && -n "${HF_HOME:-}" ]]; then
  export HF_HUB_CACHE="$HF_HOME/hub"
fi

conda_sh=${DCD_STRESS_CONDA_SH:-${DCD_CONDA_SH:-}}
conda_env=${DCD_STRESS_CONDA_ENV:-${DCD_CONDA_ENV:-}}
dcd_activate_python_environment "$conda_sh" "$conda_env" "stress_release_gsm8k.sh"

model_preset=${DCD_STRESS_MODEL_PRESET:-llama}
target_model=${DCD_STRESS_TARGET_MODEL:-}
small_model=${DCD_STRESS_SMALL_MODEL:-}
draft_model=${DCD_STRESS_DRAFT_MODEL:-}
dataset_path=${DCD_STRESS_DATASET_PATH:-$DCD_COS_ROOT/src/mydatasets/gsm8k/dataset}
num_questions=${DCD_STRESS_NUM_QUESTIONS:-200}
num_shots=${DCD_STRESS_NUM_SHOTS:-5}
max_new_tokens=${DCD_STRESS_MAX_NEW_TOKENS:-256}
context_length=${DCD_STRESS_CONTEXT_LENGTH:-2048}
mem_fraction_static=${DCD_STRESS_MEM_FRACTION_STATIC:-0.20}
parallel=${DCD_STRESS_PARALLEL:-8}
max_running_requests=${DCD_STRESS_MAX_RUNNING_REQUESTS:-1}
speculative_steps=${DCD_STRESS_SPECULATIVE_STEPS:-8}
speculative_num_draft_tokens=${DCD_STRESS_NUM_DRAFT_TOKENS:-50}
speculative_eagle_topk=${DCD_STRESS_EAGLE_TOPK:-5}
speculative_eagle_record_aux_tensors=${DCD_STRESS_EAGLE_RECORD_AUX_TENSORS:-0}
tp_size=${DCD_STRESS_TP_SIZE:-1}
cd_methods=${DCD_STRESS_METHODS:-sglang_cd sglang_ngram_dcd sglang_dcd sglang_dcd_full sglang_scd sglang_cos}
contrastive_alphas=${DCD_STRESS_CONTRASTIVE_ALPHAS:--1.0 0.0 0.5}
gpu_ids_raw=${DCD_STRESS_GPU_IDS:-0}
artifact_root=${DCD_STRESS_ARTIFACT_DIR:-$repo_dir/outputs/system-stress/gsm8k_$(date +%Y%m%d_%H%M%S)}

dcd_steps=${DCD_STRESS_DCD_STEPS:-5}
dcd_num_draft_tokens=${DCD_STRESS_DCD_NUM_DRAFT_TOKENS:-8}
dcd_eagle_topk=${DCD_STRESS_DCD_EAGLE_TOPK:-4}
dcd_full_steps=${DCD_STRESS_DCD_FULL_STEPS:-5}
dcd_full_num_draft_tokens=${DCD_STRESS_DCD_FULL_NUM_DRAFT_TOKENS:-20}
dcd_full_eagle_topk=${DCD_STRESS_DCD_FULL_EAGLE_TOPK:-4}
ngram_dcd_num_draft_tokens=${DCD_STRESS_NGRAM_DCD_NUM_DRAFT_TOKENS:-5}
ngram_min_match_window_size=${DCD_STRESS_NGRAM_MIN_MATCH_WINDOW_SIZE:-1}
ngram_max_match_window_size=${DCD_STRESS_NGRAM_MAX_MATCH_WINDOW_SIZE:-12}
ngram_min_bfs_breadth=${DCD_STRESS_NGRAM_MIN_BFS_BREADTH:-1}
ngram_max_bfs_breadth=${DCD_STRESS_NGRAM_MAX_BFS_BREADTH:-1}
ngram_match_type=${DCD_STRESS_NGRAM_MATCH_TYPE:-BFS}
ngram_branch_length=${DCD_STRESS_NGRAM_BRANCH_LENGTH:-18}
ngram_capacity=${DCD_STRESS_NGRAM_CAPACITY:-10000000}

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
  local repo_path
  local ref_file
  local ref_snapshot
  local snapshot_candidate
  local snapshot_root

  if [[ -z "${HF_HUB_CACHE:-}" || "$model_id" != */* || "$model_id" == /* ]]; then
    return 1
  fi

  repo_path="$HF_HUB_CACHE/models--${model_id//\//--}"
  snapshot_root="$repo_path/snapshots"
  if [[ ! -d "$snapshot_root" ]]; then
    return 1
  fi

  ref_file="$repo_path/refs/main"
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
    echo "unsupported DCD_STRESS_MODEL_PRESET: $model_preset" >&2
    exit 1
    ;;
esac

ensure_model_ref target "$target_model"
ensure_model_ref small "$small_model"
ensure_model_ref draft "$draft_model"
if [[ -z "$dataset_path" ]]; then
  echo "missing dataset path; set DCD_STRESS_DATASET_PATH" >&2
  exit 1
fi
if [[ ! -e "$dataset_path" ]]; then
  echo "missing dataset path: $dataset_path" >&2
  exit 1
fi

alpha_dir_name() {
  local alpha=$1
  alpha=${alpha//-/neg}
  alpha=${alpha//+/pos}
  alpha=${alpha//./p}
  printf 'alpha_%s\n' "$alpha"
}

methods_for_alpha() {
  local alpha=$1
  case "$alpha" in
    -1|-1.0)
      printf 'sglang_small %s\n' "$cd_methods"
      ;;
    0|0.0)
      printf 'sglang_large %s\n' "$cd_methods"
      ;;
    0.5|0.50)
      printf '%s\n' "$cd_methods"
      ;;
    *)
      printf '%s\n' "$cd_methods"
      ;;
  esac
}

model_path_for_method() {
  local method=$1
  case "$method" in
    sglang_small)
      printf '%s\n' "$small_model"
      ;;
    *)
      printf '%s\n' "$target_model"
      ;;
  esac
}

spec_steps_for_method() {
  local method=$1
  case "$method" in
    sglang_dcd)
      printf '%s\n' "$dcd_steps"
      ;;
    sglang_dcd_full)
      printf '%s\n' "$dcd_full_steps"
      ;;
    *)
      printf '%s\n' "$speculative_steps"
      ;;
  esac
}

spec_draft_tokens_for_method() {
  local method=$1
  case "$method" in
    sglang_dcd)
      printf '%s\n' "$dcd_num_draft_tokens"
      ;;
    sglang_dcd_full)
      printf '%s\n' "$dcd_full_num_draft_tokens"
      ;;
    sglang_ngram_dcd)
      printf '%s\n' "$ngram_dcd_num_draft_tokens"
      ;;
    *)
      printf '%s\n' "$speculative_num_draft_tokens"
      ;;
  esac
}

spec_topk_for_method() {
  local method=$1
  case "$method" in
    sglang_dcd)
      printf '%s\n' "$dcd_eagle_topk"
      ;;
    sglang_dcd_full)
      printf '%s\n' "$dcd_full_eagle_topk"
      ;;
    *)
      printf '%s\n' "$speculative_eagle_topk"
      ;;
  esac
}

declare -a gpu_ids=()
for gpu_id in $gpu_ids_raw; do
  gpu_ids+=("$gpu_id")
done

if [[ ${#gpu_ids[@]} -eq 0 ]]; then
  echo "DCD_STRESS_GPU_IDS resolved to an empty list" >&2
  exit 1
fi

if [[ "$tp_size" -ne 1 ]]; then
  echo "This stress script is configured for single-GPU-per-model runs; set DCD_STRESS_TP_SIZE=1" >&2
  exit 1
fi

acquire_gpu_slot() {
  local slot
  while true; do
    for slot in "${!gpu_ids[@]}"; do
      if [[ -z "${gpu_pids[$slot]:-}" ]]; then
        printf '%s\n' "$slot"
        return 0
      fi
      if ! kill -0 "${gpu_pids[$slot]}" 2>/dev/null; then
        wait "${gpu_pids[$slot]}"
        gpu_rcs[$slot]=$?
        gpu_pids[$slot]=""
        printf '%s\n' "$slot"
        return 0
      fi
    done
    wait -n
  done
}

wait_for_all_jobs() {
  local slot
  local rc=0
  for slot in "${!gpu_ids[@]}"; do
    if [[ -n "${gpu_pids[$slot]:-}" ]]; then
      if ! wait "${gpu_pids[$slot]}"; then
        rc=1
      fi
      gpu_pids[$slot]=""
    elif [[ "${gpu_rcs[$slot]:-0}" -ne 0 ]]; then
      rc=1
    fi
  done
  return $rc
}

declare -a gpu_pids=()
declare -a gpu_rcs=()

mkdir -p "$artifact_root"

echo "starting release GSM8K stress"
echo "  artifact_root=$artifact_root"
echo "  dataset=$dataset_path"
echo "  target=$target_model"
echo "  small=$small_model"
echo "  draft=$draft_model"
echo "  num_questions=$num_questions"
echo "  mem_fraction_static=$mem_fraction_static"
echo "  max_running_requests=$max_running_requests"
echo "  parallel=$parallel"
echo "  tp_size=$tp_size"
echo "  gpu_ids=${gpu_ids[*]}"
echo "  contrastive_alphas=$contrastive_alphas"
echo "  cd_methods=$cd_methods"

for alpha in $contrastive_alphas; do
  echo "  alpha=$alpha methods=$(methods_for_alpha "$alpha")"
done

for alpha in $contrastive_alphas; do
  alpha_dir="$artifact_root/$(alpha_dir_name "$alpha")"
  mkdir -p "$alpha_dir"

  for method in $(methods_for_alpha "$alpha"); do
    slot=$(acquire_gpu_slot)
    gpu_id=${gpu_ids[$slot]}
    method_dir="$alpha_dir/$method"
    model_path=$(model_path_for_method "$method")
    method_steps=$(spec_steps_for_method "$method")
    method_num_draft_tokens=$(spec_draft_tokens_for_method "$method")
    method_eagle_topk=$(spec_topk_for_method "$method")
    mkdir -p "$method_dir"
    run_log="$method_dir/run.log"
    echo "running alpha=$alpha method=$method gpu=$gpu_id model=$model_path log=$run_log"
    extra_args=()
    if [[ "$speculative_eagle_record_aux_tensors" == "1" || "$speculative_eagle_record_aux_tensors" == "true" || "$speculative_eagle_record_aux_tensors" == "TRUE" ]]; then
      extra_args+=(--speculative-eagle-record-aux-tensors)
    fi
    (
      export CUDA_VISIBLE_DEVICES="$gpu_id"
      python "$SCRIPT_DIR/stress_gsm8k_generation.py" \
        --method "$method" \
        --model-path "$model_path" \
        --small-model-path "$small_model" \
        --draft-model-path "$draft_model" \
        --dataset-path "$dataset_path" \
        --output-dir "$method_dir" \
        --num-questions "$num_questions" \
        --num-shots "$num_shots" \
        --max-new-tokens "$max_new_tokens" \
        --context-length "$context_length" \
        --mem-fraction-static "$mem_fraction_static" \
        --parallel "$parallel" \
        --max-running-requests "$max_running_requests" \
        --tp-size "$tp_size" \
        --contrastive-alpha "$alpha" \
        --speculative-num-steps "$method_steps" \
        --speculative-num-draft-tokens "$method_num_draft_tokens" \
        --speculative-eagle-topk "$method_eagle_topk" \
        --speculative-ngram-min-match-window-size "$ngram_min_match_window_size" \
        --speculative-ngram-max-match-window-size "$ngram_max_match_window_size" \
        --speculative-ngram-min-bfs-breadth "$ngram_min_bfs_breadth" \
        --speculative-ngram-max-bfs-breadth "$ngram_max_bfs_breadth" \
        --speculative-ngram-match-type "$ngram_match_type" \
        --speculative-ngram-branch-length "$ngram_branch_length" \
        --speculative-ngram-capacity "$ngram_capacity" \
        "${extra_args[@]}"
    ) >"$run_log" 2>&1 &
    gpu_pids[$slot]=$!
    gpu_rcs[$slot]=0
  done
done

if ! wait_for_all_jobs; then
  echo "at least one stress job failed; inspect per-method run.log under $artifact_root" >&2
  exit 1
fi

python - "$artifact_root" <<'PY'
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
summaries = []
for path in sorted(root.rglob("summary.json")):
    if path == root / "summary.json":
        continue
    summary = json.loads(path.read_text())
    summary["artifact_relpath"] = str(path.parent.relative_to(root))
    summaries.append(summary)

summaries.sort(
    key=lambda item: (
        float(item.get("contrastive_alpha", 0.0)),
        item.get("method", ""),
    )
)
(root / "summary.json").write_text(json.dumps(summaries, ensure_ascii=False, indent=2))
print("stress_release_gsm8k=ok")
print(f"artifacts_dir={root}")
PY

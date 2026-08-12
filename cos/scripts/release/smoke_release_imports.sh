#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "$SCRIPT_DIR/../release_common.sh"

repo_dir=$DCD_RELEASE_ROOT

conda_sh=${DCD_IMPORTS_CONDA_SH:-${DCD_CONDA_SH:-}}
conda_env=${DCD_IMPORTS_CONDA_ENV:-${DCD_CONDA_ENV:-}}
dcd_activate_python_environment "$conda_sh" "$conda_env" "smoke_release_imports.sh"

python -m py_compile \
  "$repo_dir/sglang/python/sglang/srt/speculative/spec_info.py" \
  "$repo_dir/sglang/python/sglang/srt/server_args.py" \
  "$repo_dir/sglang/python/sglang/srt/managers/scheduler.py" \
  "$repo_dir/sglang/python/sglang/srt/managers/pure_cd_worker.py" \
  "$repo_dir/sglang/python/sglang/srt/layers/logits_processor.py" \
  "$repo_dir/sglang/python/sglang/srt/speculative/contrastive_batch.py" \
  "$repo_dir/sglang/python/sglang/srt/speculative/contrastive_core.py" \
  "$repo_dir/sglang/python/sglang/srt/speculative/contrastive_runtime.py" \
  "$repo_dir/sglang/python/sglang/srt/speculative/sampling_utils.py" \
  "$repo_dir/sglang/python/sglang/srt/speculative/contrastive_utils.py" \
  "$repo_dir/sglang/python/sglang/srt/speculative/ngram_utils.py" \
  "$repo_dir/sglang/python/sglang/srt/speculative/ngram_dcd_worker.py" \
  "$repo_dir/sglang/python/sglang/srt/speculative/dcd_worker.py" \
  "$repo_dir/sglang/python/sglang/srt/speculative/linear_dcd_worker.py" \
  "$repo_dir/sglang/python/sglang/srt/speculative/lookahead_dcd_worker.py" \
  "$repo_dir/sglang/test/srt/test_contrastive_runtime.py"

python -c "import importlib; modules=['sglang.srt.layers.logits_processor','sglang.srt.speculative.spec_info','sglang.srt.speculative.contrastive_runtime','sglang.srt.server_args','sglang.srt.managers.pure_cd_worker']; [print('OK import', m) for m in modules if importlib.import_module(m)]"

gpu_imports=(
  sglang.srt.speculative.ngram_dcd_worker
  sglang.srt.speculative.dcd_worker
  sglang.srt.speculative.linear_dcd_worker
  sglang.srt.speculative.lookahead_dcd_worker
  sglang.srt.managers.scheduler
)

if python -c "import torch; raise SystemExit(0 if torch.cuda.is_available() else 1)"; then
  python -c "import importlib, sys; [print('OK GPU import', m) for m in sys.argv[1:] if importlib.import_module(m)]" "${gpu_imports[@]}"
elif [[ "${DCD_IMPORTS_REQUIRE_GPU:-0}" == "1" ]]; then
  echo "GPU imports requested, but torch.cuda.is_available() is false" >&2
  exit 1
elif command -v nvidia-smi >/dev/null 2>&1; then
  echo "nvidia-smi is present, but torch.cuda.is_available() is false" >&2
  exit 1
else
  printf 'SKIP GPU-only imports (no NVIDIA GPU detected):\n'
  printf '  %s\n' "${gpu_imports[@]}"
fi

python -c "import argparse; from sglang.srt.server_args import ServerArgs; from sglang.srt.speculative.contrastive_runtime import ContrastiveMethodConfig; from sglang.srt.speculative.spec_info import SpeculativeAlgorithm; parser=argparse.ArgumentParser(); ServerArgs.add_cli_args(parser); cases=[['--model-path','dummy-model','--contrastive-method','cd','--contrastive-amateur-model-path','small','--contrastive-alpha','0.1'],['--model-path','dummy-model','--contrastive-method','dcd','--contrastive-amateur-model-path','small','--speculative-draft-model-path','draft','--contrastive-alpha','0.1'],['--model-path','dummy-model','--contrastive-method','scd','--contrastive-amateur-model-path','small'],['--model-path','dummy-model','--contrastive-method','cos','--contrastive-amateur-model-path','small'],['--model-path','dummy-model','--speculative-algorithm','NGRAM_DCD','--contrastive-amateur-model-path','small','--speculative-num-draft-tokens','5']]; parsed=[parser.parse_args(argv) for argv in cases]; [print('OK parse', ns.speculative_algorithm, ns.contrastive_method, ns.contrastive_amateur_model_path, ns.scd_enable_lazy_bonus_forward, ns.scd_enable_speculative_lookahead, ContrastiveMethodConfig.from_server_args(ns).method) for ns in parsed]; print('OK enum', SpeculativeAlgorithm.from_string('CONTRASTIVE')); print('OK enum', SpeculativeAlgorithm.from_string('PURE_CONTRASTIVE')); print('OK enum', SpeculativeAlgorithm.from_string('SCD')); print('OK enum', SpeculativeAlgorithm.from_string('NGRAM_DCD'))"

python -c "from pathlib import Path; src=(Path('$repo_dir')/'sglang/python/sglang/srt/managers/scheduler.py').read_text(); required=['build_contrastive_strategy','worker_import_path','_load_worker_class','pure_cd_worker.PureCDWorker','NgramDCDWorker','ContrastiveBatch.init_new','is_ngram_dcd','contrastive_strategy.is_pure_cd','forward_batch_contrastive','lookahead_dcd currently supports only batch size 1']; missing=[token for token in required if token not in src]; assert not missing, missing; print('OK scheduler contrastive registry wiring'); print('OK scheduler pure contrastive dispatch'); print('OK scheduler ngram_dcd wiring')"

python -c "from pathlib import Path; repo=Path('$repo_dir'); files=[repo/'sglang/python/sglang/srt/speculative/eagle_worker.py', repo/'sglang/python/sglang/srt/speculative/eagle_utils.py', repo/'sglang/python/sglang/srt/speculative/contrastive_core.py', repo/'sglang/python/sglang/srt/speculative/contrastive_utils.py', repo/'sglang/python/sglang/srt/managers/pure_cd_worker.py', repo/'sglang/python/sglang/srt/speculative/dcd_worker.py', repo/'sglang/python/sglang/srt/speculative/linear_dcd_worker.py', repo/'sglang/python/sglang/srt/speculative/lookahead_dcd_worker.py']; banned=['unsafe_probs','is_unsafe','safety_logits','EAGLE_SAFE','FORCE_ACCEPT','force_accept','_apply_ssd_strategy','_apply_force_accept','print_batch_info','debug_print','log_print','AutoTokenizer']; found=[]; [found.append((str(path.relative_to(repo)), token)) for path in files for token in banned if token in path.read_text()]; assert not found, found; print('OK static cleanup assertions')"

python -c "import inspect; from sglang.srt.speculative.eagle_worker import EAGLEWorker; from sglang.srt.speculative.eagle_utils import EagleDraftInput, EagleVerifyInput, EagleVerifyOutput; sig=inspect.signature(EAGLEWorker.draft_forward); draft_input_fields=set(getattr(EagleDraftInput, '__annotations__', {})); verify_input_fields=set(getattr(EagleVerifyInput, '__annotations__', {})); verify_output_fields=set(getattr(EagleVerifyOutput, '__annotations__', {})); required_draft_fields={'hidden_states','verified_id'}; required_verify_fields={'seq_lens_cpu','capture_hidden_mode','retrive_index','retrive_next_token','retrive_next_sibling','retrive_cum_len','draft_token','positions','draft_full_probs','root_full_probs','draft_selected_pos_list','hot_token_id'}; required_output_fields={'draft_input','verified_id','accept_length_per_req_cpu','accepted_indices'}; missing_draft=sorted(required_draft_fields-draft_input_fields); missing_verify=sorted(required_verify_fields-verify_input_fields); missing_output=sorted(required_output_fields-verify_output_fields); missing_methods=[name for name in ['prepare_for_verify','verify'] if not hasattr(EagleVerifyInput, name)]; print('OK eagle draft_forward', sig); print('OK eagle draft_input_missing', missing_draft); print('OK eagle verify_input_missing', missing_verify); print('OK eagle output_missing', missing_output); print('OK eagle method_missing', missing_methods); assert not missing_draft, missing_draft; assert not missing_verify, missing_verify; assert not missing_output, missing_output; assert not missing_methods, missing_methods"

python "$repo_dir/sglang/test/srt/test_contrastive_runtime.py"
python "$repo_dir/cos/scripts/release/test_offline_smoke_generation.py"

printf 'smoke_release_imports=ok\n'

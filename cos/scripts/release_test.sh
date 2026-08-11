#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
RELEASE_DIR="$SCRIPT_DIR/release"
source "$SCRIPT_DIR/release_common.sh"

command_name=${1:-env}
shift || true

conda_sh=${DCD_TEST_CONDA_SH:-${DCD_CONDA_SH:-}}
conda_env=${DCD_TEST_CONDA_ENV:-${DCD_CONDA_ENV:-}}
dcd_activate_python_environment "$conda_sh" "$conda_env" "release_test.sh"

run_env_check() {
    echo "release_root=$DCD_RELEASE_ROOT"
    echo "cos_root=$DCD_COS_ROOT"
    echo "python=$(command -v python)"
    python -V
    if command -v nvidia-smi >/dev/null 2>&1; then
        if ! nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader | head -n 4; then
            echo "warning: nvidia-smi is installed but GPU/driver query failed" >&2
        fi
    else
        echo "warning: nvidia-smi not found on PATH" >&2
    fi
    python - <<'PY'
import importlib
import os
import sys
from pathlib import Path

release_root = Path(os.environ["DCD_RELEASE_ROOT"])
if not ((3, 10) <= sys.version_info[:2] < (3, 13)):
    raise SystemExit(
        "unsupported Python version: "
        f"{sys.version_info.major}.{sys.version_info.minor}; expected >=3.10,<3.13 "
        "(Python 3.11 is the release target)"
    )

checks = ["hydra", "pybase64", "torch", "transformers", "sglang"]
results = {}
for name in checks:
    try:
        module = importlib.import_module(name)
        results[name] = getattr(module, "__file__", "built-in")
    except Exception as exc:  # noqa: BLE001
        results[name] = f"ERROR: {exc!r}"

print("sys_path_head=", sys.path[:5])
print("module_results=")
for key, value in results.items():
    print(f"  {key}: {value}")

errors = {key: value for key, value in results.items() if str(value).startswith("ERROR:")}
if errors:
    raise SystemExit(f"missing or broken dependencies: {errors}")

sglang_path = results.get("sglang", "")
if isinstance(sglang_path, str) and not sglang_path.startswith("ERROR:"):
    expected = str(release_root / "sglang" / "python")
    from_release_tree = sglang_path.startswith(expected)
    print(f"sglang_from_release_tree={from_release_tree}")
    if not from_release_tree:
        raise SystemExit(f"sglang did not resolve from the release tree: {sglang_path}")
PY
}

case "$command_name" in
    env)
        run_env_check
        ;;
    imports)
        exec "$RELEASE_DIR/smoke_release_imports.sh" "$@"
        ;;
    smoke)
        exec "$RELEASE_DIR/smoke_release_generation.sh" "$@"
        ;;
    system)
        exec "$RELEASE_DIR/smoke_release_system.sh" "$@"
        ;;
    stress)
        exec "$RELEASE_DIR/stress_release_gsm8k.sh" "$@"
        ;;
    all)
        run_env_check
        "$RELEASE_DIR/smoke_release_imports.sh"
        "$RELEASE_DIR/smoke_release_system.sh"
        ;;
    *)
        echo "usage: $0 [env|imports|smoke|system|stress|all]" >&2
        exit 1
        ;;
esac

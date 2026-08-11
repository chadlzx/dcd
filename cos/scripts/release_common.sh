#!/usr/bin/env bash

DCD_COS_SCRIPTS_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
DCD_COS_ROOT=$(cd "$DCD_COS_SCRIPTS_DIR/.." && pwd)
DCD_RELEASE_ROOT=$(cd "$DCD_COS_ROOT/.." && pwd)
DCD_RELEASE_SGLANG_PYTHON="$DCD_RELEASE_ROOT/sglang/python"
DCD_RELEASE_TEST_OUTPUT_ROOT=${DCD_RELEASE_TEST_OUTPUT_ROOT:-$DCD_RELEASE_ROOT/outputs/release-test}
DCD_RELEASE_TEST_SMOKE_OUTPUT_DIR=${DCD_RELEASE_TEST_SMOKE_OUTPUT_DIR:-$DCD_RELEASE_TEST_OUTPUT_ROOT/smoke}
DCD_RELEASE_TEST_SYSTEM_OUTPUT_DIR=${DCD_RELEASE_TEST_SYSTEM_OUTPUT_DIR:-$DCD_RELEASE_TEST_OUTPUT_ROOT/system}
DCD_TORCH_EXTENSIONS_DIR=${DCD_TORCH_EXTENSIONS_DIR:-/tmp/dcd-torch-extensions-${USER:-user}}
DCD_FLASHINFER_WORKSPACE_BASE=${DCD_FLASHINFER_WORKSPACE_BASE:-/tmp/dcd-flashinfer-${USER:-user}}

export DCD_COS_SCRIPTS_DIR
export DCD_COS_ROOT
export DCD_RELEASE_ROOT
export DCD_RELEASE_SGLANG_PYTHON
export DCD_RELEASE_TEST_OUTPUT_ROOT
export DCD_RELEASE_TEST_SMOKE_OUTPUT_DIR
export DCD_RELEASE_TEST_SYSTEM_OUTPUT_DIR
mkdir -p "$DCD_TORCH_EXTENSIONS_DIR"
mkdir -p "$DCD_FLASHINFER_WORKSPACE_BASE"
export TORCH_EXTENSIONS_DIR="${TORCH_EXTENSIONS_DIR:-$DCD_TORCH_EXTENSIONS_DIR}"
export FLASHINFER_WORKSPACE_BASE="${FLASHINFER_WORKSPACE_BASE:-$DCD_FLASHINFER_WORKSPACE_BASE}"
export PYTHONPATH="$DCD_RELEASE_SGLANG_PYTHON:$DCD_RELEASE_ROOT/cos${PYTHONPATH:+:$PYTHONPATH}"

dcd_find_default_conda_sh() {
    local candidate conda_root

    if [[ -n "${CONDA_EXE:-}" ]]; then
        conda_root=$(cd "$(dirname "$CONDA_EXE")/.." && pwd)
        candidate="$conda_root/etc/profile.d/conda.sh"
        if [[ -f "$candidate" ]]; then
            printf '%s\n' "$candidate"
            return 0
        fi
    fi

    if command -v conda >/dev/null 2>&1; then
        conda_root=$(conda info --base 2>/dev/null || true)
        if [[ -n "$conda_root" ]]; then
            candidate="$conda_root/etc/profile.d/conda.sh"
            if [[ -f "$candidate" ]]; then
                printf '%s\n' "$candidate"
                return 0
            fi
        fi
    fi

    for candidate in \
        "$HOME/miniconda3/etc/profile.d/conda.sh" \
        "$HOME/anaconda3/etc/profile.d/conda.sh"
    do
        if [[ -f "$candidate" ]]; then
            printf '%s\n' "$candidate"
            return 0
        fi
    done

    return 1
}

dcd_activate_python_environment() {
    local conda_sh="$1"
    local conda_env="$2"
    local current_python=""
    local script_name="${3:-script}"

    if [[ -z "$conda_env" ]]; then
        if ! command -v python >/dev/null 2>&1; then
            echo "python is not on PATH; activate the DCD virtual environment first" >&2
            exit 1
        fi
        return 0
    fi

    if [[ -n "${CONDA_DEFAULT_ENV:-}" && "$CONDA_DEFAULT_ENV" == "$conda_env" ]]; then
        current_python=$(command -v python 2>/dev/null || true)
        if [[ -n "$current_python" && -n "${CONDA_PREFIX:-}" && "$current_python" == "$CONDA_PREFIX"/bin/* ]]; then
            return 0
        fi
    fi

    if [[ -z "$conda_sh" ]]; then
        conda_sh=$(dcd_find_default_conda_sh || true)
    fi

    if [[ -n "$conda_sh" ]]; then
        source "$conda_sh"
        set +u
        conda activate "$conda_env"
        set -u
        return 0
    fi

    if ! command -v python >/dev/null 2>&1; then
        echo "unable to locate conda.sh and python is not on PATH; set DCD_CONDA_SH or run from a prepared Python environment" >&2
        exit 1
    fi

    echo "unable to activate Conda environment '$conda_env' for $script_name; set DCD_CONDA_SH or activate the environment first" >&2
    exit 1
}

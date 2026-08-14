# DCD

Official runtime and experiment package for **Decoupled Contrastive Decoding
via Expert-Aligned Drafting**.

This repository is the minimal code artifact accompanying the paper. It
contains the CoS-based experiment configurations and launch scripts together
with the SGLang runtime required to execute DCD and its retained comparison
methods. It does not contain paper tables, generated paper artifacts, benchmark
data, model weights, cached answers, or the original result files used to
produce the paper's numbers.

## Release scope

- `cos/`: benchmark configuration, launchers, dataset loaders, and validation
  scripts.
- `sglang/python/`: the vendored SGLang Python runtime with the DCD changes.
- `sglang/test/srt/`: focused DCD/NGRAM-DCD correctness tests.

The public runtime methods are `cd`, `dcd`, `scd`, and `cos`. The n-gram
variant uses `--speculative-algorithm NGRAM_DCD`. The retained experiment
configs also expose the expert-only, amateur-only, and EAGLE3 baselines.

This is a one-time research artifact (`v0.1.0`). No continuing maintenance or
stable public API is promised. Critical reproducibility or security fixes may
still be made at the authors' discretion.

## Reference environment

The release targets Linux with Python 3.11, CUDA 12.8, and an NVIDIA GPU. The
vendored runtime pins PyTorch 2.8.0, Transformers 4.56.1, `sgl-kernel` 0.3.13,
and FlashInfer 0.4.0rc1 in `sglang/python/pyproject.toml`. Exact GPU memory
requirements depend on the selected expert, amateur, and draft checkpoints;
the main 8B/1B/EAGLE3 configuration should be run on an 80 GB-class GPU.

The release was validated on an NVIDIA H200 (143,771 MiB, compute capability
9.0) with driver 595.71.05, Python 3.11.15, CUDA 12.8, and PyTorch
2.8.0+cu128. The full method matrix completed generation, and DCD, NGRAM-DCD,
SCD, and CoS also completed probabilistic generation with
`temperature=0.8`, `top_p=0.8`, and `top_k=20`. This is the tested reference
environment, not a claim that every compatible system has been validated.

## Installation

Create a fresh environment; do not rely on an existing Conda `base`
environment:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel
python -m pip install --no-build-isolation -r requirements.txt
```

`requirements.txt` installs the local SGLang fork in editable mode and the CoS
dependencies. Model checkpoints and benchmark datasets remain external and
retain their own licenses and access requirements.

The source archive is small, but a cold installation of the pinned PyTorch and
CUDA runtime stack is not: budget at least 15 GB of free space for the virtual
environment and pip's temporary/cache files. If a configured package mirror is
missing release candidates or returns an index error, retry against a complete
index, for example:

```bash
python -m pip install --no-build-isolation \
  --index-url https://pypi.org/simple \
  -r requirements.txt
```

Run the environment and import gates before any GPU job:

```bash
python -m pip check
bash cos/scripts/release_test.sh env
bash cos/scripts/release_test.sh imports
```

On a CPU-only host, the import gate checks the portable modules and reports the
GPU-only worker imports as skipped. On a GPU host it imports the full worker
set; if NVIDIA tooling is visible but PyTorch cannot use CUDA, the gate fails.

## Models

The default smoke configuration uses:

- expert: `meta-llama/Llama-3.1-8B-Instruct`
- amateur: `meta-llama/Llama-3.2-1B-Instruct`
- EAGLE3 drafter: `yuhuili/EAGLE3-LLaMA3.1-Instruct-8B`

Download access is not granted by this repository. Accept each upstream model
license and either pre-populate the Hugging Face cache or point the smoke
script at local paths.

## Quick GPU smoke test

With the three checkpoints available locally:

```bash
export DCD_SMOKE_MODEL_PRESET=custom
export DCD_SMOKE_TARGET_MODEL=/path/to/Llama-3.1-8B-Instruct
export DCD_SMOKE_SMALL_MODEL=/path/to/Llama-3.2-1B-Instruct
export DCD_SMOKE_DRAFT_MODEL=/path/to/EAGLE3-LLaMA3.1-Instruct-8B
export DCD_SMOKE_METHOD=sglang_dcd
bash cos/scripts/release_test.sh smoke
```

The command must produce non-empty generated text and token-count metadata.
Run the retained method matrix with:

```bash
bash cos/scripts/release_test.sh system
```

Smoke artifacts are written under `outputs/release-test/` and are ignored by
Git.

## Benchmark data

No benchmark examples are redistributed. Prepare the datasets from their
original Hugging Face repositories:

```bash
python cos/scripts/prepare_datasets.py \
  --output-root /path/to/dcd-data \
  --datasets gsm8k mmlu cnndm humaneval
export DCD_DATA_ROOT=/path/to/dcd-data
```

Each loader also accepts a dataset-specific override such as
`DCD_GSM8K_DATASET_PATH`. See `cos/src/mydatasets/README.md` and
`THIRD_PARTY_ASSETS.md` before downloading or using any dataset.

The HumanEval loader executes generated Python in a subprocess. Run it only in
an isolated sandbox with no credentials or sensitive filesystem access.

## Benchmark launcher

Inspect the complete matrix without starting jobs:

```bash
bash cos/scripts/benchmark/cluster_benchmark_main.sh --dry-run
```

The default matrix covers GSM8K, HumanEval, MMLU, and CNN/DailyMail across the
retained baselines and DCD variants. Use the documented `DCD_BENCHMARK_*`
environment variables to select models, methods, datasets, output paths, and
cluster submission behavior.

## Runtime limits

- `scd` and `cos` require `page_size=1`.
- `scd` and `cos` do not support DP attention or `dp_size > 1`.
- `cos` requires `max_running_requests=1`.
- Performance numbers are hardware-, driver-, model-, and workload-sensitive.

## Provenance and license

The software is released under Apache-2.0. The SGLang subtree is derived from
upstream commit `59911195417ec64a8055a163cdcb9d089532f0a8`; see `NOTICE` for
the retained modifications. Dataset and model terms are separate from the
software license and are summarized in `THIRD_PARTY_ASSETS.md`.

## Citation

The accompanying paper is available as
[arXiv:2608.12913](https://arxiv.org/abs/2608.12913). GitHub renders the full
citation metadata from `CITATION.cff`.

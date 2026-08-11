# Dataset assets

The DCD release includes loader code and self-authored zero-shot prompt
templates only. It does not redistribute benchmark rows, few-shot examples,
answer caches, or model outputs.

Review `THIRD_PARTY_ASSETS.md`, then prepare pinned snapshots outside this
repository:

```bash
python cos/scripts/prepare_datasets.py \
  --output-root /path/to/dcd-data \
  --datasets gsm8k mmlu cnndm humaneval
export DCD_DATA_ROOT=/path/to/dcd-data
```

The expected layout is:

```text
/path/to/dcd-data/
  gsm8k/
  mmlu/
  cnndm/
  humaneval/
```

Each directory must be a Hugging Face `Dataset` or `DatasetDict` produced by
`save_to_disk()`. A per-dataset path overrides the common root:

- `DCD_GSM8K_DATASET_PATH`
- `DCD_MMLU_DATASET_PATH`
- `DCD_CNNDM_DATASET_PATH`
- `DCD_HUMANEVAL_DATASET_PATH`

Few-shot mode is intentionally unsupported because the release does not ship
few-shot examples. Use `dataset.use_fewshot=false`.

HumanEval executes generated Python. Use an isolated sandbox without secrets,
network credentials, or access to sensitive files.

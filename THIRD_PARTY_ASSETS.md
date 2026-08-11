# Third-party assets

This repository redistributes no benchmark examples, model weights, or model
cache files. Users must obtain every asset from its original source and comply
with the source terms. The repository's Apache-2.0 license applies only to the
software in this repository.

| Asset | Source | Released code expectation |
|---|---|---|
| GSM8K | `https://huggingface.co/datasets/openai/gsm8k` | Download revision `e53f048856ff4f594e959d75785d2c2d37b678ee`, configuration `main` |
| MMLU | `https://huggingface.co/datasets/cais/mmlu` | Download revision `c30699e8356da336a370243923dbaf21066bb9fe`, configuration `all` |
| CNN/DailyMail | `https://huggingface.co/datasets/abisee/cnn_dailymail` | Download revision `96df5e686bee6baa90b8bee7c28b81fa3fa6223d`, configuration `3.0.0`; review the underlying news-source terms before use or redistribution |
| HumanEval | `https://huggingface.co/datasets/openai/openai_humaneval` | Download revision `7dce6050a7d6d172f3cc5c32aa97f52fa1a2e544`, configuration `openai_humaneval`; execute generated code only in a sandbox |
| Llama 3.1/3.2 | `https://huggingface.co/meta-llama` | Accept Meta's applicable model license and access conditions |
| Qwen3 | `https://huggingface.co/Qwen` | Review the license attached to each selected checkpoint |
| EAGLE3 draft checkpoints | `https://huggingface.co/yuhuili` and `https://huggingface.co/Tengyunw` | Review the license and upstream model conditions for each checkpoint |

The pinned revisions above identify the dataset snapshots used by the loader
preparation script; they do not grant redistribution rights. Before public
release, verify that the linked source pages and terms remain available.

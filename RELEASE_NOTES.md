# DCD v0.1.0

This is the initial research-artifact release for *Decoupled Contrastive
Decoding via Expert-Aligned Drafting*.

Paper: https://arxiv.org/abs/2608.12913

## Included

- The minimal CoS experiment package and launch configurations.
- The vendored SGLang Python runtime required by DCD, NGRAM-DCD, SCD, CoS,
  vanilla contrastive decoding, EAGLE3, and the retained baselines.
- Focused correctness, import, environment, dry-run, and GPU smoke gates.
- Apache-2.0 licensing, upstream provenance, third-party asset policy, and
  citation metadata.

Benchmark datasets, model weights, cached answers, run logs, result files, and
paper-generation sources are intentionally not included.

## Reference environment

The release was validated with Python 3.11.15, CUDA 12.8, PyTorch 2.8.0+cu128,
and an NVIDIA H200 using driver 595.71.05. All advertised generation paths
completed on the H200. DCD, NGRAM-DCD, SCD, and CoS additionally completed a
probabilistic-generation audit with `temperature=0.8`, `top_p=0.8`, and
`top_k=20`. The focused contrastive runtime suite passes all 23 CPU tests.

## Known limits

- SCD and CoS require `page_size=1`.
- SCD and CoS do not support DP attention or `dp_size > 1`.
- CoS requires `max_running_requests=1`.
- Performance depends on the hardware, driver, models, and workload.

This is a one-time research artifact. No stable public API or continuing
maintenance is promised; critical reproducibility or security corrections may
be made at the authors' discretion.

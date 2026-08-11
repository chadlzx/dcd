#!/usr/bin/env python
"""Download pinned benchmark snapshots and save them outside the repository."""

import argparse
from pathlib import Path

from datasets import load_dataset


DATASETS = {
    "gsm8k": {
        "path": "openai/gsm8k",
        "name": "main",
        "revision": "e53f048856ff4f594e959d75785d2c2d37b678ee",
    },
    "mmlu": {
        "path": "cais/mmlu",
        "name": "all",
        "revision": "c30699e8356da336a370243923dbaf21066bb9fe",
    },
    "cnndm": {
        "path": "abisee/cnn_dailymail",
        "name": "3.0.0",
        "revision": "96df5e686bee6baa90b8bee7c28b81fa3fa6223d",
    },
    "humaneval": {
        "path": "openai/openai_humaneval",
        "name": "openai_humaneval",
        "revision": "7dce6050a7d6d172f3cc5c32aa97f52fa1a2e544",
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Download pinned public benchmark snapshots and save them with "
            "datasets.save_to_disk(). Review each dataset's terms first."
        )
    )
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument(
        "--datasets",
        nargs="+",
        choices=sorted(DATASETS),
        default=sorted(DATASETS),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_root = args.output_root.expanduser().resolve()
    output_root.mkdir(parents=True, exist_ok=True)

    for dataset_name in args.datasets:
        destination = output_root / dataset_name
        if destination.exists():
            raise SystemExit(
                f"Refusing to overwrite existing path: {destination}. "
                "Choose a new output root or remove that path explicitly after inspecting it."
            )

        spec = DATASETS[dataset_name]
        print(
            f"loading {dataset_name}: {spec['path']} / {spec['name']} "
            f"@ {spec['revision']}"
        )
        dataset = load_dataset(
            spec["path"],
            spec["name"],
            revision=spec["revision"],
        )
        dataset.save_to_disk(str(destination))
        print(f"saved {dataset_name} to {destination}")


if __name__ == "__main__":
    main()

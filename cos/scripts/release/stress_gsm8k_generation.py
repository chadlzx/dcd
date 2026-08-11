#!/usr/bin/env python
"""Run a GSM8K offline generation stress test with SGLang Engine."""

from __future__ import annotations

import argparse
import asyncio
import ast
import json
import re
import time
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

RELEASE_ROOT = Path(__file__).resolve().parents[3]
LOCAL_SGLANG_PATH = RELEASE_ROOT / "sglang" / "python"
LOCAL_COS_PATH = RELEASE_ROOT / "cos"
for candidate in (str(LOCAL_SGLANG_PATH), str(LOCAL_COS_PATH)):
    if candidate not in sys.path:
        sys.path.insert(0, candidate)

import sglang as sgl

INVALID = -9999999


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", required=True)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--tokenizer-path")
    parser.add_argument("--small-model-path")
    parser.add_argument("--draft-model-path")
    parser.add_argument("--dataset-path", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--num-questions", type=int, default=200)
    parser.add_argument("--num-shots", type=int, default=5)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--parallel", type=int, default=8)
    parser.add_argument("--context-length", type=int, default=2048)
    parser.add_argument("--mem-fraction-static", type=float, default=0.2)
    parser.add_argument("--max-running-requests", type=int, default=1)
    parser.add_argument("--tp-size", type=int, default=1)
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--contrastive-alpha", type=float)
    parser.add_argument("--contrastive-temperature", type=float, default=1.0)
    parser.add_argument("--contrastive-plausibility-threshold", type=float, default=0.1)
    parser.add_argument("--speculative-num-steps", type=int, default=1)
    parser.add_argument("--speculative-num-draft-tokens", type=int)
    parser.add_argument("--speculative-eagle-topk", type=int, default=1)
    parser.add_argument("--speculative-ngram-min-match-window-size", type=int, default=1)
    parser.add_argument("--speculative-ngram-max-match-window-size", type=int, default=12)
    parser.add_argument("--speculative-ngram-min-bfs-breadth", type=int, default=1)
    parser.add_argument("--speculative-ngram-max-bfs-breadth", type=int, default=1)
    parser.add_argument("--speculative-ngram-match-type", default="BFS")
    parser.add_argument("--speculative-ngram-branch-length", type=int, default=18)
    parser.add_argument("--speculative-ngram-capacity", type=int, default=10000000)
    parser.add_argument(
        "--speculative-eagle-record-aux-tensors",
        action="store_true",
        help=argparse.SUPPRESS,
    )
    return parser.parse_args()


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows = []
    with path.open() as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_gsm8k_rows(dataset_path: Path) -> List[Dict[str, str]]:
    if dataset_path.is_file():
        return read_jsonl(dataset_path)

    try:
        from datasets import load_from_disk
    except ImportError as exc:
        raise SystemExit(
            "datasets is required to read an on-disk HuggingFace GSM8K dataset; "
            "pass a JSONL --dataset-path or install datasets"
        ) from exc

    dataset = load_from_disk(str(dataset_path))
    if isinstance(dataset, dict) or hasattr(dataset, "keys"):
        dataset = dataset["test"]
    return [dict(row) for row in dataset]


def get_one_example(rows: List[Dict[str, str]], index: int, include_answer: bool) -> str:
    text = "Question: " + rows[index]["question"] + "\nAnswer:"
    if include_answer:
        text += " " + rows[index]["answer"]
    return text


def get_few_shot_examples(rows: List[Dict[str, str]], num_shots: int) -> str:
    return "".join(get_one_example(rows, i, True) + "\n\n" for i in range(num_shots))


def get_answer_value(answer: str) -> Any:
    answer = answer.replace(",", "")
    match = re.search(r"####\s*(-?\d+(?:\.\d+)?)", answer)
    if match:
        try:
            return round(float(match.group(1)))
        except ValueError:
            return INVALID

    numbers = re.findall(r"(?<!\d)-?\d+(?:\.\d+)?", answer)
    if not numbers:
        return INVALID
    try:
        value = ast.literal_eval(numbers[-1])
    except (SyntaxError, ValueError):
        return INVALID
    if isinstance(value, float):
        return round(value)
    return value


def method_engine_options(args: argparse.Namespace) -> Dict[str, Any]:
    steps = args.speculative_num_steps
    draft_tokens = args.speculative_num_draft_tokens or steps
    alpha = args.contrastive_alpha
    options: Dict[str, Any] = {}

    if args.method in {"sglang_large", "sglang_small"}:
        return {}
    elif args.method == "sglang_cd":
        options.update(
            speculative_algorithm="PURE_CONTRASTIVE",
            contrastive_method="cd",
            contrastive_alpha=0.1 if alpha is None else alpha,
            contrastive_amateur_model_path=args.small_model_path,
        )
    elif args.method in {"sglang_dcd", "sglang_dcd_full"}:
        options.update(
            speculative_algorithm="CONTRASTIVE",
            contrastive_method="dcd",
            contrastive_alpha=0.1 if alpha is None else alpha,
            contrastive_amateur_model_path=args.small_model_path,
            speculative_draft_model_path=args.draft_model_path,
            speculative_num_steps=steps,
            speculative_num_draft_tokens=draft_tokens,
            speculative_eagle_topk=args.speculative_eagle_topk,
        )
    elif args.method == "sglang_ngram_dcd":
        options.update(
            speculative_algorithm="NGRAM_DCD",
            contrastive_alpha=0.1 if alpha is None else alpha,
            contrastive_amateur_model_path=args.small_model_path,
            speculative_num_draft_tokens=draft_tokens,
            speculative_ngram_min_match_window_size=args.speculative_ngram_min_match_window_size,
            speculative_ngram_max_match_window_size=args.speculative_ngram_max_match_window_size,
            speculative_ngram_min_bfs_breadth=args.speculative_ngram_min_bfs_breadth,
            speculative_ngram_max_bfs_breadth=args.speculative_ngram_max_bfs_breadth,
            speculative_ngram_match_type=args.speculative_ngram_match_type,
            speculative_ngram_branch_length=args.speculative_ngram_branch_length,
            speculative_ngram_capacity=args.speculative_ngram_capacity,
        )
    elif args.method == "sglang_scd":
        options.update(
            speculative_algorithm="SCD",
            contrastive_method="scd",
            contrastive_alpha=0.0 if alpha is None else alpha,
            contrastive_amateur_model_path=args.small_model_path,
            scd_enable_lazy_bonus_forward=True,
            speculative_num_steps=steps,
            speculative_num_draft_tokens=draft_tokens,
            speculative_eagle_topk=args.speculative_eagle_topk,
        )
    elif args.method == "sglang_cos":
        options.update(
            speculative_algorithm="SCD",
            contrastive_method="cos",
            contrastive_alpha=0.0 if alpha is None else alpha,
            contrastive_amateur_model_path=args.small_model_path,
            scd_enable_lazy_bonus_forward=True,
            scd_enable_speculative_lookahead=True,
            speculative_num_steps=steps,
            speculative_num_draft_tokens=draft_tokens,
            speculative_eagle_topk=args.speculative_eagle_topk,
        )
    else:
        raise SystemExit(f"unsupported method: {args.method}")

    options["contrastive_temperature"] = args.contrastive_temperature
    options["contrastive_plausibility_threshold"] = args.contrastive_plausibility_threshold
    if args.speculative_eagle_record_aux_tensors:
        options["speculative_eagle_record_aux_tensors"] = True
    return {key: value for key, value in options.items() if value is not None}


async def run_generations(
    engine: Any,
    prompts: List[str],
    sampling_params: Dict[str, Any],
    parallel: int,
) -> List[Dict[str, Any]]:
    semaphore = asyncio.Semaphore(parallel)

    async def run_one(index: int, prompt: str) -> Dict[str, Any]:
        async with semaphore:
            start = time.perf_counter()
            try:
                response = await engine.async_generate(prompt, sampling_params)
            except Exception as exc:  # noqa: BLE001 - preserve per-sample failure details.
                return {
                    "index": index,
                    "status": "error",
                    "error": repr(exc),
                    "latency": time.perf_counter() - start,
                }
            response["index"] = index
            response["status"] = "ok"
            response["latency"] = time.perf_counter() - start
            return response

    return await asyncio.gather(
        *(run_one(index, prompt) for index, prompt in enumerate(prompts))
    )


def sum_meta(outputs: Iterable[Dict[str, Any]], key: str) -> float:
    total = 0.0
    for output in outputs:
        meta = output.get("meta_info") or {}
        value = meta.get(key)
        if isinstance(value, (int, float)):
            total += value
    return total


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    rows = load_gsm8k_rows(Path(args.dataset_path))
    if args.num_questions + args.num_shots > len(rows):
        raise SystemExit(
            f"requested {args.num_questions} questions + {args.num_shots} shots, "
            f"but dataset has only {len(rows)} rows"
        )

    few_shot_examples = get_few_shot_examples(rows, args.num_shots)
    eval_rows = rows[: args.num_questions]
    prompts = [few_shot_examples + get_one_example(rows, i, False) for i in range(args.num_questions)]
    labels = [get_answer_value(row["answer"]) for row in eval_rows]
    if any(label == INVALID for label in labels):
        raise SystemExit("failed to parse at least one GSM8K label")

    engine_config: Dict[str, Any] = {
        "model_path": args.model_path,
        "tokenizer_path": args.tokenizer_path or args.model_path,
        "trust_remote_code": True,
        "dtype": args.dtype,
        "tp_size": args.tp_size,
        "disable_cuda_graph": True,
        "context_length": args.context_length,
        "mem_fraction_static": args.mem_fraction_static,
        "max_running_requests": args.max_running_requests,
        "log_level": "error",
    }
    engine_config.update(method_engine_options(args))

    sampling_params = {
        "temperature": args.temperature,
        "max_new_tokens": args.max_new_tokens,
        "top_p": 1.0,
        "top_k": -1,
        "stop": ["Question", "Assistant:", "<|separator|>"],
    }

    request_payload = {
        "method": args.method,
        "model_path": args.model_path,
        "contrastive_alpha": args.contrastive_alpha,
        "num_questions": args.num_questions,
        "num_shots": args.num_shots,
        "parallel": args.parallel,
        "sampling_params": sampling_params,
        "engine_config": engine_config,
        "dataset_path": str(args.dataset_path),
    }
    (output_dir / "request.json").write_text(
        json.dumps(request_payload, ensure_ascii=False, indent=2)
    )

    print(
        "starting GSM8K stress: "
        f"method={args.method} samples={args.num_questions} parallel={args.parallel} "
        f"mem_fraction_static={args.mem_fraction_static} "
        f"max_running_requests={args.max_running_requests}"
    )
    start = time.perf_counter()
    engine = sgl.Engine(**engine_config)
    try:
        outputs = asyncio.run(run_generations(engine, prompts, sampling_params, args.parallel))
    finally:
        engine.shutdown()
    latency = time.perf_counter() - start

    output_path = output_dir / "outputs.jsonl"
    with output_path.open("w") as handle:
        for output in outputs:
            handle.write(json.dumps(output, ensure_ascii=False) + "\n")

    failures = [output for output in outputs if output.get("status") != "ok"]
    preds = []
    for output in outputs:
        if output.get("status") != "ok":
            preds.append(INVALID)
            continue
        text = output.get("text", "")
        if isinstance(text, list):
            text = "".join(str(part) for part in text)
        preds.append(get_answer_value(str(text)))

    correct = sum(1 for pred, label in zip(preds, labels) if pred == label)
    invalid = sum(1 for pred in preds if pred == INVALID)
    completion_tokens = int(sum_meta(outputs, "completion_tokens"))
    prompt_tokens = int(sum_meta(outputs, "prompt_tokens"))
    spec_verify_ct = int(sum_meta(outputs, "spec_verify_ct"))

    summary = {
        "method": args.method,
        "model_path": args.model_path,
        "contrastive_alpha": args.contrastive_alpha,
        "speculative_num_steps": args.speculative_num_steps,
        "speculative_num_draft_tokens": args.speculative_num_draft_tokens,
        "speculative_eagle_topk": args.speculative_eagle_topk,
        "speculative_eagle_record_aux_tensors": args.speculative_eagle_record_aux_tensors,
        "status": "failed" if failures else "ok",
        "num_questions": args.num_questions,
        "num_failures": len(failures),
        "accuracy": correct / args.num_questions,
        "invalid": invalid / args.num_questions,
        "latency": latency,
        "output_throughput": completion_tokens / latency if latency > 0 else 0.0,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "spec_verify_ct": spec_verify_ct,
        "verify_per_output_token": (
            spec_verify_ct / completion_tokens if completion_tokens > 0 else 0.0
        ),
        "tokens_per_verify": (
            completion_tokens / spec_verify_ct if spec_verify_ct > 0 else None
        ),
        "mem_fraction_static": args.mem_fraction_static,
        "max_running_requests": args.max_running_requests,
        "parallel": args.parallel,
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2)
    )

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if failures:
        first_failure = failures[0]
        raise SystemExit(f"stress_gsm8k=failed first_failure={first_failure}")
    print("stress_gsm8k=ok")


if __name__ == "__main__":
    main()

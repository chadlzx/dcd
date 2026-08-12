#!/usr/bin/env python
import argparse
import asyncio
import json
import os
import sys
from pathlib import Path

RELEASE_ROOT = Path(__file__).resolve().parents[2]
LOCAL_SGLANG_PATH = RELEASE_ROOT / "sglang" / "python"
LOCAL_COS_PATH = RELEASE_ROOT / "cos"
for candidate in (str(LOCAL_SGLANG_PATH), str(LOCAL_COS_PATH)):
    if candidate not in sys.path:
        sys.path.insert(0, candidate)

import sglang as sgl
from transformers import AutoTokenizer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run an offline smoke generation request."
    )
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--tokenizer-path")
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--response-path", required=True)
    parser.add_argument("--request-path")
    parser.add_argument("--method", required=True)
    parser.add_argument("--algorithm", required=True)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--top-k", type=int, default=-1)
    parser.add_argument("--max-new-tokens", type=int, default=16)
    parser.add_argument("--context-length", type=int, default=1024)
    parser.add_argument("--mem-fraction-static", type=float, default=0.35)
    parser.add_argument("--tp-size", type=int, default=1)
    parser.add_argument("--require-meta", action="store_true")
    parser.add_argument(
        "--use-chat-template", choices=["auto", "always", "never"], default="auto"
    )
    parser.add_argument("--small-model-path")
    parser.add_argument("--draft-model-path")
    parser.add_argument("--speculative-algorithm")
    parser.add_argument("--contrastive-method")
    parser.add_argument("--contrastive-alpha", type=float)
    parser.add_argument("--contrastive-temperature", type=float)
    parser.add_argument("--contrastive-plausibility-threshold", type=float)
    parser.add_argument("--speculative-num-steps", type=int)
    parser.add_argument("--speculative-num-draft-tokens", type=int)
    parser.add_argument("--speculative-eagle-topk", type=int)
    parser.add_argument("--speculative-ngram-min-match-window-size", type=int)
    parser.add_argument("--speculative-ngram-max-match-window-size", type=int)
    parser.add_argument("--speculative-ngram-min-bfs-breadth", type=int)
    parser.add_argument("--speculative-ngram-max-bfs-breadth", type=int)
    parser.add_argument("--speculative-ngram-match-type")
    parser.add_argument("--speculative-ngram-branch-length", type=int)
    parser.add_argument("--speculative-ngram-capacity", type=int)
    parser.add_argument("--scd-enable-lazy-bonus-forward", action="store_true")
    parser.add_argument("--scd-enable-speculative-lookahead", action="store_true")
    return parser.parse_args()


def should_use_chat_template(mode: str, tokenizer_path: str) -> bool:
    if mode == "always":
        return True
    if mode == "never":
        return False

    normalized = tokenizer_path.lower()
    return "instruct" in normalized or normalized.endswith("-it") or "/it" in normalized


def run_engine_generation(
    engine_config: dict,
    prompt: str,
    sampling_params: dict,
) -> dict:
    """Run the synchronous Engine API with an explicit event-loop lifecycle."""
    loop = asyncio.new_event_loop()
    engine = None
    try:
        engine = sgl.Engine(**engine_config)
        # Engine startup may replace or clear the policy's current loop while
        # bringing up its scheduler subprocesses. Bind ours immediately before
        # the synchronous API asks asyncio.get_event_loop().
        asyncio.set_event_loop(loop)
        return engine.generate(prompt=prompt, sampling_params=sampling_params)
    finally:
        try:
            if engine is not None:
                engine.shutdown()
        finally:
            asyncio.set_event_loop(None)
            loop.close()


def main() -> None:
    args = parse_args()

    # Keep the offline smoke path detached from inherited proxy settings.
    for key in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY"):
        os.environ.pop(key, None)

    tokenizer_path = args.tokenizer_path or args.model_path
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, trust_remote_code=True)
    use_chat_template = should_use_chat_template(args.use_chat_template, tokenizer_path)

    prompt = args.prompt
    if use_chat_template:
        prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
        )

    engine_config = {
        "model_path": args.model_path,
        "tokenizer_path": tokenizer_path,
        "trust_remote_code": True,
        "dtype": "bfloat16",
        "tp_size": args.tp_size,
        "disable_cuda_graph": True,
        "context_length": args.context_length,
        "mem_fraction_static": args.mem_fraction_static,
        "max_running_requests": 1,
    }

    optional_values = {
        "speculative_algorithm": args.speculative_algorithm,
        "contrastive_method": args.contrastive_method,
        "contrastive_amateur_model_path": args.small_model_path,
        "speculative_draft_model_path": args.draft_model_path,
        "contrastive_alpha": args.contrastive_alpha,
        "contrastive_temperature": args.contrastive_temperature,
        "contrastive_plausibility_threshold": args.contrastive_plausibility_threshold,
        "speculative_num_steps": args.speculative_num_steps,
        "speculative_num_draft_tokens": args.speculative_num_draft_tokens,
        "speculative_eagle_topk": args.speculative_eagle_topk,
        "speculative_ngram_min_match_window_size": args.speculative_ngram_min_match_window_size,
        "speculative_ngram_max_match_window_size": args.speculative_ngram_max_match_window_size,
        "speculative_ngram_min_bfs_breadth": args.speculative_ngram_min_bfs_breadth,
        "speculative_ngram_max_bfs_breadth": args.speculative_ngram_max_bfs_breadth,
        "speculative_ngram_match_type": args.speculative_ngram_match_type,
        "speculative_ngram_branch_length": args.speculative_ngram_branch_length,
        "speculative_ngram_capacity": args.speculative_ngram_capacity,
    }
    for key, value in optional_values.items():
        if value is not None:
            engine_config[key] = value

    if args.scd_enable_lazy_bonus_forward:
        engine_config["scd_enable_lazy_bonus_forward"] = True
    if args.scd_enable_speculative_lookahead:
        engine_config["scd_enable_speculative_lookahead"] = True

    request_payload = {
        "method": args.method,
        "algorithm": args.algorithm,
        "prompt": args.prompt,
        "formatted_prompt": prompt,
        "sampling_params": {
            "temperature": args.temperature,
            "max_new_tokens": args.max_new_tokens,
            "top_p": args.top_p,
            "top_k": args.top_k,
            "stop": None,
        },
        "engine_config": engine_config,
        "use_chat_template": use_chat_template,
    }
    if args.request_path:
        Path(args.request_path).write_text(
            json.dumps(request_payload, ensure_ascii=False, indent=2)
        )

    response = run_engine_generation(
        engine_config=engine_config,
        prompt=prompt,
        sampling_params=request_payload["sampling_params"],
    )

    response_path = Path(args.response_path)
    response_path.write_text(json.dumps(response, ensure_ascii=False, indent=2))

    text = response.get("text")
    if isinstance(text, list):
        text = "".join(str(part) for part in text)
    if not isinstance(text, str) or not text.strip():
        raise SystemExit(f"empty generation response: {response}")

    meta_info = response.get("meta_info")
    if args.require_meta:
        if not isinstance(meta_info, dict):
            raise SystemExit(
                f"missing meta_info for {args.method}/{args.algorithm}: {response}"
            )
        missing = [
            key
            for key in ("prompt_tokens", "completion_tokens")
            if key not in meta_info
        ]
        if missing:
            raise SystemExit(
                f"missing required meta_info keys for {args.method}/{args.algorithm}: {missing}; response={response}"
            )

    print(f"use_chat_template={use_chat_template}")
    print(f"formatted_prompt={prompt!r}")
    if isinstance(meta_info, dict):
        summary = {
            key: meta_info.get(key)
            for key in (
                "prompt_tokens",
                "completion_tokens",
                "spec_verify_ct",
                "spec_draft_time_ms",
                "spec_verify_time_ms",
                "spec_small_time_ms",
                "e2e_latency",
            )
            if key in meta_info
        }
        print(f"meta_info_keys={sorted(meta_info.keys())}")
        print(f"meta_info_summary={summary!r}")
    print(f"generated_text={text!r}")
    print(f"generated_chars={len(text)}")


if __name__ == "__main__":
    main()

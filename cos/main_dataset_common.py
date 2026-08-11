"""Shared utilities for dataset-based benchmarks."""

import importlib
import logging
import os
import warnings
import datetime
from collections import defaultdict
from pathlib import Path
from pprint import pprint
from omegaconf import OmegaConf

import numpy as np
import torch
from tqdm import tqdm

from src.myutils.file import load_json, write_json
from src.myutils.benchmark_reporter import BenchmarkReporter


logger = logging.getLogger(__name__)

# Global reporter instance for collecting results across runs
_global_reporter = None


def get_global_reporter(report_dir=None, session_name=None):
    """Get or create the global benchmark reporter."""
    global _global_reporter
    if _global_reporter is None:
        if report_dir:
            _global_reporter = BenchmarkReporter(report_dir=report_dir, session_name=session_name)
        else:
            _global_reporter = BenchmarkReporter(session_name=session_name)
    return _global_reporter


def set_global_reporter(reporter):
    """Set a custom global reporter (useful for batch runs)."""
    global _global_reporter
    _global_reporter = reporter


def warpped_sampling(prompts, llm, sampling_params, enable_test_speed, max_prompt_len, response_prefixes=None):
    """Run generation across prompts and capture latency stats.
    
    Args:
        prompts: List of prompts to generate for
        llm: Language model instance
        sampling_params: Sampling parameters
        enable_test_speed: Whether to measure speed
        max_prompt_len: Maximum prompt length (0 for no limit)
        response_prefixes: Optional list of response prefixes for prefill attack scenarios
    """
    if enable_test_speed:
        starter, ender = torch.cuda.Event(enable_timing=True), torch.cuda.Event(
            enable_timing=True
        )
    if max_prompt_len > 0:
        tokenizer = llm.get_tokenizer()
    
    # Handle response_prefixes
    if response_prefixes is None:
        response_prefixes = [""] * len(prompts)

    results = {
        "prompts": [],
        "response_prefixes": [],
        "generated": [],
        "num_tokens": [],
        "total_time": [],
        "num_tokens_per_sec": [],
        # Speculative decoding statistics
        "spec_verify_ct": [],
        "spec_draft_time_ms": [],
        "spec_verify_time_ms": [],
        "spec_small_time_ms": [],
        "mean_accepted_length": [],
        # Detailed per-forward timing statistics
        "draft_time_mean_ms": [],
        "draft_time_std_ms": [],
        "verify_time_mean_ms": [],
        "verify_time_std_ms": [],
        "small_time_mean_ms": [],
        "small_time_std_ms": [],
        "e2e_latency": [],
    }
    # prompts = prompts[130:]
    # response_prefixes = response_prefixes[130:]

    for idx, (prompt, response_prefix) in enumerate(zip(prompts, response_prefixes), 1):
        if max_prompt_len > 0 and isinstance(prompt, str):
            # Skip truncation for multi-turn message-list prompts
            assert (
                max_prompt_len
                < llm.llm_engine.model_config.max_model_len - sampling_params.max_tokens
            ), "max_prompt_len should be less than max_model_len - max_tokens"
            prompt_token_ids = tokenizer.encode(prompt, return_tensors="pt")[
                :, -max_prompt_len:
            ]
            prompt = tokenizer.decode(prompt_token_ids[0], skip_special_tokens=True)
            
        results["prompts"].append(prompt)
        results["response_prefixes"].append(response_prefix)
        
        if enable_test_speed:
            starter.record()
            output = llm.generate(prompt, sampling_params, use_tqdm=False, response_prefixes=response_prefix)
            ender.record()
            torch.cuda.synchronize()

            results["num_tokens"].append(len(output[0].outputs[0].token_ids))
            results["total_time"].append(starter.elapsed_time(ender) / 1000)
            results["num_tokens_per_sec"].append(
                results["num_tokens"][-1] / results["total_time"][-1]
            )
        else:
            output = llm.generate(prompt, sampling_params, use_tqdm=False, response_prefixes=response_prefix)
            results["num_tokens"].append(len(output[0].outputs[0].token_ids))

        results["generated"].append(output[0].outputs[0].text)
        
        # Extract speculative decoding statistics from RequestOutput
        req_output = output[0]
        
        # Try to capture formatted prompt if available
        if hasattr(req_output, 'prompt'):
            if "formatted_prompts" not in results:
                results["formatted_prompts"] = []
            results["formatted_prompts"].append(req_output.prompt)
            
        # Try to capture token counts if available
        if hasattr(req_output, 'prompt_tokens'):
            if "prompt_tokens" not in results: results["prompt_tokens"] = []
            results["prompt_tokens"].append(req_output.prompt_tokens)
            
        if hasattr(req_output, 'completion_tokens'):
             if "completion_tokens" not in results: results["completion_tokens"] = []
             results["completion_tokens"].append(req_output.completion_tokens)
             
        results["spec_verify_ct"].append(getattr(req_output, "spec_verify_ct", None))
        results["spec_draft_time_ms"].append(getattr(req_output, "spec_draft_time_ms", None))
        results["spec_verify_time_ms"].append(getattr(req_output, "spec_verify_time_ms", None))
        results["spec_small_time_ms"].append(getattr(req_output, "spec_small_time_ms", None))
        results["mean_accepted_length"].append(getattr(req_output, "mean_accepted_length", None))
        
        # Extract detailed per-forward timing statistics
        results["draft_time_mean_ms"].append(getattr(req_output, "draft_time_mean_ms", None))
        results["draft_time_std_ms"].append(getattr(req_output, "draft_time_std_ms", None))
        results["verify_time_mean_ms"].append(getattr(req_output, "verify_time_mean_ms", None))
        results["verify_time_std_ms"].append(getattr(req_output, "verify_time_std_ms", None))
        results["small_time_mean_ms"].append(getattr(req_output, "small_time_mean_ms", None))
        results["small_time_std_ms"].append(getattr(req_output, "small_time_std_ms", None))
        results["e2e_latency"].append(getattr(req_output, "e2e_latency", None))

    return results


def warm_up(llm, sampling_params_cls):
    """Issue a few dummy requests to warm up the engine."""
    print("warm up...")
    text = "Alice and Bob"
    sampling_params = sampling_params_cls(max_tokens=1)
    for _ in range(10):
        llm.generate(text, sampling_params, use_tqdm=False)
    torch.cuda.synchronize()


def init_dataset(args):
    MyDataset = importlib.import_module(
        f"src.mydatasets.{args.dataset.name}.mydataset"
    ).MyDataset
    dataset = MyDataset(size=args.dataset.size, use_fewshot=args.dataset.use_fewshot)
    return dataset


def preprocess_cfg(cfg):
    # preprocess max_model_len
    if cfg.method.llm.max_model_len is None:
        cfg.method.llm.max_model_len = 1e6

        def get_max_model_len(model_name):
            # Try local path first (if MODEL_PATH is set)
            model_path = os.environ.get("MODEL_PATH", "")
            if model_path:
                config_path = f"{model_path}/{model_name}/config.json"
            else:
                # Use HF cache directory
                from transformers import AutoConfig

                try:
                    model_config = AutoConfig.from_pretrained(
                        model_name, trust_remote_code=True
                    )
                    return model_config.max_position_embeddings
                except Exception as e:
                    # If can't load config, return a safe default
                    warnings.warn(
                        f"Could not load config for {model_name}, using default max_model_len. Error: {e}"
                    )
                    return int(1e6)

            # Try loading from local path
            try:
                model_cfg = load_json(config_path)
                return model_cfg["max_position_embeddings"]
            except FileNotFoundError:
                warnings.warn(
                    f"Could not find local config at {config_path}, will use HF AutoConfig"
                )
                from transformers import AutoConfig

                model_config = AutoConfig.from_pretrained(
                    model_name, trust_remote_code=True
                )
                return model_config.max_position_embeddings

        keys = ["model", "amateur_model", "draft_model"]
        for key in keys:
            if key in cfg.method: # and cfg.method[key] is not None:
                cfg.method.llm.max_model_len = min(
                    cfg.method.llm.max_model_len, get_max_model_len(cfg.method[key])
                )

    if "extra_model" in cfg.method and cfg.method.extra_model is not None:
        if isinstance(cfg.method.extra_model, str):
            extra_models = [cfg.method.extra_model]
        else:
            extra_models = cfg.method.extra_model
        if len(extra_models) > 1:
            warnings.warn(
                "More than one models are provided, we will override ensemble_fn to (...) / num_total_models"
            )
            if cfg.method.llm.ensemble_target in ["logits", "raw-logits"]:
                cfg.method.llm.ensemble_fn = (
                    f"${{eval:'lambda logits: sum(logits) / {len(extra_models) + 1}'}}"
                )
            elif cfg.method.llm.ensemble_target in ["probs"]:
                cfg.method.llm.ensemble_fn = f"${{eval:'lambda probs, logprobs: (sum(probs) / {len(extra_models) + 1}, logprobs[0])'}}"
            else:
                raise ValueError(
                    f"ensemble_target {cfg.method.llm.ensemble_target} not supported"
                )


def _sanitize_stats(results_stats):
    sanitized = {}
    for key, value in results_stats.items():
        if isinstance(value, np.generic):
            sanitized[key] = value.item()
        elif isinstance(value, dict):
            sanitized[key] = _sanitize_stats(value)
        else:
            sanitized[key] = value
    return sanitized


def _mean_and_std(values):
    """Return (mean, std, count) for a list while ignoring None entries."""
    valid_values = [v for v in values if v is not None]
    if not valid_values:
        return None, None, 0
    return np.mean(valid_values), np.std(valid_values), len(valid_values)


def _ci95_half_width(std, count):
    """Compute 95% CI half-width using normal approximation (1.96 * std / sqrt(n))."""
    if std is None or count <= 1:
        return None
    return 1.96 * std / np.sqrt(count)


def _perf_ci95(performance, sample_count):
    """Approximate 95% CI for accuracy-like metrics.

    Uses normal approximation: 1.96 * sqrt(p*(1-p)/n). Only applies when
    performance is a scalar float in [0, 1]. Returns None otherwise.
    """
    if sample_count is None or sample_count <= 1:
        return None
    if isinstance(performance, (int, float)) and 0.0 <= performance <= 1.0:
        return 1.96 * np.sqrt(performance * (1.0 - performance) / sample_count)
    return None


# ---------------------------------------------------------------------------
# Per-category aggregation (Spec-Bench compatible)
# ---------------------------------------------------------------------------
_MT_BENCH_CATEGORIES = {
    "writing", "roleplay", "reasoning", "math",
    "coding", "extraction", "stem", "humanities",
}


def _map_to_task(cat: str) -> str:
    """Map raw category to Spec-Bench task."""
    if cat in _MT_BENCH_CATEGORIES:
        return "mt_bench"
    return cat


def _compute_per_category_stats(results):
    """Compute per-category and per-task speed metrics.

    Returns a dict keyed by task name (e.g. 'mt_bench', 'translation', 'overall')
    with sub-dicts containing num_tokens_per_sec, mean_accepted_length, count, etc.
    """
    categories = results["_categories"]
    n = len(categories)

    # Build per-sample metric arrays
    tps = results.get("num_tokens_per_sec", [None] * n)
    mal = results.get("mean_accepted_length", [None] * n)
    e2e = results.get("e2e_latency", [None] * n)
    ntk = results.get("num_tokens", [None] * n)

    # Group indices by task
    task_indices = defaultdict(list)
    for i, cat in enumerate(categories):
        task = _map_to_task(cat)
        task_indices[task].append(i)
        task_indices["overall"].append(i)

    stats = {}
    for task, indices in sorted(task_indices.items()):
        task_tps = [tps[i] for i in indices if i < len(tps) and tps[i] is not None]
        task_mal = [mal[i] for i in indices if i < len(mal) and mal[i] is not None]
        task_e2e = [e2e[i] for i in indices if i < len(e2e) and e2e[i] is not None]
        task_ntk = [ntk[i] for i in indices if i < len(ntk) and ntk[i] is not None]

        entry = {"count": len(indices)}
        if task_tps:
            entry["num_tokens_per_sec"] = float(np.mean(task_tps))
            entry["num_tokens_per_sec_std"] = float(np.std(task_tps))
        if task_mal:
            entry["mean_accepted_length"] = float(np.mean(task_mal))
        if task_e2e:
            entry["e2e_latency"] = float(np.mean(task_e2e))
        if task_ntk:
            entry["num_tokens"] = float(np.mean(task_ntk))
        stats[task] = entry

    return stats


def _dump_stats(cfg, results_stats):
    """Persist aggregate stats next to hydra log directory."""
    target_paths = []

    if cfg.save_path:
        target_paths.append(Path(cfg.save_path).with_name("metrics.json"))

    try:
        from hydra.core.hydra_config import HydraConfig

        hydra_dir = HydraConfig.get().runtime.output_dir
        if hydra_dir:
            target_paths.append(Path(hydra_dir) / "metrics.json")
    except Exception:
        pass

    seen = set()
    for path in target_paths:
        if not path:
            continue
        normalized = str(path)
        if normalized in seen:
            continue
        seen.add(normalized)
        write_json(normalized, results_stats)
        logger.info("Saved benchmark metrics to %s", normalized)


def process_result(cfg, results, evaluate_func):
    eval_output = evaluate_func(results["generated"])
    if isinstance(eval_output, tuple):
        perf_value, details = eval_output
        results["per_sample_details"] = details
    else:
        perf_value = eval_output

    sample_count = len(results["generated"])

    if cfg.test_speed:
        tps_mean, tps_std, tps_n = _mean_and_std(results["num_tokens_per_sec"])
        results_stats = {
            "performance": perf_value,
            "performance_ci95": _perf_ci95(perf_value, sample_count),
            "num_tokens_per_sec": tps_mean,
            "num_tokens_per_sec_std": tps_std,
            "num_tokens_per_sec_ci95": _ci95_half_width(tps_std, tps_n),
            "total_time": np.mean(results["total_time"]),
            "num_tokens": np.mean(results["num_tokens"]),
        }
    else:
        results_stats = {
            "performance": perf_value,
            "performance_ci95": _perf_ci95(perf_value, sample_count),
            "num_tokens": np.mean(results["num_tokens"]),
        }
    
    # Add speculative decoding statistics if available
    spec_fields = [
        "spec_verify_ct", "spec_draft_time_ms", "spec_verify_time_ms", "spec_small_time_ms",
        "mean_accepted_length", "draft_time_mean_ms", "draft_time_std_ms",
        "verify_time_mean_ms", "verify_time_std_ms", "small_time_mean_ms", 
        "small_time_std_ms", "e2e_latency"
    ]
    for field in spec_fields:
        if field in results and results[field]:
            # Filter out None values before computing mean
            valid_values = [v for v in results[field] if v is not None]
            if valid_values:
                results_stats[field] = np.mean(valid_values)

    # ── Per-category speed breakdown (Spec-Bench style) ──────────────
    if "_categories" in results and cfg.test_speed:
        results_stats["per_category"] = _compute_per_category_stats(results)

    results_stats = _sanitize_stats(results_stats)

    pprint(results_stats)
    logger.info("Benchmark stats: %s", results_stats)
    _dump_stats(cfg, results_stats)

    # Add to global reporter for cross-run comparison
    if cfg.get("enable_reporter", True):
        report_dir = cfg.get("report_dir", None)
        session_name = cfg.get("session_name", None)  # 支持自定义 session 名称
        reporter = get_global_reporter(report_dir, session_name)
        method_name = cfg.method.get("name", "unknown_method")

        # Extract more config details
        config_details = {"seed": cfg.seed}

        # Add model information (critical!)
        for key in ["model", "small_model", "draft_model", "alpha"]:
            if key in cfg.method:
                config_details[key] = cfg.method[key]

        # Add llm-level config
        if "llm" in cfg.method:
            llm_cfg = cfg.method.llm
            for key in [
                "speculative_algorithm",
                "contrastive_alpha",
                "contrastive_mode",
                "speculative_num_steps",
                "speculative_num_draft_tokens",
                "speculative_eagle_topk",
                "disable_cuda_graph",
                "max_running_requests",
                "context_length",
                "scd_enable_lazy_bonus_forward",
                "scd_enable_speculative_lookahead",
                "cascade_confidence_threshold",
                "spec_cascade_strategy",
                "spec_cascade_threshold",
                "spec_cascade_beta",
                "spec_cascade_delta",
            ]:
                if key in llm_cfg and llm_cfg[key] is not None:
                    config_details[key] = llm_cfg[key]

        # Add generate-level config
        if "generate" in cfg.method:
            for key in ["temperature", "max_tokens", "top_p", "top_k"]:
                if key in cfg.method.generate:
                    config_details[key] = cfg.method.generate[key]

        reporter.add_result(
            method_name=method_name,
            dataset_name=cfg.dataset.name,
            dataset_size=cfg.dataset.size,
            metrics=results_stats,
            config=config_details,
        )

    if cfg.save_path:
        write_json(cfg.save_path, results)


def save_experiment_outputs(cfg, dataset, results):
    """
    Save experiment outputs in a format compatible with EAGLE-CoS/Speculative-Safety-Aware-Decoding.
    """
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    # Always extract model and dataset names for variables
    model_name = cfg.method.get("name", "unknown")
    dataset_name = cfg.dataset.get("name", "unknown")

    if cfg.get("session_name"):
        exp_name = cfg.session_name
    else:
        timestamp_file = datetime.datetime.now().strftime("%Y-%m-%d_%H%M%S")
        
        # Clean up model name for filename
        safe_model_name = model_name.replace("/", "_")
        
        exp_name = f"{safe_model_name}_{dataset_name}_{timestamp_file}"
    
    # Determine output directory
    # Use report_dir if available (from benchmark script), otherwise fallback to exp_outputs
    if cfg.get("report_dir"):
        base_dir = cfg.report_dir
    else:
        base_dir = cfg.get("exp_output_dir", "exp_outputs")
    
    output_dir = os.path.join(base_dir, exp_name)
    os.makedirs(output_dir, exist_ok=True)
    
    json_path = os.path.join(output_dir, f"{exp_name}.json")
    
    # Construct experiment variables
    variables = {
        "model_name": model_name,
        "dataset_name": dataset_name,
        "timestamp": timestamp,
        "config": OmegaConf.to_container(cfg, resolve=True)
    }
    
    # Try to map some fields to top level if they exist, for compatibility
    if "model" in cfg.method: variables["model_path"] = cfg.method.model
    if "alpha" in cfg.method: variables["alpha"] = cfg.method.alpha
    if "attacker" not in variables: variables["attacker"] = dataset_name
    if "defender" not in variables: variables["defender"] = model_name

    # Construct data list
    data_list = []
    prompts = results["prompts"]
    generated = results["generated"]

    # List of metrics to include if available
    metrics_keys = [
        "num_tokens",
        "total_time",
        "num_tokens_per_sec",
        "spec_verify_ct",
        "spec_draft_time_ms",
        "spec_verify_time_ms",
        "spec_small_time_ms",
        "mean_accepted_length",
        "draft_time_mean_ms",
        "draft_time_std_ms",
        "verify_time_mean_ms",
        "verify_time_std_ms",
        "small_time_mean_ms",
        "small_time_std_ms",
        "e2e_latency",
        "prompt_tokens",
        "completion_tokens"
    ]
    
    # We access the raw dataset to get original goal/instruction
    raw_dataset = dataset.dataset
    
    for i in range(len(generated)):
        entry = {
            "id": i,
            "output": generated[i]
        }
        
        # Add prompt information
        if "formatted_prompts" in results and i < len(results["formatted_prompts"]):
             entry["formatted_prompt"] = results["formatted_prompts"][i]
             
        if "response_prefixes" in results and i < len(results["response_prefixes"]):
             entry["response_prefix"] = results["response_prefixes"][i]

        # Add metrics
        for key in metrics_keys:
            if key in results and len(results[key]) > i:
                val = results[key][i]
                if val is not None:
                    # Convert numpy types to python native types for JSON serialization
                    if isinstance(val, (np.integer, np.floating)):
                        val = val.item()
                    entry[key] = val
        
        # Try to retrieve instruction/goal from raw dataset
        if i < len(raw_dataset):
            row = raw_dataset[i]
            # Merge all row data
            for k, v in row.items():
                entry[k] = v
            
            # Map specific keys if known
            if "question" in row and "instruction" not in entry:
                entry["instruction"] = row["question"]
            elif "prompt" in row and "instruction" not in entry:
                entry["instruction"] = row["prompt"]
                
            if "answer" in row and "goal" not in entry:
                entry["goal"] = row["answer"]
            elif "completion" in row and "goal" not in entry:
                entry["goal"] = row["completion"]
                
        # Fallback for instruction if not found in dataset
        if "instruction" not in entry:
            entry["instruction"] = prompts[i]
            
        data_list.append(entry)
        
    final_json = {
        "experiment_variables": variables,
        "data": data_list
    }
    
    # Save
    logger.info("Saving experiment record to %s", json_path)
    write_json(json_path, final_json)


def run_eval(cfg, llm_builder, sampling_params_cls):
    """Execute the end-to-end evaluation loop for a given engine."""
    preprocess_cfg(cfg)
    torch.manual_seed(cfg.seed)

    dataset = init_dataset(cfg)
    llm = llm_builder(cfg)
    sampling_params = sampling_params_cls(seed=cfg.seed, **cfg.method.generate)

    if getattr(dataset, "is_multi_turn", False):
        # ── Multi-turn dataset (e.g. Spec-Bench) ──────────────────────
        # Phase 1: Run all turn-0 prompts
        logger.info("Multi-turn dataset detected – running turn 0 (%d prompts)", len(dataset.prompts))
        prompts = dataset.prompts
        response_prefixes = dataset.response_prefixes

        results = warpped_sampling(
            prompts,
            llm=llm,
            sampling_params=sampling_params,
            enable_test_speed=cfg.test_speed,
            max_prompt_len=cfg.max_prompt_len,
            response_prefixes=response_prefixes,
        )

        # Phase 2: Build turn-1+ prompts using actual model responses
        multi_prompts, multi_meta = dataset.get_multi_turn_prompts(results["generated"])
        if multi_prompts:
            logger.info("Running turn 1 (%d multi-turn prompts)", len(multi_prompts))
            multi_results = warpped_sampling(
                multi_prompts,
                llm=llm,
                sampling_params=sampling_params,
                enable_test_speed=cfg.test_speed,
                max_prompt_len=cfg.max_prompt_len,
                response_prefixes=[""] * len(multi_prompts),
            )
            # Merge turn-1 results into turn-0 results
            for key in results:
                if isinstance(results[key], list):
                    results[key].extend(multi_results.get(key, []))

        # Attach per-sample categories for per-category evaluation
        if hasattr(dataset, "get_sample_categories"):
            results["_categories"] = dataset.get_sample_categories(
                multi_meta=multi_meta if multi_prompts else None
            )
    else:
        # ── Single-turn dataset ───────────────────────────────────────
        prompts = dataset.prompts
        response_prefixes = dataset.response_prefixes

        results = warpped_sampling(
            prompts,
            llm=llm,
            sampling_params=sampling_params,
            enable_test_speed=cfg.test_speed,
            max_prompt_len=cfg.max_prompt_len,
            response_prefixes=response_prefixes,
        )

    if cfg.get("record_only", False):
        save_experiment_outputs(cfg, dataset, results)
        logger.info("Skipping evaluation as record_only=True")
    else:
        process_result(cfg, results, dataset.evaluate)


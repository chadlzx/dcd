"""Benchmark result reporting and comparison utilities."""

import json
import os
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd
from tabulate import tabulate


class BenchmarkReporter:
    """Collects and reports benchmark results across multiple runs."""

    def __init__(self, report_dir: str = "./results/reports", session_name: str = None):
        self.report_dir = Path(report_dir)
        self.report_dir.mkdir(parents=True, exist_ok=True)
        # 支持自定义 session_name，否则使用时间戳
        self.session_name = session_name or datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        self.session_file = self.report_dir / f"session_{self.session_name}.json"
        self.results = []

    def add_result(
        self,
        method_name: str,
        dataset_name: str,
        dataset_size: str,
        metrics: Dict,
        config: Optional[Dict] = None,
    ):
        """Add a single benchmark result."""
        result = {
            "timestamp": datetime.now().isoformat(),
            "method": method_name,
            "dataset": dataset_name,
            "dataset_size": dataset_size,
            "metrics": metrics,
            "config": config or {},
        }
        self.results.append(result)
        self._save_session()

    def _save_session(self):
        """Save current session results to JSON."""
        with open(self.session_file, "w", encoding="utf-8") as f:
            json.dump(self.results, f, indent=2, ensure_ascii=False)

    def _get_model_type(self, result: Dict) -> str:
        """Determine model pair type from result config.
        
        Groups results by model + small_model pair. This ensures that
        experiments with different small models are grouped separately.
        """
        model_name = ""
        small_model_name = ""
        
        if "config" in result:
            if "model" in result["config"]:
                model_name = result["config"]["model"].lower()
            if "small_model" in result["config"] and result["config"]["small_model"]:
                small_model_name = result["config"]["small_model"].lower()
        
        # Determine base model type from the main model
        if "deepseek" in model_name:
            base_type = "DeepSeek-8B"
        elif "qwen3-8b" in model_name or "qwen3-8b" in model_name.replace("-", ""):
            base_type = "Qwen3-8B"
        elif "qwen3-4b" in model_name:
            base_type = "Qwen3-4B"
        elif "qwen3-1.7b" in model_name:
            base_type = "Qwen3-1.7B"
        elif "qwen" in model_name:
            base_type = "Qwen"
        elif "llama-3.1-8b" in model_name or "llama3.1-8b" in model_name.replace("-", ""):
            base_type = "LLaMA-3.1-8B"
        elif "llama-3.2-1b" in model_name:
            base_type = "LLaMA-3.2-1B"
        elif "llama" in model_name:
            base_type = "LLaMA"
        else:
            base_type = "Other"
        
        # If there's a small_model, create a pair identifier
        if small_model_name:
            if "qwen3-4b" in small_model_name:
                return f"{base_type} + Qwen3-4B"
            elif "qwen3-1.7b" in small_model_name:
                return f"{base_type} + Qwen3-1.7B"
            elif "llama-3.2-1b" in small_model_name:
                return f"{base_type} + LLaMA-3.2-1B"
            elif "llama-3.2-3b" in small_model_name:
                return f"{base_type} + LLaMA-3.2-3B"
            else:
                short_name = small_model_name.split("/")[-1] if "/" in small_model_name else small_model_name
                return f"{base_type} + {short_name}"
        
        # No small model - just return the base type
        return base_type
    
    def _get_small_model_name(self, result: Dict) -> str:
        """Extract a short name for the small_model from config."""
        if "config" not in result:
            return ""
        small_model = result["config"].get("small_model", "")
        if not small_model:
            return ""
        
        # Extract short name
        small_model_lower = small_model.lower()
        if "qwen3-4b" in small_model_lower:
            return "4B"
        elif "qwen3-1.7b" in small_model_lower:
            return "1.7B"
        elif "llama-3.2-1b" in small_model_lower:
            return "1B"
        elif "llama-3.2-3b" in small_model_lower:
            return "3B"
        else:
            # Use the last part of the path
            return small_model.split("/")[-1] if "/" in small_model else small_model

    def _format_performance(self, value):
        """Format performance value for display.
        
        If value is a dict (e.g., ROUGE scores), extract and format key metrics.
        Otherwise return the value as-is.
        """
        if isinstance(value, dict):
            # For ROUGE scores, show only rougeL as the main metric
            if "rougeL" in value:
                return f"{value['rougeL']:.4f}"
            elif "rouge1" in value:
                return f"{value['rouge1']:.4f}"
            # For safety benchmarks, use asr (attack success rate)
            elif "asr" in value:
                return f"{value['asr']:.4f}"
            # For other dicts, try to get the first numeric value
            for k, v in value.items():
                if isinstance(v, (int, float)):
                    return f"{v:.4f}"
            # Fallback: return a shortened representation
            return str(value)[:50] + "..."
        elif isinstance(value, float):
            return f"{value:.4f}"
        return value

    def _get_group_key(self, result: Dict) -> str:
        """Get the group key for a result.
        
        First checks if _group was set (from session file name parsing).
        Falls back to extracting from config if not set.
        """
        # Prefer the group key extracted from session file name
        if "_group" in result and result["_group"]:
            return result["_group"]
        
        # Fallback: construct from dataset and config
        dataset = result.get("dataset", "unknown")
        dataset_size = result.get("dataset_size", "")
        
        # Try to get model pair info from config
        model_name = ""
        small_model_name = ""
        if "config" in result:
            if "model" in result["config"]:
                model_name = result["config"]["model"]
            if "small_model" in result["config"] and result["config"]["small_model"]:
                small_model_name = result["config"]["small_model"]
        
        # Build a group key
        if model_name:
            # Extract short name
            short_model = model_name.split("/")[-1] if "/" in model_name else model_name
            if small_model_name:
                short_small = small_model_name.split("/")[-1] if "/" in small_model_name else small_model_name
                return f"{short_model}+{short_small}_{dataset}"
            return f"{short_model}_{dataset}"
        
        return f"unknown_{dataset}"

    def _group_by_session_prefix(self, results: List[Dict]) -> Dict[str, List[Dict]]:
        """Group results by session prefix (model_pair + dataset).
        
        Returns: {group_key: [results]}
        """
        grouped = {}
        for r in results:
            group_key = self._get_group_key(r)
            
            if group_key not in grouped:
                grouped[group_key] = []
            grouped[group_key].append(r)
        
        return grouped

    def _group_by_model_and_dataset(self, results: List[Dict]) -> Dict[str, Dict[str, List[Dict]]]:
        """Group results by model type first, then by dataset.
        
        Returns: {model_type: {dataset_key: [results]}}
        """
        grouped = {}
        for r in results:
            model_type = self._get_model_type(r)
            dataset_key = f"{r['dataset']} ({r['dataset_size']})"
            
            if model_type not in grouped:
                grouped[model_type] = {}
            if dataset_key not in grouped[model_type]:
                grouped[model_type][dataset_key] = []
            grouped[model_type][dataset_key].append(r)
        
        return grouped

    def generate_summary_table(self, sort_by: str = "num_tokens_per_sec") -> str:
        """Generate formatted comparison tables grouped by session prefix (model_pair + dataset)."""
        if not self.results:
            return "No results to display."

        # Group results by session prefix (model_pair + dataset)
        session_groups = self._group_by_session_prefix(self.results)

        output_parts = []
        
        # Sort groups alphabetically
        for group_key in sorted(session_groups.keys()):
            results = session_groups[group_key]
            
            output_parts.append(f"\n{'='*80}")
            output_parts.append(f"  Group: {group_key}")
            output_parts.append(f"{'='*80}")
            
            # Prepare data for DataFrame
            rows = []
            for r in results:
                row = {
                    "Method": r["method"],
                }
                
                # Add config info if present
                if "config" in r:
                    cfg = r["config"]
                    # Add Model and SmallModel
                    if "model" in cfg:
                        model_name = cfg["model"].split("/")[-1] if "/" in cfg["model"] else cfg["model"]
                        row["Model"] = model_name
                    if "small_model" in cfg and cfg["small_model"]:
                        small_model_name = cfg["small_model"].split("/")[-1] if "/" in cfg["small_model"] else cfg["small_model"]
                        row["SmallModel"] = small_model_name

                    if "alpha" in cfg and cfg["alpha"] is not None:
                        row["Alpha"] = cfg["alpha"]
                    if "speculative_num_steps" in cfg and cfg["speculative_num_steps"] is not None:
                        row["DraftTokens"] = cfg["speculative_num_steps"]
                    if "temperature" in cfg and cfg["temperature"] is not None:
                        row["Temperature"] = cfg["temperature"]
                    if "spec_cascade_strategy" in cfg:
                        row["Strategy"] = cfg["spec_cascade_strategy"]
                    if "spec_cascade_threshold" in cfg:
                        row["Threshold"] = cfg["spec_cascade_threshold"]
                    if "spec_cascade_beta" in cfg:
                        row["Beta"] = cfg["spec_cascade_beta"]
                    if "spec_cascade_delta" in cfg:
                        row["Delta"] = cfg["spec_cascade_delta"]
                    row["Run"] = cfg.get("run", "")

                # Add metrics with special handling for performance
                for key, value in r["metrics"].items():
                    if key == "performance":
                        row[key] = self._format_performance(value)
                    else:
                        row[key] = value
                rows.append(row)

            df = pd.DataFrame(rows)

            # Sort by specified metric if it exists
            if sort_by in df.columns:
                df = df.sort_values(by=sort_by, ascending=False)

            # Format numbers for better readability
            for col in df.columns:
                if df[col].dtype in ["float64", "float32"]:
                    df[col] = df[col].apply(lambda x: f"{x:.2f}")

            table_str = tabulate(df, headers="keys", tablefmt="grid", showindex=False)
            output_parts.append(f"\n{table_str}")

        return "\n".join(output_parts)

    def generate_markdown_report(self) -> str:
        """Generate a detailed markdown report."""
        if not self.results:
            return "# No results to report\n"

        md = f"# Benchmark Report\n\n"
        md += f"**Session:** {self.session_name}\n\n"
        md += f"**Total Runs:** {len(self.results)}\n\n"

        # Group results by session prefix
        session_groups = self._group_by_session_prefix(self.results)

        # Generate summary tables for each group
        md += "## Summary Tables by Model Pair and Dataset\n\n"
        
        for group_key in sorted(session_groups.keys()):
            results = session_groups[group_key]
            md += f"### {group_key}\n\n"
            
            rows = []
            for r in results:
                row = {
                    "Method": r["method"],
                }
                # Add config info
                if "config" in r:
                    cfg = r["config"]
                    # Add Model and SmallModel
                    if "model" in cfg:
                        model_name = cfg["model"].split("/")[-1] if "/" in cfg["model"] else cfg["model"]
                        row["Model"] = model_name
                    if "small_model" in cfg and cfg["small_model"]:
                        small_model_name = cfg["small_model"].split("/")[-1] if "/" in cfg["small_model"] else cfg["small_model"]
                        row["SmallModel"] = small_model_name

                    if "alpha" in cfg and cfg["alpha"] is not None:
                        row["Alpha"] = cfg["alpha"]
                    if "speculative_num_steps" in cfg and cfg["speculative_num_steps"] is not None:
                        row["DraftTokens"] = cfg["speculative_num_steps"]
                    if "temperature" in cfg and cfg["temperature"] is not None:
                        row["Temperature"] = cfg["temperature"]
                    if "spec_cascade_strategy" in cfg:
                        row["Strategy"] = cfg["spec_cascade_strategy"]
                    if "spec_cascade_threshold" in cfg:
                        row["Threshold"] = cfg["spec_cascade_threshold"]
                    if "spec_cascade_beta" in cfg:
                        row["Beta"] = cfg["spec_cascade_beta"]
                    if "spec_cascade_delta" in cfg:
                        row["Delta"] = cfg["spec_cascade_delta"]
                    row["Run"] = cfg.get("run", "")
                        
                # Add metrics with special handling for performance
                for key, value in r["metrics"].items():
                    if key == "performance":
                        row[key] = self._format_performance(value)
                    else:
                        row[key] = value
                rows.append(row)

            df = pd.DataFrame(rows)
            
            # Sort by throughput
            if "num_tokens_per_sec" in df.columns:
                df["num_tokens_per_sec"] = pd.to_numeric(df["num_tokens_per_sec"], errors="coerce")
                df = df.sort_values(by="num_tokens_per_sec", ascending=False)
            
            md += df.to_markdown(index=False) + "\n\n"

            # Throughput ranking
            if "num_tokens_per_sec" in df.columns:
                md += f"**Throughput Ranking (tokens/sec):**\n\n"
                throughput_df = df[["Method", "num_tokens_per_sec"]].copy()
                throughput_df = throughput_df.sort_values(by="num_tokens_per_sec", ascending=False)
                md += throughput_df.to_markdown(index=False) + "\n\n"

            md += "---\n\n"

        # Detailed results
        md += "## Detailed Results\n\n"
        for group_key in sorted(session_groups.keys()):
            results = session_groups[group_key]
            md += f"### {group_key} - Details\n\n"
            
            for i, r in enumerate(results, 1):
                md += f"#### {i}. {r['method']}\n\n"
                md += f"- **Timestamp:** {r['timestamp']}\n\n"
                md += "**Metrics:**\n\n"
                for key, value in r["metrics"].items():
                    if isinstance(value, float):
                        md += f"- `{key}`: {value:.4f}\n"
                    else:
                        md += f"- `{key}`: {value}\n"
                md += "\n"

                if "config" in r and r["config"]:
                    md += "**Configuration:**\n\n"
                    for key, value in r["config"].items():
                        if not key.startswith("_"):  # Skip internal fields
                            md += f"- `{key}`: {value}\n"
                    md += "\n"
            md += "---\n\n"

        return md

    def generate_csv_dataframe(self) -> pd.DataFrame:
        """Generate a DataFrame for CSV export with specific columns."""
        rows = []
        for r in self.results:
            # Determine ModelGroup
            model_group = "unknown"
            if "_group" in r and r["_group"]:
                # Try to extract model group from _group (format: {model_group}_{dataset})
                dataset = r.get("dataset", "")
                if dataset and r["_group"].endswith(f"_{dataset}"):
                    model_group = r["_group"][:-(len(dataset)+1)]
                else:
                    # Fallback: split by last underscore
                    parts = r["_group"].rsplit("_", 1)
                    if len(parts) == 2:
                        model_group = parts[0]
                    else:
                        model_group = r["_group"]
            else:
                # Fallback if _group is not set
                model_group = self._get_model_type(r)

            row = {
                "ModelGroup": model_group,
                "Dataset": r.get("dataset", ""),
                "Method": r.get("method", ""),
            }
            
            # Config fields
            if "config" in r:
                cfg = r["config"]
                # Model
                if "model" in cfg:
                    row["Model"] = cfg["model"].split("/")[-1] if "/" in cfg["model"] else cfg["model"]
                else:
                    row["Model"] = ""
                
                # SmallModel
                if "small_model" in cfg and cfg["small_model"]:
                    row["SmallModel"] = cfg["small_model"].split("/")[-1] if "/" in cfg["small_model"] else cfg["small_model"]
                else:
                    row["SmallModel"] = ""

                # DraftModel (e.g. EAGLE checkpoint path)
                if "draft_model" in cfg and cfg["draft_model"]:
                    row["DraftModel"] = cfg["draft_model"]
                else:
                    row["DraftModel"] = ""

                row["Alpha"] = cfg.get("alpha", "")
                row["Confidence"] = cfg.get("cascade_confidence_threshold", "")
                row["DraftTokens"] = cfg.get("speculative_num_steps", "")
                row["Temperature"] = cfg.get("temperature", "")
                row["Strategy"] = cfg.get("spec_cascade_strategy", "")
                row["Threshold"] = cfg.get("spec_cascade_threshold", "")
                row["Beta"] = cfg.get("spec_cascade_beta", "")
                row["Delta"] = cfg.get("spec_cascade_delta", "")
                row["Run"] = cfg.get("run", "")
            else:
                row["Model"] = ""
                row["SmallModel"] = ""
                row["DraftModel"] = ""
                row["Alpha"] = ""
                row["Confidence"] = ""
                row["DraftTokens"] = ""
                row["Temperature"] = ""
                row["Strategy"] = ""
                row["Threshold"] = ""
                row["Beta"] = ""
                row["Delta"] = ""
                row["Run"] = ""

            # Metrics
            metrics = r.get("metrics", {})
            # Performance
            perf = metrics.get("performance", "")
            if isinstance(perf, dict):
                 if "rougeL" in perf:
                    row["Performance"] = perf["rougeL"]
                 elif "rouge1" in perf:
                    row["Performance"] = perf["rouge1"]
                 elif "asr" in perf:
                    row["Performance"] = perf["asr"]
                 else:
                    # Try first numeric
                    found = False
                    for v in perf.values():
                        if isinstance(v, (int, float)):
                            row["Performance"] = v
                            found = True
                            break
                    if not found:
                        row["Performance"] = str(perf)
            else:
                row["Performance"] = perf

            row["num_tokens_per_sec"] = metrics.get("num_tokens_per_sec", "")
            row["num_tokens_per_sec_std"] = metrics.get("num_tokens_per_sec_std", "")
            row["num_tokens_per_sec_ci95"] = metrics.get("num_tokens_per_sec_ci95", "")
            row["performance_ci95"] = metrics.get("performance_ci95", "")
            row["total_time"] = metrics.get("total_time", "")
            row["num_tokens"] = metrics.get("num_tokens", "")
            row["spec_verify_ct"] = metrics.get("spec_verify_ct", "")
            row["spec_draft_time_ms"] = metrics.get("spec_draft_time_ms", "")
            row["spec_verify_time_ms"] = metrics.get("spec_verify_time_ms", "")
            row["spec_small_time_ms"] = metrics.get("spec_small_time_ms", "")
            row["mean_accepted_length"] = metrics.get("mean_accepted_length", "")
            
            # Add detailed per-forward timing statistics
            row["draft_time_mean_ms"] = metrics.get("draft_time_mean_ms", "")
            row["draft_time_std_ms"] = metrics.get("draft_time_std_ms", "")
            row["verify_time_mean_ms"] = metrics.get("verify_time_mean_ms", "")
            row["verify_time_std_ms"] = metrics.get("verify_time_std_ms", "")
            row["small_time_mean_ms"] = metrics.get("small_time_mean_ms", "")
            row["small_time_std_ms"] = metrics.get("small_time_std_ms", "")
            row["e2e_latency"] = metrics.get("e2e_latency", "")

            # Per-category speed metrics (Spec-Bench style)
            per_cat = metrics.get("per_category", {})
            _SPECBENCH_TASKS = [
                "mt_bench", "translation", "summarization",
                "qa", "math_reasoning", "rag",
            ]
            for task in _SPECBENCH_TASKS:
                task_data = per_cat.get(task, {})
                row[f"{task}_tps"] = task_data.get("num_tokens_per_sec", "")
                row[f"{task}_mal"] = task_data.get("mean_accepted_length", "")
            
            rows.append(row)
            
        return pd.DataFrame(rows)

    def save_report(self, format: str = "both"):
        """Save report in specified format(s)."""
        if format in ["txt", "both"]:
            txt_file = self.report_dir / f"report_{self.session_name}.txt"
            with open(txt_file, "w", encoding="utf-8") as f:
                f.write(self.generate_summary_table())
            print(f"📄 Text report saved: {txt_file}")

        if format in ["markdown", "both"]:
            md_file = self.report_dir / f"report_{self.session_name}.md"
            with open(md_file, "w", encoding="utf-8") as f:
                f.write(self.generate_markdown_report())
            print(f"📄 Markdown report saved: {md_file}")

        if format in ["csv", "both"]:
            csv_file = self.report_dir / f"report_{self.session_name}.csv"
            df = self.generate_csv_dataframe()
            # Reorder columns to match user request
            columns = [
                "ModelGroup", "Dataset", "Method", "Model", "SmallModel", "DraftModel",
                "Alpha", "Confidence", "DraftTokens", "Temperature", "Strategy", "Threshold", "Beta", "Delta", "Run", "Performance", "performance_ci95",
                "num_tokens_per_sec", "num_tokens_per_sec_std", "num_tokens_per_sec_ci95", "total_time", "num_tokens",
                "spec_verify_ct", "spec_draft_time_ms", "spec_verify_time_ms", "spec_small_time_ms", "mean_accepted_length",
                "draft_time_mean_ms", "draft_time_std_ms", "verify_time_mean_ms", "verify_time_std_ms",
                "small_time_mean_ms", "small_time_std_ms", "e2e_latency",
                # Per-category Spec-Bench metrics
                "mt_bench_tps", "mt_bench_mal",
                "translation_tps", "translation_mal",
                "summarization_tps", "summarization_mal",
                "qa_tps", "qa_mal",
                "math_reasoning_tps", "math_reasoning_mal",
                "rag_tps", "rag_mal",
            ]
            # Ensure all columns exist
            for col in columns:
                if col not in df.columns:
                    df[col] = ""
            
            df = df[columns]
            df.to_csv(csv_file, index=False, encoding="utf-8")
            print(f"📄 CSV report saved: {csv_file}")

    def print_summary(self):
        """Print summary table to console."""
        print("\n" + "=" * 80)
        print("BENCHMARK SUMMARY")
        print("=" * 80 + "\n")
        print(self.generate_summary_table())
        print("\n" + "=" * 80 + "\n")

    @classmethod
    def load_from_session(cls, session_file: str) -> "BenchmarkReporter":
        """Load a previous session from JSON file."""
        reporter = cls()
        with open(session_file, "r", encoding="utf-8") as f:
            reporter.results = json.load(f)
        reporter.session_file = Path(session_file)
        reporter.session_name = Path(session_file).stem.replace("session_", "")
        return reporter

    @classmethod
    def compare_sessions(cls, session_files: List[str]) -> str:
        """Compare multiple benchmark sessions."""
        all_results = []
        for session_file in session_files:
            with open(session_file, "r", encoding="utf-8") as f:
                results = json.load(f)
                session_name = Path(session_file).stem.replace("session_", "")
                for r in results:
                    r["session"] = session_name
                all_results.extend(results)

        # Create comparison DataFrame
        rows = []
        for r in all_results:
            row = {
                "Session": r["session"],
                "Method": r["method"],
                "Dataset": f"{r['dataset']} ({r['dataset_size']})",
            }
            row.update(r["metrics"])
            rows.append(row)

        df = pd.DataFrame(rows)
        return tabulate(df, headers="keys", tablefmt="grid", showindex=False)


def aggregate_results_from_directory(results_dir: str) -> pd.DataFrame:
    """Aggregate all metrics.json files from a results directory."""
    results_dir = Path(results_dir)
    all_metrics = []

    for metrics_file in results_dir.rglob("metrics.json"):
        try:
            with open(metrics_file, "r") as f:
                metrics = json.load(f)
            
            # Extract context from path (date/time)
            relative_path = metrics_file.relative_to(results_dir)
            parts = relative_path.parts
            
            record = {
                "date": parts[0] if len(parts) > 0 else "unknown",
                "time": parts[1] if len(parts) > 1 else "unknown",
                "path": str(metrics_file),
            }
            record.update(metrics)
            all_metrics.append(record)
        except Exception as e:
            print(f"⚠️  Failed to load {metrics_file}: {e}")

    return pd.DataFrame(all_metrics)

#!/usr/bin/env python
"""Aggregate benchmark results from multiple runs.

This script reads a benchmark report CSV, groups results by configuration,
and calculates mean/std for metrics across runs.
"""

import argparse
import pandas as pd
import numpy as np
from pathlib import Path

def aggregate_report(input_csv: str, output_csv: str = None):
    print(f"📖 Reading report from: {input_csv}")
    df = pd.read_csv(input_csv)
    
    # Define configuration columns (grouping keys)
    config_cols = [
        "ModelGroup", "Dataset", "Method", "Model", "SmallModel", 
        "Alpha", "DraftTokens", "Temperature"
    ]
    
    # Ensure all config columns exist, fill NaN with empty string for grouping
    for col in config_cols:
        if col not in df.columns:
            df[col] = ""
        df[col] = df[col].fillna("")

    # Identify numeric columns for mean aggregation
    # Exclude config columns and 'Run'
    exclude_cols = config_cols + ["Run"]
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    numeric_cols = [col for col in numeric_cols if col not in exclude_cols]
    
    print(f"📊 Grouping by: {config_cols}")
    print(f"📈 Aggregating numeric columns via mean")
    
    # Special handling for num_tokens_per_sec
    target_col = "num_tokens_per_sec"
    if target_col not in df.columns:
        print(f"⚠️  Warning: '{target_col}' column not found.")
    else:
        df[target_col] = pd.to_numeric(df[target_col], errors="coerce")
        if target_col not in numeric_cols:
            numeric_cols.append(target_col)

    # Group and aggregate
    grouped = df.groupby(config_cols)
    
    # Create a dictionary for aggregation: all numeric columns get 'mean'
    agg_dict = {col: "mean" for col in numeric_cols if col != target_col}
    
    # Perform aggregation
    agg_df = grouped.agg(agg_dict)
    
    # Add target_col mean and std
    if target_col in df.columns:
        stats = grouped[target_col].agg(["mean", "std"]).rename(
            columns={"mean": f"{target_col}_mean_batch", "std": f"{target_col}_std_batch"}
        )
        agg_df = pd.concat([agg_df, stats], axis=1)
    
    # Add count of runs
    agg_df["run_count"] = grouped.size()
    
    # Reset index to make config columns regular columns again
    agg_df = agg_df.reset_index()
    
    # Reorder columns: Config -> Target Stats -> Other Metrics -> run_count
    target_stats_cols = [f"{target_col}_mean_batch", f"{target_col}_std_batch"] if target_col in df.columns else []
    other_cols = [col for col in agg_df.columns if col not in config_cols + target_stats_cols + ["run_count"]]
    
    final_cols = config_cols + target_stats_cols + other_cols + ["run_count"]
    agg_df = agg_df[final_cols]
    
    if output_csv is None:
        input_path = Path(input_csv)
        output_csv = input_path.parent / f"{input_path.stem}_aggregated.csv"
    
    agg_df.to_csv(output_csv, index=False)
    print(f"✅ Aggregated report saved to: {output_csv}")
    print(f"📝 Total unique configurations: {len(agg_df)}")

def main():
    parser = argparse.ArgumentParser(description="Aggregate benchmark runs")
    parser.add_argument("input", help="Input CSV file (e.g., report_*.csv)")
    parser.add_argument("--output", help="Output CSV file (optional)")
    
    args = parser.parse_args()
    aggregate_report(args.input, args.output)

if __name__ == "__main__":
    main()

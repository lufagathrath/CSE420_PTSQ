#!/usr/bin/env python3
"""
Compute the scalar tuning metric (mean avg_return_100) from an episodes.csv.
"""

import argparse
import json
import sys
from pathlib import Path

try:
    import pandas as pd
except ImportError:
    print("Error: pandas is required. Install with: pip install pandas", file=sys.stderr)
    sys.exit(1)


def compute_metric(csv_path: Path) -> dict:
    """
    Compute tuning metric and summary statistics from episodes.csv.

    Args:
        csv_path: Path to episodes.csv file

    Returns:
        Dictionary with metric and summary statistics

    Raises:
        FileNotFoundError: If CSV file doesn't exist
        KeyError: If required column is missing
        ValueError: If file is empty or has no valid data
    """
    # Check file exists
    if not csv_path.exists():
        raise FileNotFoundError(f"File not found: {csv_path}")

    # Load CSV
    try:
        df = pd.read_csv(csv_path)
    except Exception as e:
        raise ValueError(f"Failed to read CSV: {e}")

    # Check for required column
    if 'avg_return_100' not in df.columns:
        raise KeyError(
            f"Missing required column 'avg_return_100'. "
            f"Available columns: {', '.join(df.columns)}"
        )

    # Check for data
    if len(df) == 0:
        raise ValueError("CSV file is empty (no rows)")

    # Get avg_return_100 column (skip NaN values)
    avg_return_100 = df['avg_return_100'].dropna()

    if len(avg_return_100) == 0:
        raise ValueError("No valid (non-NaN) values in avg_return_100 column")

    # Compute metric: mean of avg_return_100
    metric = float(avg_return_100.mean())

    # Compute summary statistics
    total_episodes = len(df)
    total_steps = int(df['step'].max()) if 'step' in df.columns else None

    # Get final, max, min, std of avg_return_100
    final_avg = float(avg_return_100.iloc[-1])
    max_avg = float(avg_return_100.max())
    min_avg = float(avg_return_100.min())
    std_avg = float(avg_return_100.std())

    return {
        'metric': metric,
        'total_episodes': total_episodes,
        'total_steps': total_steps,
        'final_avg_return_100': final_avg,
        'max_avg_return_100': max_avg,
        'min_avg_return_100': min_avg,
        'std_avg_return_100': std_avg,
    }


def print_report(results: dict, csv_path: Path):
    """Print pretty-formatted report."""
    print("=" * 80)
    print(f"Tuning Metric Report: {csv_path.name}")
    print("=" * 80)
    print()
    print(f"Metric (mean of avg_return_100): {results['metric']:.4f}")
    print()
    print("Summary Statistics:")
    print(f"  Total Episodes:          {results['total_episodes']}")
    if results['total_steps'] is not None:
        print(f"  Total Steps:             {results['total_steps']}")
    print(f"  Final avg_return_100:    {results['final_avg_return_100']:.4f}")
    print(f"  Max avg_return_100:      {results['max_avg_return_100']:.4f}")
    print(f"  Min avg_return_100:      {results['min_avg_return_100']:.4f}")
    print(f"  Std avg_return_100:      {results['std_avg_return_100']:.4f}")
    print()
    print("=" * 80)


def main():
    parser = argparse.ArgumentParser(
        description="Compute tuning metric from episodes.csv",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Default mode: pretty report
  python plotting/compute_metric.py experiments/run1/metrics/episodes.csv

  # Metric-only mode: just the value
  python plotting/compute_metric.py episodes.csv --metric-only

  # JSON mode: structured output
  python plotting/compute_metric.py episodes.csv --json
        """
    )

    parser.add_argument(
        'csv_path',
        type=Path,
        help='Path to episodes.csv file'
    )

    # Output mode (mutually exclusive)
    output_group = parser.add_mutually_exclusive_group()
    output_group.add_argument(
        '--metric-only',
        action='store_true',
        help='Print only the metric value (for scripting)'
    )
    output_group.add_argument(
        '--json',
        action='store_true',
        help='Output as JSON'
    )

    args = parser.parse_args()

    # Compute metric
    try:
        results = compute_metric(args.csv_path)
    except (FileNotFoundError, KeyError, ValueError) as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)
    except Exception as e:
        print(f"Unexpected error: {e}", file=sys.stderr)
        sys.exit(1)

    # Output based on mode
    if args.metric_only:
        print(results['metric'])
    elif args.json:
        print(json.dumps(results, indent=2))
    else:
        print_report(results, args.csv_path)

    sys.exit(0)


if __name__ == '__main__':
    main()

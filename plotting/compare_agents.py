#!/usr/bin/env python3
"""
Plot any numeric column from one or more metrics CSVs side-by-side.
"""

import argparse
import sys
from pathlib import Path
from typing import List, Optional
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np


# Color palette for multiple agents (colorblind-friendly)
COLORS = [
    '#1f77b4',  # blue
    '#ff7f0e',  # orange
    '#2ca02c',  # green
    '#d62728',  # red
    '#9467bd',  # purple
    '#8c564b',  # brown
    '#e377c2',  # pink
    '#7f7f7f',  # gray
    '#bcbd22',  # olive
    '#17becf',  # cyan
]


def load_csv(filepath: str, column: str) -> pd.DataFrame:
    """Load metrics CSV file and validate required columns exist."""
    try:
        df = pd.read_csv(filepath)
        required_columns = ['step', column]

        missing = [col for col in required_columns if col not in df.columns]
        if missing:
            raise ValueError(f"Missing required columns: {missing}")

        return df
    except FileNotFoundError:
        print(f"Error: File not found: {filepath}", file=sys.stderr)
        sys.exit(1)
    except Exception as e:
        print(f"Error loading {filepath}: {e}", file=sys.stderr)
        sys.exit(1)


def plot_comparison(
    dataframes: List[pd.DataFrame],
    labels: List[str],
    column: str = 'avg_return_100',
    output: Optional[str] = None,
    title: Optional[str] = None,
    smooth: int = 0,
    figsize: tuple = (14, 8),
):
    """Plot a metric column over steps for multiple agents."""

    fig, ax = plt.subplots(figsize=figsize)

    for i, (df, label) in enumerate(zip(dataframes, labels)):
        color = COLORS[i % len(COLORS)]
        x, y = df['step'].values, df[column].values

        if smooth > 0:
            y = smooth_data(y, window=smooth)

        ax.plot(x, y, label=label, linewidth=2, alpha=0.8, color=color)

    # Styling
    ax.set_xlabel('Steps', fontsize=12)
    ax.set_ylabel(column.replace('_', ' ').title(), fontsize=12)
    ax.set_title(title or 'Agent Performance Comparison', fontsize=14, fontweight='bold')

    # Dynamic legend placement based on number of agents
    if len(labels) <= 5:
        ax.legend(loc='best', fontsize=10)
    else:
        # Move legend outside for many agents
        ax.legend(loc='center left', bbox_to_anchor=(1.02, 0.5), fontsize=9)

    ax.grid(True, alpha=0.3)

    # Format x-axis with thousands separator
    ax.ticklabel_format(style='plain', axis='x')
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'{int(x):,}'))

    plt.tight_layout()

    # Save or show
    if output:
        plt.savefig(output, dpi=300, bbox_inches='tight')
        print(f"Plot saved to: {output}")
    else:
        plt.show()

    plt.close()


def smooth_data(data: np.ndarray, window: int = 10) -> np.ndarray:
    """Apply moving average smoothing to data."""
    if window <= 1:
        return data
    return np.convolve(data, np.ones(window)/window, mode='same')


def print_statistics(dataframes: List[pd.DataFrame], labels: List[str], column: str = 'avg_return_100'):
    """Print comparison statistics for all agents."""
    col_display = column.replace('_', ' ').title()

    print("\n" + "="*70)
    print("PERFORMANCE STATISTICS")
    print("="*70)

    # Collect stats for sorting
    stats_list = []

    for df, label in zip(dataframes, labels):
        values = df[column].values
        final_val = values[-1] if len(values) > 0 else 0.0
        max_val = values.max() if len(values) > 0 else 0.0
        max_step = df.loc[values.argmax(), 'step'] if len(values) > 0 else 0

        stats_list.append({
            'label': label,
            'rows': len(df),
            'steps': df['step'].max(),
            'final_val': final_val,
            'max_val': max_val,
            'max_step': max_step,
            'mean_val': values.mean() if len(values) > 0 else 0.0,
            'std_val': values.std() if len(values) > 0 else 0.0,
        })

    # Sort by final value (descending)
    stats_list.sort(key=lambda x: x['final_val'], reverse=True)

    for i, stats in enumerate(stats_list, 1):
        print(f"\n{i}. {stats['label']}:")
        print(f"   Rows:              {stats['rows']:,}")
        print(f"   Total steps:       {stats['steps']:,}")
        print(f"   Final {col_display}:  {stats['final_val']:.2f}")
        print(f"   Max {col_display}:    {stats['max_val']:.2f} (at step {stats['max_step']:,.0f})")
        print(f"   Mean {col_display}:   {stats['mean_val']:.2f}")
        print(f"   Std dev:           {stats['std_val']:.2f}")

    # Summary comparison
    if len(stats_list) > 1:
        print("\n" + "-"*70)
        print(f"RANKING (by final {col_display}):")
        print("-"*70)
        for i, stats in enumerate(stats_list, 1):
            print(f"  {i}. {stats['label']}: {stats['final_val']:.2f}")

    print("\n" + "="*70 + "\n")


def get_label_from_path(filepath: str) -> str:
    """Extract a sensible label from the file path."""
    path = Path(filepath)
    # Try to get the experiment directory name (parent of metrics/)
    if path.parent.name == "metrics":
        return path.parent.parent.name
    return path.stem


def main():
    parser = argparse.ArgumentParser(
        description='Compare performance of multiple agents by plotting episode metrics.',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Compare episode returns (default behavior)
  python plotting/compare_agents.py \\
      experiments/pt_stream_q_seed0/metrics/episodes.csv \\
      experiments/pt_dqn_seed0/metrics/episodes.csv \\
      --labels "PT-Stream-Q" "PT-DQN"

  # Compare any column from training.csv
  python plotting/compare_agents.py \\
      experiments/pt_stream_q_seed0/metrics/training.csv \\
      experiments/pt_dqn_seed0/metrics/training.csv \\
      --column td_error_mean --labels "PT-Stream-Q" "PT-DQN"

  # === DIAGNOSTIC METRICS (training_supp.csv) ===

  # T-Net contribution ratio (KEY DIAGNOSTIC)
  python plotting/compare_agents.py \\
      experiments/pt_stream_q_seed0/metrics/training_supp.csv \\
      experiments/pt_dqn_seed0/metrics/training_supp.csv \\
      --column t_contribution_ratio \\
      --labels "PT-Stream-Q" "PT-DQN" \\
      --title "T-Net Contribution Ratio"

  # Q-value magnitudes
  python plotting/compare_agents.py \\
      experiments/pt_stream_q_seed0/metrics/training_supp.csv \\
      experiments/pt_dqn_seed0/metrics/training_supp.csv \\
      --column t_net_q_mean --labels "PT-Stream-Q" "PT-DQN"

  # P-Net vs T-Net agreement rate
  python plotting/compare_agents.py \\
      experiments/pt_stream_q_seed0/metrics/training_supp.csv \\
      experiments/pt_dqn_seed0/metrics/training_supp.csv \\
      --column pt_agreement_rate \\
      --labels "PT-Stream-Q" "PT-DQN"

  # ObGD effective learning rate (Stream-Q vs PT-Stream-Q)
  python plotting/compare_agents.py \\
      experiments/pt_stream_q_seed0/metrics/training_supp.csv \\
      experiments/stream_q_seed0/metrics/training_supp.csv \\
      --column effective_lr_mean \\
      --labels "PT-Stream-Q" "Stream-Q" \\
      --title "ObGD Effective Learning Rate"

  # Trace norm comparison
  python plotting/compare_agents.py \\
      experiments/pt_stream_q_seed0/metrics/training_supp.csv \\
      experiments/stream_q_seed0/metrics/training_supp.csv \\
      --column trace_norm_mean \\
      --labels "PT-Stream-Q" "Stream-Q"

  # Weight norms over time
  python plotting/compare_agents.py \\
      experiments/pt_stream_q_seed0/metrics/training_supp.csv \\
      experiments/pt_dqn_seed0/metrics/training_supp.csv \\
      --column t_net_weight_norm \\
      --labels "PT-Stream-Q" "PT-DQN"

  # Glob pattern for multiple seeds
  python plotting/compare_agents.py \\
      experiments/pt_stream_q_seed*/metrics/training_supp.csv \\
      --column t_contribution_ratio --stats

  # Save to file
  python plotting/compare_agents.py \\
      experiments/*/metrics/training_supp.csv \\
      --column t_contribution_ratio \\
      --output diagnostic_t_ratio.png
        """
    )

    parser.add_argument('files', type=str, nargs='+',
                        help='Paths to agent episode metrics CSV files')
    parser.add_argument('--labels', nargs='*', default=None,
                        metavar='LABEL',
                        help='Labels for each agent (default: inferred from path). '
                             'Must match number of files if provided.')
    parser.add_argument('--column', '-c', type=str, default='avg_return_100',
                        help='Column to plot (default: avg_return_100). '
                             'Use "step" as x-axis automatically.')
    parser.add_argument('--output', '-o', type=str, default=None,
                        help='Output file path (e.g., comparison.png). '
                             'If not specified, displays plot interactively.')
    parser.add_argument('--title', '-t', type=str, default=None,
                        help='Custom plot title')
    parser.add_argument('--smooth', '-s', type=int, default=0,
                        help='Apply moving average smoothing with specified window size '
                             '(default: 0, no smoothing)')
    parser.add_argument('--stats', action='store_true',
                        help='Print comparison statistics (sorted by final return)')
    parser.add_argument('--figsize', type=float, nargs=2, default=[14, 8],
                        metavar=('WIDTH', 'HEIGHT'),
                        help='Figure size in inches (default: 14 8)')

    args = parser.parse_args()

    # Validate input
    if len(args.files) < 1:
        print("Error: At least one file is required.", file=sys.stderr)
        sys.exit(1)

    # Load all dataframes
    dataframes = []
    for filepath in args.files:
        print(f"Loading {filepath}...")
        df = load_csv(filepath, args.column)
        dataframes.append(df)
        print(f"  Loaded {len(df):,} rows ({df['step'].max():,} steps)")

    # Determine labels
    if args.labels:
        if len(args.labels) != len(args.files):
            print(f"Error: Number of labels ({len(args.labels)}) must match "
                  f"number of files ({len(args.files)})", file=sys.stderr)
            sys.exit(1)
        labels = args.labels
    else:
        labels = [get_label_from_path(f) for f in args.files]

    # Print statistics if requested
    if args.stats:
        print_statistics(dataframes, labels, column=args.column)

    # Create plot
    print(f"\nGenerating plot for {len(dataframes)} agent(s)...")
    plot_comparison(
        dataframes,
        labels,
        column=args.column,
        output=args.output,
        title=args.title,
        smooth=args.smooth,
        figsize=tuple(args.figsize),
    )

    if not args.output:
        print("Displaying plot...")


if __name__ == '__main__':
    main()

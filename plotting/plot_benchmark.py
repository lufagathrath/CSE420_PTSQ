#!/usr/bin/env python3
"""
Aggregate multi-seed benchmark runs and plot mean +/- std performance.
"""

import argparse
import re
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# Agent display names mapping
DISPLAY_NAMES = {
    'dqn': 'DQN',
    'stream_q': 'Stream-Q',
    'pt_dqn': 'PT-DQN',
    'pt_stream_q': 'PT-Stream-Q',
}

FILENAME = 'training_supp.csv'

METRIC = 't_net_q_mean'

# Colorblind-friendly palette for each architecture
COLORS = {
    'dqn': '#1f77b4',        # blue
    'stream_q': '#ff7f0e',   # orange
    'pt_dqn': '#2ca02c',     # green
    'pt_stream_q': '#d62728',  # red
}

# Plot order for consistent legend ordering
AGENT_ORDER = ['dqn', 'stream_q', 'pt_dqn', 'pt_stream_q']


def discover_episodes_files(benchmark_dir: Path) -> Dict[str, List[Tuple[int, Path]]]:
    """
    Recursively discover all episodes.csv files under the benchmark directory.

    Args:
        benchmark_dir: Root directory of benchmark results

    Returns:
        Dictionary mapping agent names to list of (seed, filepath) tuples
    """
    # Pattern to match folder names like: dqn_seed42, pt_stream_q_seed123, etc.
    # The agent name can be: dqn, stream_q, pt_dqn, pt_stream_q
    folder_pattern = re.compile(r'^(dqn|stream_q|pt_dqn|pt_stream_q)_seed(\d+)$')

    agent_files: Dict[str, List[Tuple[int, Path]]] = {}

    # Find all files recursively
    for episodes_file in benchmark_dir.rglob(FILENAME):
        # Try to extract agent and seed from parent directories
        # Expected structure: {agent}_seed{N}/{agent}_seed{N}_{timestamp}/metrics/episodes.csv
        parts = episodes_file.parts

        # Look for the seed folder in the path
        agent_name = None
        seed = None

        for part in parts:
            match = folder_pattern.match(part)
            if match:
                agent_name = match.group(1)
                seed = int(match.group(2))
                break

        if agent_name is None or seed is None:
            print(f"Warning: Could not parse agent/seed from path: {episodes_file}",
                  file=sys.stderr)
            continue

        if agent_name not in agent_files:
            agent_files[agent_name] = []

        agent_files[agent_name].append((seed, episodes_file))

    # Sort by seed for each agent
    for agent_name in agent_files:
        agent_files[agent_name].sort(key=lambda x: x[0])

    return agent_files


def load_episodes_data(filepath: Path) -> Optional[pd.DataFrame]:
    """
    Load episode metrics from a CSV file.

    Args:
        filepath: Path to episodes.csv file

    Returns:
        DataFrame with episode data, or None if loading failed
    """
    try:
        df = pd.read_csv(filepath)
        required_columns = ['step', METRIC]

        missing = [col for col in required_columns if col not in df.columns]
        if missing:
            print(f"Warning: Missing columns {missing} in {filepath}", file=sys.stderr)
            return None

        # Ensure step is sorted
        df = df.sort_values('step').reset_index(drop=True)

        return df

    except Exception as e:
        print(f"Warning: Failed to load {filepath}: {e}", file=sys.stderr)
        return None


def interpolate_to_grid(
    df: pd.DataFrame,
    step_grid: np.ndarray,
    column: str = METRIC
) -> np.ndarray:
    """
    Interpolate data onto a common step grid.

    Args:
        df: DataFrame with 'step' and target column
        step_grid: Array of step values to interpolate onto
        column: Column name to interpolate

    Returns:
        Interpolated values at each grid point
    """
    steps = df['step'].values
    values = df[column].values

    # Remove NaN values for interpolation
    valid_mask = ~np.isnan(values)
    steps = steps[valid_mask]
    values = values[valid_mask]

    if len(steps) == 0:
        return np.full(len(step_grid), np.nan)

    # Interpolate onto grid
    # For points beyond the data range, use boundary values
    interpolated = np.interp(
        step_grid,
        steps,
        values,
        left=values[0],
        right=values[-1]
    )

    # Mark grid points beyond actual data as NaN (optional: use last value instead)
    # For now, we'll use the last value for extrapolation (already done by np.interp)

    return interpolated


def detect_env_switch_interval(agent_files: Dict[str, List[Tuple[int, Path]]]) -> Optional[int]:
    """
    Detect the environment switch interval from the data.

    Scans all loaded data for the first row where env_switch=True and
    extracts the step value, rounded to nearest 100.

    Args:
        agent_files: Dictionary mapping agent names to (seed, filepath) tuples

    Returns:
        Detected switch interval, or None if not found
    """
    first_switch_step = None

    for agent_name, files in agent_files.items():
        for seed, filepath in files:
            try:
                df = pd.read_csv(filepath)
                if 'env_switch' not in df.columns:
                    continue

                # Find first True value
                switch_rows = df[df['env_switch'] == True]
                if len(switch_rows) > 0:
                    step = switch_rows.iloc[0]['step']
                    # Round to nearest 100
                    rounded_step = int(round(step / 100) * 100)

                    if first_switch_step is None or rounded_step < first_switch_step:
                        first_switch_step = rounded_step

            except Exception:
                continue

    return first_switch_step


def compute_agent_statistics(
    agent_files: Dict[str, List[Tuple[int, Path]]],
    interpolation_step: int = 1000
) -> Dict[str, Dict]:
    """
    Compute interpolated statistics for each agent architecture.

    Args:
        agent_files: Dictionary mapping agent names to (seed, filepath) tuples
        interpolation_step: Step interval for the interpolation grid

    Returns:
        Dictionary with agent names as keys, containing:
        - step_grid: Common step array
        - mean: Mean values across seeds
        - std: Standard deviation across seeds
        - n_seeds: Number of seeds
        - raw_data: List of (seed, DataFrame) tuples
    """
    results = {}

    for agent_name, files in agent_files.items():
        # Load all seed data
        seed_data = []
        for seed, filepath in files:
            df = load_episodes_data(filepath)
            if df is not None:
                seed_data.append((seed, df))

        if len(seed_data) == 0:
            print(f"Warning: No valid data found for {agent_name}", file=sys.stderr)
            continue

        # Determine max step across all seeds
        max_step = max(df['step'].max() for _, df in seed_data)

        # Create common step grid
        step_grid = np.arange(0, max_step + interpolation_step, interpolation_step)

        # Interpolate each seed onto the grid
        interpolated_data = []
        for seed, df in seed_data:
            interp_values = interpolate_to_grid(df, step_grid, METRIC)
            interpolated_data.append(interp_values)

        # Stack and compute statistics
        stacked = np.vstack(interpolated_data)
        mean_values = np.nanmean(stacked, axis=0)
        std_values = np.nanstd(stacked, axis=0)

        results[agent_name] = {
            'step_grid': step_grid,
            'mean': mean_values,
            'std': std_values,
            'n_seeds': len(seed_data),
            'raw_data': seed_data,
            'interpolated': stacked,
        }

    return results


def format_step_label(x: float, pos) -> str:
    """Format step values for x-axis (thousands/millions)."""
    if x >= 1e6:
        return f'{x/1e6:.1f}M'
    elif x >= 1e3:
        return f'{x/1e3:.0f}K'
    else:
        return f'{int(x)}'


def plot_benchmark(
    agent_stats: Dict[str, Dict],
    switch_interval: Optional[int] = None,
    output: Optional[str] = None,
    show: bool = False,
    title: str = "Benchmark Comparison: Continual Learning Performance",
    figsize: Tuple[int, int] = (16, 10),
    dpi: int = 300,
):
    """
    Generate the benchmark comparison plot.

    Args:
        agent_stats: Statistics dictionary from compute_agent_statistics
        switch_interval: Environment switch interval for vertical lines
        output: Output filename (if None, auto-generate)
        show: Whether to display plot interactively
        title: Plot title
        figsize: Figure size in inches
        dpi: Resolution for saved figure
    """
    fig, ax = plt.subplots(figsize=figsize)

    # Determine global x-axis limits
    max_step = 0
    for agent_name, stats in agent_stats.items():
        if len(stats['step_grid']) > 0:
            max_step = max(max_step, stats['step_grid'][-1])

    # Plot each agent in consistent order
    plotted_agents = []
    for agent_name in AGENT_ORDER:
        if agent_name not in agent_stats:
            continue

        stats = agent_stats[agent_name]
        step_grid = stats['step_grid']
        mean = stats['mean']
        std = stats['std']
        n_seeds = stats['n_seeds']

        color = COLORS.get(agent_name, '#333333')
        display_name = DISPLAY_NAMES.get(agent_name, agent_name)
        label = f"{display_name} (n={n_seeds})"

        # Plot mean line
        ax.plot(step_grid, mean, label=label, color=color, linewidth=2.5, zorder=10)

        # Plot shaded region for ±1 std
        ax.fill_between(
            step_grid,
            mean - std,
            mean + std,
            alpha=0.25,
            color=color,
            zorder=5,
        )

        plotted_agents.append(agent_name)

    # Draw environment switch vertical lines
    if switch_interval is not None and switch_interval > 0:
        switch_steps = np.arange(switch_interval, max_step + 1, switch_interval)
        for i, step in enumerate(switch_steps):
            label = "Environment Switch" if i == 0 else None
            ax.axvline(
                x=step,
                color='gray',
                linestyle='--',
                alpha=0.5,
                linewidth=1.5,
                zorder=1,
                label=label,
            )

    # Styling
    ax.set_xlabel('Training Steps', fontsize=14, fontweight='bold')
    ax.set_ylabel(METRIC, fontsize=14, fontweight='bold')
    ax.set_title(title, fontsize=16, fontweight='bold', pad=20)

    # X-axis formatting
    ax.xaxis.set_major_formatter(plt.FuncFormatter(format_step_label))
    ax.tick_params(axis='both', which='major', labelsize=12)

    # Grid
    ax.grid(True, alpha=0.3, linestyle='-', linewidth=0.5)
    ax.set_axisbelow(True)

    # Legend
    ax.legend(
        loc='upper left',
        fontsize=12,
        framealpha=0.9,
        edgecolor='gray',
    )

    # Set x-axis limits
    ax.set_xlim(0, max_step)

    # Tight layout
    plt.tight_layout()

    # Save figure
    if output is None:
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        output = f'benchmark_comparison_{timestamp}.png'

    plt.savefig(output, dpi=dpi, bbox_inches='tight', facecolor='white', edgecolor='none')
    print(f"Plot saved to: {output}")

    # Show if requested
    if show:
        plt.show()

    plt.close()

    return output


def print_statistics(agent_stats: Dict[str, Dict]):
    """
    Print summary statistics table for each architecture.

    Args:
        agent_stats: Statistics dictionary from compute_agent_statistics
    """
    print("\n" + "=" * 80)
    print("BENCHMARK SUMMARY STATISTICS")
    print("=" * 80)

    # Collect stats for ranking
    stats_list = []

    for agent_name in AGENT_ORDER:
        if agent_name not in agent_stats:
            continue

        stats = agent_stats[agent_name]
        display_name = DISPLAY_NAMES.get(agent_name, agent_name)
        n_seeds = stats['n_seeds']
        mean = stats['mean']
        std = stats['std']

        # Final values (last grid point)
        final_mean = mean[-1] if len(mean) > 0 else 0.0
        final_std = std[-1] if len(std) > 0 else 0.0

        # Peak values (max of mean across all steps)
        peak_idx = np.argmax(mean) if len(mean) > 0 else 0
        peak_mean = mean[peak_idx] if len(mean) > 0 else 0.0
        peak_std = std[peak_idx] if len(std) > 0 else 0.0
        peak_step = stats['step_grid'][peak_idx] if len(stats['step_grid']) > 0 else 0

        stats_list.append({
            'agent': agent_name,
            'display_name': display_name,
            'n_seeds': n_seeds,
            'final_mean': final_mean,
            'final_std': final_std,
            'peak_mean': peak_mean,
            'peak_std': peak_std,
            'peak_step': peak_step,
        })

    # Sort by final performance (descending)
    stats_list.sort(key=lambda x: x['final_mean'], reverse=True)

    # Print individual stats
    for s in stats_list:
        print(f"\n{s['display_name']}:")
        print(f"  Seeds:                {s['n_seeds']}")
        print(f"  Final avg return:     {s['final_mean']:.2f} +/- {s['final_std']:.2f}")
        print(f"  Peak avg return:      {s['peak_mean']:.2f} +/- {s['peak_std']:.2f} "
              f"(at step {format_step_label(s['peak_step'], None)})")

    # Print ranking table
    print("\n" + "-" * 80)
    print("RANKING (by final average return)")
    print("-" * 80)
    print(f"{'Rank':<6} {'Architecture':<15} {'Final Return':<20} {'Seeds':<6}")
    print("-" * 80)

    for i, s in enumerate(stats_list, 1):
        final_str = f"{s['final_mean']:.2f} +/- {s['final_std']:.2f}"
        print(f"{i:<6} {s['display_name']:<15} {final_str:<20} {s['n_seeds']:<6}")

    print("=" * 80 + "\n")


def main():
    parser = argparse.ArgumentParser(
        description='Generate publication-quality benchmark comparison plots.',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Generate plot from benchmark results
  python plotting/plot_benchmark.py experiments/benchmark_comparison/

  # Generate plot with custom output filename
  python plotting/plot_benchmark.py experiments/benchmark_comparison/ \\
      --output my_comparison.png

  # Show plot interactively and print statistics
  python plotting/plot_benchmark.py experiments/benchmark_comparison/ \\
      --show --stats

  # Use custom interpolation step
  python plotting/plot_benchmark.py experiments/benchmark_comparison/ \\
      --interpolation-step 500
        """
    )

    parser.add_argument(
        'benchmark_dir',
        type=Path,
        nargs='?',
        default=Path('experiments/benchmark_comparison'),
        help='Path to benchmark results directory '
             '(default: experiments/benchmark_comparison)'
    )

    parser.add_argument(
        '--output', '-o',
        type=str,
        default=None,
        help='Output filename (default: auto-generated with timestamp)'
    )

    parser.add_argument(
        '--interpolation-step',
        type=int,
        default=1000,
        help='Step interval for interpolation grid (default: 1000)'
    )

    parser.add_argument(
        '--show',
        action='store_true',
        help='Display plot interactively in addition to saving'
    )

    parser.add_argument(
        '--stats',
        action='store_true',
        help='Print summary statistics table'
    )

    parser.add_argument(
        '--title',
        type=str,
        default='Benchmark Comparison: Continual Learning Performance',
        help='Custom plot title'
    )

    args = parser.parse_args()

    # Validate benchmark directory
    if not args.benchmark_dir.exists():
        print(f"Error: Benchmark directory not found: {args.benchmark_dir}",
              file=sys.stderr)
        sys.exit(1)

    if not args.benchmark_dir.is_dir():
        print(f"Error: Not a directory: {args.benchmark_dir}", file=sys.stderr)
        sys.exit(1)

    print(f"Scanning benchmark directory: {args.benchmark_dir}")

    # Discover all episodes.csv files
    agent_files = discover_episodes_files(args.benchmark_dir)

    if not agent_files:
        print("Error: No valid episodes.csv files found.", file=sys.stderr)
        sys.exit(1)

    # Print discovery summary
    print("\nDiscovered data:")
    for agent_name in AGENT_ORDER:
        if agent_name in agent_files:
            display_name = DISPLAY_NAMES.get(agent_name, agent_name)
            seeds = [seed for seed, _ in agent_files[agent_name]]
            print(f"  {display_name}: {len(seeds)} seed(s) - {seeds}")

    # Check for missing architectures
    for agent_name in AGENT_ORDER:
        if agent_name not in agent_files:
            display_name = DISPLAY_NAMES.get(agent_name, agent_name)
            print(f"  Warning: No data found for {display_name}", file=sys.stderr)

    # Detect environment switch interval
    print("\nDetecting environment switch interval...")
    switch_interval = detect_env_switch_interval(agent_files)
    if switch_interval:
        print(f"  Detected switch interval: {format_step_label(switch_interval, None)} steps")
    else:
        print("  No environment switches detected in data")

    # Compute statistics
    print("\nComputing interpolated statistics...")
    agent_stats = compute_agent_statistics(agent_files, args.interpolation_step)

    if not agent_stats:
        print("Error: Failed to compute statistics for any agent.", file=sys.stderr)
        sys.exit(1)

    # Print statistics if requested
    if args.stats:
        print_statistics(agent_stats)

    # Generate plot
    print("\nGenerating plot...")
    output_file = plot_benchmark(
        agent_stats,
        switch_interval=switch_interval,
        output=args.output,
        show=args.show,
        title=args.title,
    )

    print(f"\nDone! Plot saved to: {output_file}")


if __name__ == '__main__':
    main()

"""
Visualize threshold optimization results.

Creates charts and plots to help understand the relationship between
thresholds and detection performance.
"""

import json
import matplotlib.pyplot as plt
import numpy as np
from typing import Dict, List
import argparse


def load_results(filepath: str) -> dict:
    """Load optimization results from JSON."""
    with open(filepath, 'r') as f:
        return json.load(f)


def plot_score_distribution(results: List[dict], output_path: str = None):
    """Plot distribution of overall scores."""
    scores = [r['overall_score'] for r in results]

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.hist(scores, bins=30, edgecolor='black', alpha=0.7)
    ax.set_xlabel('Overall Score', fontsize=12)
    ax.set_ylabel('Frequency', fontsize=12)
    ax.set_title('Distribution of Overall Scores', fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3)

    # Add statistics
    mean_score = np.mean(scores)
    median_score = np.median(scores)
    ax.axvline(mean_score, color='red', linestyle='--', label=f'Mean: {mean_score:.3f}')
    ax.axvline(median_score, color='green', linestyle='--', label=f'Median: {median_score:.3f}')
    ax.legend()

    plt.tight_layout()

    if output_path:
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"Saved score distribution to {output_path}")
    else:
        plt.show()

    plt.close()


def plot_threshold_impact(results: List[dict], threshold_name: str, output_path: str = None):
    """
    Plot how a specific threshold affects performance.

    Args:
        results: List of result dictionaries
        threshold_name: Name of threshold to analyze (e.g., 'motion_threshold')
        output_path: Where to save plot
    """
    # Group by threshold value
    threshold_groups = {}
    for r in results:
        value = r['thresholds'][threshold_name]
        if value not in threshold_groups:
            threshold_groups[value] = []
        threshold_groups[value].append(r['overall_score'])

    # Calculate statistics for each value
    values = sorted(threshold_groups.keys())
    means = [np.mean(threshold_groups[v]) for v in values]
    stds = [np.std(threshold_groups[v]) for v in values]
    counts = [len(threshold_groups[v]) for v in values]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # Plot 1: Mean score with error bars
    ax1.errorbar(values, means, yerr=stds, marker='o', capsize=5, linewidth=2, markersize=8)
    ax1.set_xlabel(threshold_name.replace('_', ' ').title(), fontsize=12)
    ax1.set_ylabel('Mean Overall Score', fontsize=12)
    ax1.set_title(f'Impact of {threshold_name.replace("_", " ").title()}', fontsize=14, fontweight='bold')
    ax1.grid(True, alpha=0.3)

    # Plot 2: Box plot
    box_data = [threshold_groups[v] for v in values]
    bp = ax2.boxplot(box_data, labels=[str(v) for v in values], patch_artist=True)
    for patch in bp['boxes']:
        patch.set_facecolor('lightblue')
    ax2.set_xlabel(threshold_name.replace('_', ' ').title(), fontsize=12)
    ax2.set_ylabel('Overall Score', fontsize=12)
    ax2.set_title(f'Score Distribution by {threshold_name.replace("_", " ").title()}', fontsize=14)
    ax2.grid(True, alpha=0.3, axis='y')

    plt.tight_layout()

    if output_path:
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"Saved threshold impact plot to {output_path}")
    else:
        plt.show()

    plt.close()


def plot_top_configurations(results: List[dict], top_n: int = 10, output_path: str = None):
    """Plot comparison of top N configurations."""
    # Sort by score
    sorted_results = sorted(results, key=lambda r: r['overall_score'], reverse=True)
    top_results = sorted_results[:top_n]

    config_labels = [f"Config {i+1}" for i in range(len(top_results))]
    scores = [r['overall_score'] for r in top_results]

    # Also extract key thresholds for comparison
    motion_thresholds = [r['thresholds']['motion_threshold'] for r in top_results]
    awake_times = [r['thresholds']['awake_confirmation_time'] for r in top_results]

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # Plot 1: Overall scores
    axes[0, 0].barh(config_labels, scores, color='steelblue')
    axes[0, 0].set_xlabel('Overall Score', fontsize=11)
    axes[0, 0].set_title('Top Configuration Scores', fontsize=12, fontweight='bold')
    axes[0, 0].invert_yaxis()
    axes[0, 0].grid(True, alpha=0.3, axis='x')

    # Plot 2: Motion thresholds
    axes[0, 1].barh(config_labels, motion_thresholds, color='coral')
    axes[0, 1].set_xlabel('Motion Threshold', fontsize=11)
    axes[0, 1].set_title('Motion Threshold Values', fontsize=12, fontweight='bold')
    axes[0, 1].invert_yaxis()
    axes[0, 1].grid(True, alpha=0.3, axis='x')

    # Plot 3: Awake confirmation times
    axes[1, 0].barh(config_labels, awake_times, color='mediumseagreen')
    axes[1, 0].set_xlabel('Awake Confirmation Time (s)', fontsize=11)
    axes[1, 0].set_title('Awake Confirmation Times', fontsize=12, fontweight='bold')
    axes[1, 0].invert_yaxis()
    axes[1, 0].grid(True, alpha=0.3, axis='x')

    # Plot 4: State F1 scores
    if top_results[0].get('state_metrics'):
        states = list(top_results[0]['state_metrics'].keys())
        x = np.arange(len(config_labels))
        width = 0.25

        for i, state in enumerate(states):
            f1_scores = [r['state_metrics'].get(state, {}).get('f1_score', 0) for r in top_results]
            axes[1, 1].bar(x + i*width, f1_scores, width, label=state.capitalize())

        axes[1, 1].set_xlabel('Configuration', fontsize=11)
        axes[1, 1].set_ylabel('F1 Score', fontsize=11)
        axes[1, 1].set_title('State Detection F1 Scores', fontsize=12, fontweight='bold')
        axes[1, 1].set_xticks(x + width)
        axes[1, 1].set_xticklabels([f"C{i+1}" for i in range(len(config_labels))], rotation=45)
        axes[1, 1].legend()
        axes[1, 1].grid(True, alpha=0.3, axis='y')
    else:
        axes[1, 1].text(0.5, 0.5, 'No state metrics available',
                       ha='center', va='center', transform=axes[1, 1].transAxes)

    plt.tight_layout()

    if output_path:
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"Saved top configurations plot to {output_path}")
    else:
        plt.show()

    plt.close()


def plot_confusion_matrix_comparison(results: List[dict], top_n: int = 3, output_path: str = None):
    """Plot confusion matrices for top N configurations."""
    sorted_results = sorted(results, key=lambda r: r['overall_score'], reverse=True)
    top_results = sorted_results[:top_n]

    if not top_results[0].get('state_metrics'):
        print("No state metrics available for confusion matrix")
        return

    states = ['asleep', 'stirring', 'awake']
    n_configs = len(top_results)

    fig, axes = plt.subplots(1, n_configs, figsize=(6*n_configs, 5))
    if n_configs == 1:
        axes = [axes]

    for idx, result in enumerate(top_results):
        # Build confusion matrix
        confusion = np.zeros((3, 3))
        for i, true_state in enumerate(states):
            metrics = result['state_metrics'].get(true_state)
            if metrics:
                # This is simplified - actual confusion would need more detailed data
                # For now, just show relative performance
                confusion[i, i] = metrics.get('precision', 0)

        im = axes[idx].imshow(confusion, cmap='Blues', aspect='auto', vmin=0, vmax=1)
        axes[idx].set_xticks(range(3))
        axes[idx].set_yticks(range(3))
        axes[idx].set_xticklabels(states, rotation=45)
        axes[idx].set_yticklabels(states)
        axes[idx].set_xlabel('Predicted', fontsize=10)
        axes[idx].set_ylabel('True', fontsize=10)
        axes[idx].set_title(f"Config {idx+1}\n(Score: {result['overall_score']:.3f})",
                           fontsize=11, fontweight='bold')

        # Add text annotations
        for i in range(3):
            for j in range(3):
                text = axes[idx].text(j, i, f'{confusion[i, j]:.2f}',
                                    ha="center", va="center", color="black", fontsize=9)

    plt.colorbar(im, ax=axes, label='Performance')
    plt.tight_layout()

    if output_path:
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"Saved confusion matrix comparison to {output_path}")
    else:
        plt.show()

    plt.close()


def generate_all_plots(results_file: str, output_dir: str = "."):
    """Generate all visualization plots."""
    import os

    print(f"Loading results from {results_file}...")
    data = load_results(results_file)
    results = data['results']

    print(f"Loaded {len(results)} optimization results")

    os.makedirs(output_dir, exist_ok=True)

    # Generate plots
    print("\nGenerating visualizations...")

    plot_score_distribution(results, f"{output_dir}/score_distribution.png")

    # Plot impact of key thresholds
    key_thresholds = ['motion_threshold', 'motion_min_area',
                     'awake_confirmation_time', 'sleep_confirmation_time']

    for threshold in key_thresholds:
        plot_threshold_impact(results, threshold,
                            f"{output_dir}/impact_{threshold}.png")

    plot_top_configurations(results, top_n=10,
                          output_path=f"{output_dir}/top_configurations.png")

    print(f"\nAll plots saved to {output_dir}/")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Visualize threshold optimization results")
    parser.add_argument("results_file", help="Path to optimization results JSON")
    parser.add_argument("--output-dir", default="plots",
                       help="Directory to save plots")

    args = parser.parse_args()

    generate_all_plots(args.results_file, args.output_dir)

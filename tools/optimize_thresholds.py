"""
Automated threshold optimization using grid search.

Systematically tests threshold combinations to find optimal configuration
for your specific video data and environment.
"""

import itertools
import json
import logging
from typing import Dict, List, Tuple
from dataclasses import dataclass, asdict
import numpy as np
from datetime import datetime
import os

from annotation_schema import VideoAnnotation, AnnotationDataset
from threshold_evaluator import ThresholdConfig, ThresholdEvaluator, EvaluationResult, print_evaluation_report


logger = logging.getLogger(__name__)


@dataclass
class ThresholdRange:
    """Define range of values to test for each threshold."""
    # Motion detection
    motion_threshold: List[int] = None
    motion_min_area: List[int] = None
    awake_confidence_threshold: List[float] = None

    # Audio detection
    cry_threshold: List[float] = None

    # Timing
    awake_confirmation_time: List[float] = None
    sleep_confirmation_time: List[float] = None

    # Pose estimation
    keypoint_confidence_threshold: List[float] = None
    unsafe_position_threshold: List[float] = None

    def __post_init__(self):
        """Set default ranges if not provided."""
        if self.motion_threshold is None:
            self.motion_threshold = [15, 20, 25, 30, 35]
        if self.motion_min_area is None:
            self.motion_min_area = [300, 500, 700, 1000]
        if self.awake_confidence_threshold is None:
            self.awake_confidence_threshold = [0.5, 0.6, 0.7, 0.8]
        if self.cry_threshold is None:
            self.cry_threshold = [0.5, 0.6, 0.7, 0.8]
        if self.awake_confirmation_time is None:
            self.awake_confirmation_time = [15.0, 30.0, 45.0, 60.0]
        if self.sleep_confirmation_time is None:
            self.sleep_confirmation_time = [180.0, 240.0, 300.0, 360.0]
        if self.keypoint_confidence_threshold is None:
            self.keypoint_confidence_threshold = [0.2, 0.3, 0.4]
        if self.unsafe_position_threshold is None:
            self.unsafe_position_threshold = [0.6, 0.7, 0.8]

    def get_parameter_space(self) -> Dict[str, List]:
        """Get all parameter ranges as a dictionary."""
        return {
            'motion_threshold': self.motion_threshold,
            'motion_min_area': self.motion_min_area,
            'awake_confidence_threshold': self.awake_confidence_threshold,
            'cry_threshold': self.cry_threshold,
            'awake_confirmation_time': self.awake_confirmation_time,
            'sleep_confirmation_time': self.sleep_confirmation_time,
            'keypoint_confidence_threshold': self.keypoint_confidence_threshold,
            'unsafe_position_threshold': self.unsafe_position_threshold
        }

    def total_combinations(self) -> int:
        """Calculate total number of threshold combinations to test."""
        space = self.get_parameter_space()
        return np.prod([len(values) for values in space.values()])


class GridSearchOptimizer:
    """Perform grid search to find optimal thresholds."""

    def __init__(self, dataset: AnnotationDataset, threshold_ranges: ThresholdRange,
                 max_combinations: int = None):
        """
        Initialize optimizer.

        Args:
            dataset: Annotated videos for evaluation
            threshold_ranges: Ranges of threshold values to test
            max_combinations: Maximum combinations to test (for sampling large spaces)
        """
        self.dataset = dataset
        self.threshold_ranges = threshold_ranges
        self.max_combinations = max_combinations
        self.results: List[EvaluationResult] = []
        self.logger = logging.getLogger(__name__)

    def _generate_configurations(self) -> List[ThresholdConfig]:
        """Generate all threshold configurations to test."""
        param_space = self.threshold_ranges.get_parameter_space()
        param_names = list(param_space.keys())
        param_values = [param_space[name] for name in param_names]

        # Generate all combinations
        all_combinations = list(itertools.product(*param_values))

        # Sample if too many combinations
        if self.max_combinations and len(all_combinations) > self.max_combinations:
            self.logger.info(f"Sampling {self.max_combinations} from {len(all_combinations)} combinations")
            indices = np.random.choice(len(all_combinations), self.max_combinations, replace=False)
            all_combinations = [all_combinations[i] for i in indices]

        # Create ThresholdConfig objects
        configurations = []
        for combo in all_combinations:
            config_dict = {name: value for name, value in zip(param_names, combo)}
            configurations.append(ThresholdConfig(**config_dict))

        return configurations

    def optimize(self, metric: str = 'overall', show_progress: bool = True) -> Tuple[ThresholdConfig, EvaluationResult]:
        """
        Run grid search optimization.

        Args:
            metric: Which metric to optimize ('overall', 'state_f1', 'cry_f1')
            show_progress: Whether to print progress

        Returns:
            Tuple of (best_config, best_result)
        """
        configurations = self._generate_configurations()
        total = len(configurations)

        self.logger.info(f"Starting grid search with {total} configurations")

        best_config = None
        best_result = None
        best_score = -1

        for i, config in enumerate(configurations):
            if show_progress and (i % 10 == 0 or i == total - 1):
                print(f"Testing configuration {i+1}/{total} ({(i+1)/total*100:.1f}%)")

            try:
                evaluator = ThresholdEvaluator(config)
                result = evaluator.evaluate_dataset(self.dataset)
                self.results.append(result)

                # Determine score based on metric
                if metric == 'overall':
                    score = result.overall_score
                elif metric == 'state_f1':
                    score = np.mean([m.f1_score() for m in result.state_metrics.values()])
                elif metric == 'cry_f1':
                    score = result.cry_metrics.f1_score()
                else:
                    score = result.overall_score

                # Update best
                if score > best_score:
                    best_score = score
                    best_config = config
                    best_result = result

            except Exception as e:
                self.logger.error(f"Error evaluating configuration: {e}")
                continue

        self.logger.info(f"Grid search complete. Best score: {best_score:.3f}")

        return best_config, best_result

    def get_top_n(self, n: int = 10) -> List[Tuple[ThresholdConfig, EvaluationResult]]:
        """
        Get top N configurations by overall score.

        Args:
            n: Number of top results to return

        Returns:
            List of (config, result) tuples sorted by score
        """
        sorted_results = sorted(self.results, key=lambda r: r.overall_score, reverse=True)
        return [(r.thresholds, r) for r in sorted_results[:n]]

    def save_results(self, output_path: str):
        """
        Save all results to JSON file.

        Args:
            output_path: Path to save results
        """
        results_data = []

        for result in self.results:
            data = {
                'thresholds': result.thresholds.to_dict(),
                'overall_score': result.overall_score,
                'state_metrics': {
                    state: {
                        'precision': m.precision(),
                        'recall': m.recall(),
                        'f1_score': m.f1_score(),
                        'accuracy': m.accuracy()
                    }
                    for state, m in result.state_metrics.items()
                },
                'cry_metrics': {
                    'precision': result.cry_metrics.precision(),
                    'recall': result.cry_metrics.recall(),
                    'f1_score': result.cry_metrics.f1_score()
                }
            }
            results_data.append(data)

        output = {
            'timestamp': datetime.now().isoformat(),
            'total_videos': len(self.dataset),
            'total_duration': self.dataset.total_duration(),
            'configurations_tested': len(self.results),
            'results': results_data
        }

        with open(output_path, 'w') as f:
            json.dump(output, f, indent=2)

        self.logger.info(f"Results saved to {output_path}")


class RandomSearchOptimizer(GridSearchOptimizer):
    """Random search variant for large parameter spaces."""

    def _generate_configurations(self) -> List[ThresholdConfig]:
        """Generate random sample of configurations."""
        param_space = self.threshold_ranges.get_parameter_space()

        n_samples = self.max_combinations or 100
        configurations = []

        for _ in range(n_samples):
            config_dict = {
                name: np.random.choice(values)
                for name, values in param_space.items()
            }
            configurations.append(ThresholdConfig(**config_dict))

        return configurations


def create_optimized_config_file(best_config: ThresholdConfig, original_config_path: str,
                                 output_path: str):
    """
    Create a new config.yaml with optimized thresholds.

    Args:
        best_config: Optimized threshold configuration
        original_config_path: Path to original config.yaml
        output_path: Where to save optimized config
    """
    import yaml

    # Load original config
    with open(original_config_path, 'r') as f:
        config = yaml.safe_load(f)

    # Update thresholds
    if 'detection' not in config:
        config['detection'] = {}

    config['detection']['motion_threshold'] = best_config.motion_threshold
    config['detection']['motion_min_area'] = best_config.motion_min_area
    config['detection']['awake_confidence_threshold'] = best_config.awake_confidence_threshold

    if 'audio' not in config:
        config['audio'] = {}
    config['audio']['cry_threshold'] = best_config.cry_threshold

    if 'sleep_tracking' not in config:
        config['sleep_tracking'] = {}
    config['sleep_tracking']['awake_confirmation_time'] = best_config.awake_confirmation_time
    config['sleep_tracking']['sleep_confirmation_time'] = best_config.sleep_confirmation_time

    if 'detect_unsafe_positions' not in config:
        config['detect_unsafe_positions'] = {}
    config['detect_unsafe_positions']['keypoint_confidence_threshold'] = best_config.keypoint_confidence_threshold
    config['detect_unsafe_positions']['unsafe_position_threshold'] = best_config.unsafe_position_threshold

    # Save optimized config
    with open(output_path, 'w') as f:
        yaml.dump(config, f, default_flow_style=False, sort_keys=False)

    print(f"Optimized config saved to {output_path}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Optimize detection thresholds using grid search")
    parser.add_argument("annotations_dir", help="Directory containing annotation JSON files")
    parser.add_argument("--output", default="optimization_results.json",
                       help="Output file for results")
    parser.add_argument("--config", default="config.yaml",
                       help="Original config.yaml path")
    parser.add_argument("--optimized-config", default="config_optimized.yaml",
                       help="Output path for optimized config")
    parser.add_argument("--max-combinations", type=int,
                       help="Maximum combinations to test (for sampling)")
    parser.add_argument("--random-search", action="store_true",
                       help="Use random search instead of grid search")
    parser.add_argument("--metric", default="overall",
                       choices=['overall', 'state_f1', 'cry_f1'],
                       help="Metric to optimize")

    args = parser.parse_args()

    # Setup logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )

    # Load dataset
    print(f"Loading annotations from {args.annotations_dir}...")
    dataset = AnnotationDataset()
    dataset.add_from_directory(args.annotations_dir)
    print(f"Loaded {len(dataset)} annotated videos ({dataset.total_duration():.1f}s total)")

    if len(dataset) == 0:
        print("Error: No annotations found!")
        exit(1)

    # Define threshold ranges to test
    threshold_ranges = ThresholdRange()
    print(f"Parameter space: {threshold_ranges.total_combinations()} combinations")

    # Create optimizer
    if args.random_search:
        print("Using random search")
        optimizer = RandomSearchOptimizer(dataset, threshold_ranges, args.max_combinations)
    else:
        print("Using grid search")
        optimizer = GridSearchOptimizer(dataset, threshold_ranges, args.max_combinations)

    # Run optimization
    print("\nStarting optimization...")
    best_config, best_result = optimizer.optimize(metric=args.metric, show_progress=True)

    # Print results
    print("\n" + "="*80)
    print("OPTIMIZATION COMPLETE")
    print("="*80)
    print_evaluation_report(best_result)

    # Save all results
    optimizer.save_results(args.output)

    # Show top 5 configurations
    print("\nTop 5 Configurations:")
    print("-"*80)
    for i, (config, result) in enumerate(optimizer.get_top_n(5), 1):
        print(f"\n#{i}: Score = {result.overall_score:.3f}")
        print(f"  motion_threshold: {config.motion_threshold}")
        print(f"  motion_min_area: {config.motion_min_area}")
        print(f"  awake_confirmation: {config.awake_confirmation_time}s")
        print(f"  sleep_confirmation: {config.sleep_confirmation_time}s")

    # Create optimized config file
    if os.path.exists(args.config):
        create_optimized_config_file(best_config, args.config, args.optimized_config)
        print(f"\nOptimized configuration saved to {args.optimized_config}")
        print("Review the results and use this config for your baby monitor!")
    else:
        print(f"\nWarning: Could not find {args.config}, skipping config file generation")

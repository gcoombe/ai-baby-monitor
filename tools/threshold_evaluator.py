"""
Evaluate detection thresholds against ground truth annotations.

This module runs the baby monitor detection pipeline with configurable thresholds
and compares the results against manually annotated ground truth data.
"""

import cv2
import numpy as np
import yaml
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass, field
from collections import defaultdict
import logging

from annotation_schema import VideoAnnotation, AnnotationDataset

# Import detection components
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from models.pose_estimator import TF_AVAILABLE
if TF_AVAILABLE:
    from models.top_view_estimator import TopViewBabyPoseEstimator
    from models.side_view_estimator import SideViewBabyPoseEstimator


logger = logging.getLogger(__name__)


@dataclass
class ThresholdConfig:
    """Configuration for detection thresholds to test."""
    # Motion detection
    motion_threshold: int = 25
    motion_min_area: int = 500
    awake_confidence_threshold: float = 0.7

    # Audio detection
    cry_threshold: float = 0.6

    # Timing
    awake_confirmation_time: float = 30.0  # seconds
    sleep_confirmation_time: float = 300.0  # seconds

    # Pose estimation
    keypoint_confidence_threshold: float = 0.3
    unsafe_position_threshold: float = 0.7

    def to_dict(self) -> dict:
        """Convert to dictionary for logging."""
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


@dataclass
class DetectionMetrics:
    """Metrics for evaluating detection performance."""
    true_positives: int = 0
    false_positives: int = 0
    true_negatives: int = 0
    false_negatives: int = 0

    def precision(self) -> float:
        """Calculate precision (TP / (TP + FP))."""
        denom = self.true_positives + self.false_positives
        return self.true_positives / denom if denom > 0 else 0.0

    def recall(self) -> float:
        """Calculate recall (TP / (TP + FN))."""
        denom = self.true_positives + self.false_negatives
        return self.true_positives / denom if denom > 0 else 0.0

    def f1_score(self) -> float:
        """Calculate F1 score (harmonic mean of precision and recall)."""
        p = self.precision()
        r = self.recall()
        return 2 * (p * r) / (p + r) if (p + r) > 0 else 0.0

    def accuracy(self) -> float:
        """Calculate accuracy ((TP + TN) / total)."""
        total = self.true_positives + self.false_positives + self.true_negatives + self.false_negatives
        return (self.true_positives + self.true_negatives) / total if total > 0 else 0.0

    def __str__(self) -> str:
        return (f"Precision: {self.precision():.3f}, Recall: {self.recall():.3f}, "
                f"F1: {self.f1_score():.3f}, Accuracy: {self.accuracy():.3f}")


@dataclass
class EvaluationResult:
    """Results from evaluating a threshold configuration."""
    thresholds: ThresholdConfig
    state_metrics: Dict[str, DetectionMetrics] = field(default_factory=dict)
    cry_metrics: DetectionMetrics = field(default_factory=DetectionMetrics)
    position_metrics: Dict[str, DetectionMetrics] = field(default_factory=dict)
    overall_score: float = 0.0

    def calculate_overall_score(self, weights: Optional[Dict[str, float]] = None):
        """
        Calculate weighted overall score.

        Args:
            weights: Dict of metric weights, e.g. {'state': 0.5, 'cry': 0.3, 'position': 0.2}
        """
        if weights is None:
            weights = {'state': 0.6, 'cry': 0.3, 'position': 0.1}

        score = 0.0

        # State F1 scores
        if self.state_metrics:
            state_f1 = np.mean([m.f1_score() for m in self.state_metrics.values()])
            score += weights.get('state', 0.0) * state_f1

        # Cry F1 score
        score += weights.get('cry', 0.0) * self.cry_metrics.f1_score()

        # Position F1 scores
        if self.position_metrics:
            position_f1 = np.mean([m.f1_score() for m in self.position_metrics.values()])
            score += weights.get('position', 0.0) * position_f1

        self.overall_score = score
        return score


class MotionDetector:
    """Simple motion detection for evaluation (mimics VideoMonitor logic)."""

    def __init__(self, threshold: int = 25, min_area: int = 500):
        self.threshold = threshold
        self.min_area = min_area
        self.bg_subtractor = cv2.createBackgroundSubtractorMOG2(
            history=500, varThreshold=threshold, detectShadows=False
        )
        self.motion_history = []

    def detect(self, frame: np.ndarray) -> Tuple[float, bool]:
        """
        Detect motion in frame.

        Returns:
            Tuple of (motion_level, is_significant_motion)
        """
        fg_mask = self.bg_subtractor.apply(frame)

        # Find contours
        contours, _ = cv2.findContours(fg_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        # Calculate motion level
        motion_areas = [cv2.contourArea(c) for c in contours if cv2.contourArea(c) > self.min_area]
        motion_level = sum(motion_areas) / (frame.shape[0] * frame.shape[1]) if motion_areas else 0

        # Check if significant motion
        has_motion = len(motion_areas) > 0

        return motion_level, has_motion


class StateTracker:
    """Track baby state with confirmation times (mimics VideoMonitor state machine)."""

    def __init__(self, awake_confirmation: float = 30, sleep_confirmation: float = 300):
        self.awake_confirmation = awake_confirmation
        self.sleep_confirmation = sleep_confirmation
        self.current_state = "asleep"
        self.state_start_time = 0
        self.pending_state = None
        self.pending_start_time = None

    def update(self, timestamp: float, has_motion: bool) -> str:
        """
        Update state based on motion detection.

        Args:
            timestamp: Current video timestamp in seconds
            has_motion: Whether motion was detected

        Returns:
            Current state: "asleep", "stirring", or "awake"
        """
        if has_motion:
            # Motion detected
            if self.current_state == "asleep":
                # Transition to stirring, start confirmation timer for awake
                if self.pending_state != "awake":
                    self.pending_state = "awake"
                    self.pending_start_time = timestamp
                    return "stirring"
                elif timestamp - self.pending_start_time >= self.awake_confirmation:
                    # Confirmed awake
                    self.current_state = "awake"
                    self.state_start_time = timestamp
                    self.pending_state = None
                    return "awake"
                else:
                    return "stirring"
            else:
                # Already awake or stirring, reset sleep timer
                self.pending_state = None
                return self.current_state
        else:
            # No motion
            if self.current_state == "awake":
                # Start confirmation timer for asleep
                if self.pending_state != "asleep":
                    self.pending_state = "asleep"
                    self.pending_start_time = timestamp
                elif timestamp - self.pending_start_time >= self.sleep_confirmation:
                    # Confirmed asleep
                    self.current_state = "asleep"
                    self.state_start_time = timestamp
                    self.pending_state = None
            return self.current_state


class ThresholdEvaluator:
    """Evaluate threshold configurations against ground truth."""

    def __init__(self, config: ThresholdConfig):
        self.config = config
        self.logger = logging.getLogger(__name__)

    def evaluate_video(self, video_path: str, ground_truth: VideoAnnotation,
                       sample_rate: int = 30) -> EvaluationResult:
        """
        Evaluate detection on a single video.

        Args:
            video_path: Path to video file
            ground_truth: Ground truth annotations
            sample_rate: Process every Nth frame (default: 30 = 1fps for 30fps video)

        Returns:
            EvaluationResult with metrics
        """
        result = EvaluationResult(thresholds=self.config)

        # Initialize detectors
        motion_detector = MotionDetector(
            threshold=self.config.motion_threshold,
            min_area=self.config.motion_min_area
        )
        state_tracker = StateTracker(
            awake_confirmation=self.config.awake_confirmation_time,
            sleep_confirmation=self.config.sleep_confirmation_time
        )

        # Initialize metrics
        state_metrics = defaultdict(lambda: {'tp': 0, 'fp': 0, 'tn': 0, 'fn': 0})
        cry_metrics = {'tp': 0, 'fp': 0, 'tn': 0, 'fn': 0}

        # Process video
        cap = cv2.VideoCapture(video_path)
        fps = cap.get(cv2.CAP_PROP_FPS)
        frame_count = 0

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            # Sample frames
            if frame_count % sample_rate != 0:
                frame_count += 1
                continue

            timestamp = frame_count / fps

            # Detect motion
            motion_level, has_motion = motion_detector.detect(frame)

            # Update state
            predicted_state = state_tracker.update(timestamp, has_motion)

            # Get ground truth
            gt_state = ground_truth.get_state_at_time(timestamp)
            gt_crying = ground_truth.is_crying_at_time(timestamp)

            # Compare state prediction
            if gt_state is not None:
                if predicted_state == gt_state:
                    state_metrics[gt_state]['tp'] += 1
                    # True negative for other states
                    for state in ['asleep', 'stirring', 'awake']:
                        if state != gt_state:
                            state_metrics[state]['tn'] += 1
                else:
                    state_metrics[gt_state]['fn'] += 1
                    state_metrics[predicted_state]['fp'] += 1
                    # True negative for remaining state
                    for state in ['asleep', 'stirring', 'awake']:
                        if state != gt_state and state != predicted_state:
                            state_metrics[state]['tn'] += 1

            # TODO: Compare cry detection (requires audio processing)
            # For now, skip cry metrics

            frame_count += 1

        cap.release()

        # Convert to DetectionMetrics objects
        for state, counts in state_metrics.items():
            result.state_metrics[state] = DetectionMetrics(
                true_positives=counts['tp'],
                false_positives=counts['fp'],
                true_negatives=counts['tn'],
                false_negatives=counts['fn']
            )

        result.cry_metrics = DetectionMetrics(
            true_positives=cry_metrics['tp'],
            false_positives=cry_metrics['fp'],
            true_negatives=cry_metrics['tn'],
            false_negatives=cry_metrics['fn']
        )

        # Calculate overall score
        result.calculate_overall_score()

        return result

    def evaluate_dataset(self, dataset: AnnotationDataset) -> EvaluationResult:
        """
        Evaluate across multiple videos.

        Args:
            dataset: Collection of annotated videos

        Returns:
            Aggregated evaluation results
        """
        combined_result = EvaluationResult(thresholds=self.config)

        for annotation in dataset.annotations:
            video_result = self.evaluate_video(annotation.video_path, annotation)

            # Aggregate metrics
            for state, metrics in video_result.state_metrics.items():
                if state not in combined_result.state_metrics:
                    combined_result.state_metrics[state] = DetectionMetrics()

                m = combined_result.state_metrics[state]
                m.true_positives += metrics.true_positives
                m.false_positives += metrics.false_positives
                m.true_negatives += metrics.true_negatives
                m.false_negatives += metrics.false_negatives

            # Aggregate cry metrics
            c = combined_result.cry_metrics
            m = video_result.cry_metrics
            c.true_positives += m.true_positives
            c.false_positives += m.false_positives
            c.true_negatives += m.true_negatives
            c.false_negatives += m.false_negatives

        # Calculate overall score
        combined_result.calculate_overall_score()

        return combined_result


def print_evaluation_report(result: EvaluationResult):
    """Print a formatted evaluation report."""
    print("\n" + "="*80)
    print("THRESHOLD EVALUATION REPORT")
    print("="*80)

    print("\nThreshold Configuration:")
    for key, value in result.thresholds.to_dict().items():
        print(f"  {key}: {value}")

    print("\n" + "-"*80)
    print("State Detection Metrics:")
    print("-"*80)
    for state, metrics in result.state_metrics.items():
        print(f"\n{state.upper()}:")
        print(f"  {metrics}")
        print(f"  TP: {metrics.true_positives}, FP: {metrics.false_positives}, "
              f"TN: {metrics.true_negatives}, FN: {metrics.false_negatives}")

    print("\n" + "-"*80)
    print("Cry Detection Metrics:")
    print("-"*80)
    print(f"  {result.cry_metrics}")

    print("\n" + "-"*80)
    print(f"Overall Score: {result.overall_score:.3f}")
    print("="*80 + "\n")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Evaluate detection thresholds")
    parser.add_argument("video", help="Path to video file")
    parser.add_argument("annotation", help="Path to annotation JSON")
    parser.add_argument("--motion-threshold", type=int, default=25)
    parser.add_argument("--motion-min-area", type=int, default=500)
    parser.add_argument("--awake-confidence", type=float, default=0.7)
    parser.add_argument("--awake-confirmation", type=float, default=30.0)
    parser.add_argument("--sleep-confirmation", type=float, default=300.0)

    args = parser.parse_args()

    # Load annotation
    ground_truth = VideoAnnotation.from_json(args.annotation)

    # Create threshold config
    config = ThresholdConfig(
        motion_threshold=args.motion_threshold,
        motion_min_area=args.motion_min_area,
        awake_confidence_threshold=args.awake_confidence,
        awake_confirmation_time=args.awake_confirmation,
        sleep_confirmation_time=args.sleep_confirmation
    )

    # Evaluate
    evaluator = ThresholdEvaluator(config)
    result = evaluator.evaluate_video(args.video, ground_truth)

    # Print report
    print_evaluation_report(result)

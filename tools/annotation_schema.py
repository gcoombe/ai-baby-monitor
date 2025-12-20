"""
Annotation schema for ground truth labeling of baby monitor videos.

Supports importing from external annotation tools (CVAT, Label Studio, etc.)
"""

from dataclasses import dataclass, field
from typing import List, Optional
import json
from datetime import datetime


@dataclass
class TimeRange:
    """Represents a time range in seconds."""
    start: float
    end: float

    def overlaps(self, other: 'TimeRange') -> bool:
        """Check if this range overlaps with another."""
        return not (self.end <= other.start or self.start >= other.end)

    def contains(self, timestamp: float) -> bool:
        """Check if timestamp falls within this range."""
        return self.start <= timestamp <= self.end


@dataclass
class StateAnnotation:
    """
    Ground truth for baby state during a time range.
    
    Note: In annotation tools (CVAT, Label Studio), use 'state' as the label
    with attributes: {"value": "asleep"|"stirring"|"awake", "confidence": 0.0-1.0}
    """
    start: float  # seconds from video start
    end: float    # seconds from video start
    state: str    # "asleep", "stirring", "awake"
    confidence: Optional[float] = None  # optional confidence if annotator is uncertain

    @property
    def time_range(self) -> TimeRange:
        return TimeRange(self.start, self.end)


@dataclass
class CryAnnotation:
    """Ground truth for crying events."""
    start: float
    end: float
    intensity: Optional[str] = None  # "low", "medium", "high"

    @property
    def time_range(self) -> TimeRange:
        return TimeRange(self.start, self.end)


@dataclass
class PositionAnnotation:
    """Ground truth for baby position/pose."""
    start: float
    end: float
    position: str  # "back", "front", "side_left", "side_right", "unknown"
    is_unsafe: bool = False
    notes: Optional[str] = None

    @property
    def time_range(self) -> TimeRange:
        return TimeRange(self.start, self.end)


@dataclass
class MotionAnnotation:
    """Ground truth for motion events."""
    start: float
    end: float
    has_motion: bool
    motion_level: Optional[str] = None  # "low", "medium", "high"

    @property
    def time_range(self) -> TimeRange:
        return TimeRange(self.start, self.end)


@dataclass
class VideoAnnotation:
    """Complete ground truth annotation for a single video."""
    video_path: str
    duration: float  # total video duration in seconds
    states: List[StateAnnotation] = field(default_factory=list)
    cries: List[CryAnnotation] = field(default_factory=list)
    positions: List[PositionAnnotation] = field(default_factory=list)
    motions: List[MotionAnnotation] = field(default_factory=list)
    metadata: dict = field(default_factory=dict)

    def get_state_at_time(self, timestamp: float) -> Optional[str]:
        """Get the annotated state at a specific timestamp."""
        for state in self.states:
            if state.time_range.contains(timestamp):
                return state.state
        return None

    def is_crying_at_time(self, timestamp: float) -> bool:
        """Check if baby is crying at a specific timestamp."""
        return any(cry.time_range.contains(timestamp) for cry in self.cries)

    def get_position_at_time(self, timestamp: float) -> Optional[str]:
        """Get the annotated position at a specific timestamp."""
        for position in self.positions:
            if position.time_range.contains(timestamp):
                return position.position
        return None

    def has_motion_at_time(self, timestamp: float) -> Optional[bool]:
        """Check if there's motion at a specific timestamp."""
        for motion in self.motions:
            if motion.time_range.contains(timestamp):
                return motion.has_motion
        return None

    def to_json(self, filepath: str):
        """Save annotation to JSON file."""
        data = {
            "video_path": self.video_path,
            "duration": self.duration,
            "annotated_date": datetime.now().isoformat(),
            "states": [
                {"start": s.start, "end": s.end, "state": s.state,
                 "confidence": s.confidence}
                for s in self.states
            ],
            "cries": [
                {"start": c.start, "end": c.end, "intensity": c.intensity}
                for c in self.cries
            ],
            "positions": [
                {"start": p.start, "end": p.end, "position": p.position,
                 "is_unsafe": p.is_unsafe, "notes": p.notes}
                for p in self.positions
            ],
            "motions": [
                {"start": m.start, "end": m.end, "has_motion": m.has_motion,
                 "motion_level": m.motion_level}
                for m in self.motions
            ],
            "metadata": self.metadata
        }

        with open(filepath, 'w') as f:
            json.dump(data, f, indent=2)

    @staticmethod
    def from_json(filepath: str) -> 'VideoAnnotation':
        """Load annotation from JSON file."""
        with open(filepath, 'r') as f:
            data = json.load(f)

        annotation = VideoAnnotation(
            video_path=data["video_path"],
            duration=data["duration"],
            metadata=data.get("metadata", {})
        )

        # Load states
        for s in data.get("states", []):
            annotation.states.append(StateAnnotation(
                start=s["start"],
                end=s["end"],
                state=s["state"],
                confidence=s.get("confidence")
            ))

        # Load cries
        for c in data.get("cries", []):
            annotation.cries.append(CryAnnotation(
                start=c["start"],
                end=c["end"],
                intensity=c.get("intensity")
            ))

        # Load positions
        for p in data.get("positions", []):
            annotation.positions.append(PositionAnnotation(
                start=p["start"],
                end=p["end"],
                position=p["position"],
                is_unsafe=p.get("is_unsafe", False),
                notes=p.get("notes")
            ))

        # Load motions
        for m in data.get("motions", []):
            annotation.motions.append(MotionAnnotation(
                start=m["start"],
                end=m["end"],
                has_motion=m["has_motion"],
                motion_level=m.get("motion_level")
            ))

        return annotation


@dataclass
class AnnotationDataset:
    """Collection of annotated videos for evaluation."""
    annotations: List[VideoAnnotation] = field(default_factory=list)

    def add_from_json(self, filepath: str):
        """Add annotation from JSON file."""
        self.annotations.append(VideoAnnotation.from_json(filepath))

    def add_from_directory(self, directory: str):
        """Load all JSON annotations from a directory."""
        import glob
        import os

        pattern = os.path.join(directory, "*.json")
        for filepath in glob.glob(pattern):
            try:
                self.add_from_json(filepath)
            except Exception as e:
                print(f"Warning: Failed to load {filepath}: {e}")

    def total_duration(self) -> float:
        """Get total duration of all annotated videos."""
        return sum(a.duration for a in self.annotations)

    def __len__(self) -> int:
        return len(self.annotations)

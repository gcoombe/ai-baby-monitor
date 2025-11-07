# AI Baby Monitor - Developer Context

## Project Overview

AI-powered baby monitoring system for Raspberry Pi 5 (Mac/Linux compatible for testing). Uses computer vision and audio processing to detect sleep/wake states, crying, and sleeping positions.

**Repository**: https://github.com/gcoombe/ai-baby-monitor

## Architecture

### Module Structure

```
├── main.py                    # BabyMonitor orchestrator class
├── database/
│   └── db_manager.py         # SQLite: events & sleep_sessions tables
├── models/
│   ├── pose_estimator.py     # Abstract base using MoveNet
│   ├── top_view_estimator.py # Overhead camera pose detection
│   └── side_view_estimator.py # Side-view pose detection
├── monitors/
│   ├── video_monitor.py      # Motion detection, pose estimation
│   ├── audio_monitor.py      # Cry detection, sound analysis
│   ├── video_recorder.py     # Multi-mode recording (continuous/motion/event)
│   ├── video_annotator.py    # Centralized annotation logic (IMPORTANT)
│   └── recording_manager.py  # File management, cleanup
├── notifiers/
│   └── notification_manager.py # Multi-channel notifications
└── web/
    └── app.py                # Flask dashboard
```

### Threading Model

- **Main thread**: Keeps application alive, signal handling
- **Video monitor thread**: Frame processing, motion detection
- **Audio monitor thread**: Audio processing (optional)
- **Web server thread**: Flask app (daemon)
- **Cleanup thread**: Periodic recording cleanup (daemon)

All threads have graceful start/stop methods. Main orchestration in `BabyMonitor` class.

## Critical Design Patterns

### 1. Centralized Video Annotations (Recent Refactoring)

**⚠️ IMPORTANT**: All video annotation logic is in `VideoAnnotator` class.

- **Do NOT** add annotation code to `video_recorder.py` or `test_video.py`
- **Do** extend `VideoAnnotator.annotate_frame()` for new overlays
- Ensures consistency between live recording and test output

```python
# Correct way to annotate
from monitors.video_annotator import VideoAnnotator
annotator = VideoAnnotator()
frame = annotator.annotate_frame(
    frame, motion_level, contours, is_baby_awake,
    keypoints, position, position_confidence, pose_estimator
)
```

### 2. Dual Recording System

Supports simultaneous annotated + raw video recording:

**Config**:
```yaml
video_storage:
  save_annotated: true  # With overlays, motion contours
  save_raw: true        # Clean footage for later analysis
```

**File naming**: `recording_YYYYMMDD_HHMMSS_{annotated|raw}.mp4`

**API Change**: `video_recorder.get_current_recording_path()` now returns `dict`:
```python
paths = recorder.get_current_recording_path()
annotated_path = paths['annotated']  # str or None
raw_path = paths['raw']              # str or None
```

### 3. Camera View System

Camera perspective affects pose estimation logic:

- **`camera.view: "top"`** → Uses `TopViewBabyPoseEstimator`
  - Unsafe: face-down (prone) position
- **`camera.view: "side"`** → Uses `SideViewBabyPoseEstimator`
  - Unsafe: head too low, face not visible

Each view has its own detection heuristics.

### 4. Recording Modes

Three distinct modes in `video_storage.recording_mode`:
- **`continuous`**: Always recording in segments
- **`motion`**: Only when motion detected (saves storage)
- **`event`**: Only during wake/stir events

Mode affects when `VideoRecorder` writes frames.

## Key Classes & Responsibilities

### BabyMonitor (`main.py`)
- Orchestrates all components
- Manages lifecycle (start/stop)
- Handles signal interrupts
- Provides unified status API

### VideoMonitor (`monitors/video_monitor.py`)
- Motion detection using OpenCV background subtraction
- Integrates pose estimation (optional, requires TensorFlow)
- State machine: asleep → stirring → awake
- Confirmation thresholds prevent flapping
- Manages `VideoRecorder` instance

### VideoRecorder (`monitors/video_recorder.py`)
- Dual writer support (annotated + raw)
- Uses `VideoAnnotator` for overlays
- Segment-based recording with timestamps
- Pre-motion buffer (circular buffer)
- Falls back to mp4v if H.264 unavailable

### VideoAnnotator (`monitors/video_annotator.py`)
**Single source of truth** for all annotations:
- Motion contours (green)
- Pose keypoints (skeleton)
- Sleep state label
- Position detection
- Unsafe position warnings
- Timestamps

### RecordingManager (`monitors/recording_manager.py`)
- Lists recordings with type identification
- Auto-cleanup based on retention period
- Storage statistics
- Handles legacy filenames (backward compatible)

## State Management

### Sleep State Tracking

Confirmation-based state machine to prevent false transitions:

```
Initial → Motion detected → (30s activity) → AWAKE
AWAKE → No motion → (5min inactivity) → ASLEEP
```

- **Awake confirmation**: `sleep_tracking.awake_confirmation_time` (default 30s)
- **Sleep confirmation**: `sleep_tracking.sleep_confirmation_time` (default 300s)

Sleep sessions stored in database with start/end times, duration, stir count.

## Configuration System

### Main Config: `config.yaml`

Organized sections: `camera`, `video_storage`, `audio`, `detection`, `sleep_tracking`, `notifications`, `detect_unsafe_positions`, `database`, `web`, `logging`

### Environment Variables (optional)

Override via `.env`:
- `PUSHBULLET_API_KEY`
- `WEBHOOK_URL`

Loaded in `main.py` with `python-dotenv`.

## Development Guidelines

### Adding Features

**New notification channel**: 
- Extend `NotificationManager._send_notification()`

**New event type**: 
- Add to `notifications.events` in config
- Add database event logging
- Add to notification conditions

**New annotation type**: 
- Extend `VideoAnnotator.annotate_frame()`
- Update both `video_recorder.py` and `test_video.py` to pass new parameters

**New pose detection heuristic**: 
- Subclass `BabyPoseEstimator`
- Override `detect_position()` and/or `is_unsafe_position()`
- Add camera view option to config

### Testing Changes

Always test with `test_video.py` before live deployment:

```bash
python test_video.py video.mp4 --show-video --save-output test.mp4
```

This uses identical `VideoAnnotator` logic as live recording.

### Code Conventions

- **Logging**: Use module-level logger, appropriate levels
- **Threading**: Use `Event` for clean shutdown signals
- **Exceptions**: Catch and log, don't crash threads
- **Config**: Never hardcode thresholds, use `config.yaml`
- **Docstrings**: Required for classes and public methods
- **Formatting**:  Use black for code formatting

## Important Constants

### Detection Thresholds (config.yaml defaults)
- `motion_threshold`: 25 (lower = more sensitive)
- `motion_min_area`: 500 pixels²
- `awake_confidence_threshold`: 0.7
- `cry_threshold`: 0.6

### Timing
- Segment duration: 300s (5 min)
- Post-motion buffer: 10s
- Pre-motion buffer: 5s
- Cleanup interval: 6 hours

## Dependencies

Three requirements files:
- **`requirements.txt`**: Raspberry Pi core deps
- **`requirements-mac.txt`**: Mac-specific (PyAudio alternatives)
- **`requirements-ml.txt`**: Optional TensorFlow for pose estimation

Pose estimation is optional. System gracefully degrades if TensorFlow unavailable.

## Common Gotchas

1. **VideoAnnotator centralization**: Don't duplicate annotation logic elsewhere
2. **get_current_recording_path()** returns dict now, not string
3. **Camera view matters**: Top vs side affects pose detection
4. **TF_AVAILABLE flag**: Check before using pose estimator
5. **Confirmation times**: State changes aren't instant by design
6. **H.264 codec**: May not be available, code falls back to mp4v
7. **picamera2**: Raspberry Pi only, gracefully handled on other platforms

---

**Target Platform**: Raspberry Pi 5 (Pi 3B+/4 compatible, Mac/Linux for testing)
**Python Version**: 3.13

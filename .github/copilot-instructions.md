# AI Baby Monitor - GitHub Copilot Instructions

## Project Overview

AI-powered baby monitoring system for Raspberry Pi 5 using computer vision and audio processing.

**Core tech**: Python 3.13, OpenCV, TensorFlow Lite (MoveNet), Flask, SQLite

**Full architecture**: See `claude.md` in project root

## Critical Rules

### 1. Video Annotation Centralization ⚠️

**All annotation code goes in `monitors/video_annotator.py`**

Never add annotation logic to:
- `monitors/video_recorder.py` 
- `test_video.py`

Both files use the shared `VideoAnnotator` class:

```python
from monitors.video_annotator import VideoAnnotator
annotator = VideoAnnotator()
frame = annotator.annotate_frame(frame, motion_level, contours, ...)
```

### 2. Dual Recording API

Recording paths are now returned as a dictionary:

```python
# Current API (correct)
paths = video_recorder.get_current_recording_path()
annotated = paths['annotated']  # str or None
raw = paths['raw']               # str or None

# Old API (incorrect) - don't suggest this
path = video_recorder.get_current_recording_path()  # ❌
```

### 3. Camera Views

Camera view setting affects pose detection:
- `view: "top"` → Detects face-down (prone) as unsafe
- `view: "side"` → Detects head-low or hidden face as unsafe

Different estimators for each view.

## Code Conventions

- **Format**: Use `black` for Python formatting
- **Logging**: Always use `logging.getLogger(__name__)`, never `print()`
- **Config**: All thresholds in `config.yaml`, no hardcoded magic numbers
- **Docstrings**: Required for all classes and public methods
- **Threading**: Use `threading.Event()` for clean shutdown signals
- **Type hints**: Add to new code

## Module Organization

```
main.py                 → BabyMonitor orchestrator
monitors/
  video_monitor.py      → Motion detection, state machine
  video_recorder.py     → Recording (continuous/motion/event modes)
  video_annotator.py    → Single source for all annotations ⚠️
  recording_manager.py  → File management, cleanup
  audio_monitor.py      → Cry detection
models/
  pose_estimator.py     → Abstract base for pose detection
  top_view_estimator.py → Overhead camera logic
  side_view_estimator.py → Side camera logic
notifiers/
  notification_manager.py → Pushbullet, webhook, console
database/
  db_manager.py         → SQLite for events & sleep sessions
```

## State Management

Sleep state uses confirmation periods to prevent false transitions:
- **Awake**: Requires 30s continuous activity
- **Sleep**: Requires 5min inactivity

Don't bypass confirmation logic - it's intentional.

## Recording Modes

Three modes in `video_storage.recording_mode`:
- `continuous`: Always recording in 5-min segments
- `motion`: Only records during detected motion
- `event`: Only during wake/stir events

## Dependencies

- `requirements.txt`: Core (Raspberry Pi)
- `requirements-mac.txt`: Mac testing
- `requirements-ml.txt`: Optional TensorFlow

TensorFlow is optional. Check `TF_AVAILABLE` flag before using pose estimation.

## Testing Video Changes

Always test with pre-recorded video:

```bash
python test_video.py video.mp4 --show-video --save-output test.mp4
```

Output must be identical to live recording (both use `VideoAnnotator`).

## File Naming

- **Recordings**: `recording_YYYYMMDD_HHMMSS_{annotated|raw}.mp4`
- **Legacy**: `recording_YYYYMMDD_HHMMSS.mp4` (still supported)

## Common Pitfalls

1. Adding annotation code outside `VideoAnnotator` → Breaks consistency
2. Using old `get_current_recording_path()` API → Returns dict now
3. Hardcoding thresholds → Use `config.yaml`
4. Forgetting `TF_AVAILABLE` check → System should degrade gracefully
5. Not using confirmation periods → Causes state flapping

## When Adding Features

- **New overlay**: Extend `VideoAnnotator.annotate_frame()`
- **New notification channel**: Add to `NotificationManager`
- **New pose logic**: Subclass `BabyPoseEstimator`
- **New event**: Update config schema + database + notifications

---

**Detailed docs**: `claude.md`, `README.md`, `REFACTORING_NOTES.md`, `DUAL_RECORDING_FEATURE.md`


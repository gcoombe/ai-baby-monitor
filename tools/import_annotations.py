"""
Import annotations from external tools (CVAT, Label Studio, etc.)
"""

import csv
import json
import os
from typing import Dict, List
from annotation_schema import VideoAnnotation, StateAnnotation, CryAnnotation, PositionAnnotation, MotionAnnotation


def import_from_cvat_csv(csv_path: str, video_path: str, video_duration: float) -> VideoAnnotation:
    """
    Import annotations from CVAT CSV export.

    Expected CSV format (CVAT track export):
    frame,label,xtl,ytl,xbr,ybr,occluded,attributes

    Or for temporal annotations:
    frame_start,frame_end,label,attributes

    Args:
        csv_path: Path to CVAT CSV export
        video_path: Path to the video file
        video_duration: Duration of video in seconds

    Returns:
        VideoAnnotation object
    """
    annotation = VideoAnnotation(video_path=video_path, duration=video_duration)

    with open(csv_path, 'r') as f:
        reader = csv.DictReader(f)

        for row in reader:
            label = row.get('label', '').lower()

            # Parse frame numbers or timestamps
            if 'frame_start' in row and 'frame_end' in row:
                start_frame = int(row['frame_start'])
                end_frame = int(row['frame_end'])
                fps = float(row.get('fps', 30))  # default 30fps
                start = start_frame / fps
                end = end_frame / fps
            elif 'timestamp_start' in row and 'timestamp_end' in row:
                start = float(row['timestamp_start'])
                end = float(row['timestamp_end'])
            else:
                continue

            # Parse attributes if present
            attributes = {}
            if 'attributes' in row and row['attributes']:
                try:
                    attributes = json.loads(row['attributes'])
                except:
                    pass

            # Categorize annotation by label
            if label in ['asleep', 'stirring', 'awake']:
                annotation.states.append(StateAnnotation(
                    start=start,
                    end=end,
                    state=label,
                    confidence=attributes.get('confidence')
                ))

            elif label in ['crying', 'cry']:
                annotation.cries.append(CryAnnotation(
                    start=start,
                    end=end,
                    intensity=attributes.get('intensity')
                ))

            elif label in ['back', 'front', 'side_left', 'side_right', 'position']:
                position = attributes.get('position', label) if label == 'position' else label
                annotation.positions.append(PositionAnnotation(
                    start=start,
                    end=end,
                    position=position,
                    is_unsafe=attributes.get('unsafe', False),
                    notes=attributes.get('notes')
                ))

            elif label in ['motion', 'no_motion']:
                has_motion = label == 'motion'
                annotation.motions.append(MotionAnnotation(
                    start=start,
                    end=end,
                    has_motion=has_motion,
                    motion_level=attributes.get('level')
                ))

    return annotation


def import_from_label_studio(json_path: str, video_path: str, video_duration: float) -> VideoAnnotation:
    """
    Import annotations from Label Studio JSON export.

    Args:
        json_path: Path to Label Studio JSON export
        video_path: Path to the video file
        video_duration: Duration of video in seconds

    Returns:
        VideoAnnotation object
    """
    annotation = VideoAnnotation(video_path=video_path, duration=video_duration)

    with open(json_path, 'r') as f:
        data = json.load(f)

    # Label Studio exports as a list of tasks
    if isinstance(data, list) and len(data) > 0:
        task = data[0]  # Get first task
        annotations_list = task.get('annotations', [])

        if annotations_list:
            result = annotations_list[0].get('result', [])

            for item in result:
                value = item.get('value', {})
                labels = value.get('labels', [])

                if not labels:
                    continue

                label = labels[0].lower()
                start = value.get('start', 0)
                end = value.get('end', 0)

                # Similar categorization as CVAT
                if label in ['asleep', 'stirring', 'awake']:
                    annotation.states.append(StateAnnotation(
                        start=start,
                        end=end,
                        state=label
                    ))

                elif label in ['crying', 'cry']:
                    annotation.cries.append(CryAnnotation(
                        start=start,
                        end=end
                    ))

                elif label in ['back', 'front', 'side_left', 'side_right']:
                    annotation.positions.append(PositionAnnotation(
                        start=start,
                        end=end,
                        position=label
                    ))

    return annotation


def import_from_simple_json(json_path: str) -> VideoAnnotation:
    """
    Import from our simple JSON format.

    Example format:
    {
        "video": "path/to/video.mp4",
        "duration": 300.0,
        "annotations": [
            {"start": 0, "end": 120, "type": "state", "value": "asleep"},
            {"start": 120, "end": 150, "type": "state", "value": "stirring"},
            {"start": 140, "end": 160, "type": "crying"},
            {"start": 0, "end": 300, "type": "position", "value": "back"}
        ]
    }
    """
    with open(json_path, 'r') as f:
        data = json.load(f)

    video_path = data['video']
    duration = data['duration']
    annotation = VideoAnnotation(video_path=video_path, duration=duration)

    for item in data.get('annotations', []):
        start = item['start']
        end = item['end']
        ann_type = item['type']
        value = item.get('value')

        if ann_type == 'state':
            annotation.states.append(StateAnnotation(
                start=start, end=end, state=value
            ))
        elif ann_type == 'crying':
            annotation.cries.append(CryAnnotation(
                start=start, end=end
            ))
        elif ann_type == 'position':
            annotation.positions.append(PositionAnnotation(
                start=start, end=end, position=value
            ))
        elif ann_type == 'motion':
            annotation.motions.append(MotionAnnotation(
                start=start, end=end, has_motion=value
            ))

    return annotation


def create_annotation_template(video_path: str, duration: float, output_path: str):
    """
    Create a template JSON file for manual annotation.

    Args:
        video_path: Path to video file
        duration: Video duration in seconds
        output_path: Where to save the template
    """
    template = {
        "video": video_path,
        "duration": duration,
        "annotations": [
            {
                "start": 0,
                "end": 60,
                "type": "state",
                "value": "asleep",
                "notes": "Baby sleeping peacefully"
            },
            {
                "start": 60,
                "end": 90,
                "type": "state",
                "value": "stirring",
                "notes": "Baby starting to move"
            },
            {
                "start": 85,
                "end": 95,
                "type": "crying",
                "intensity": "low"
            },
            {
                "start": 90,
                "end": 120,
                "type": "state",
                "value": "awake"
            },
            {
                "start": 0,
                "end": 120,
                "type": "position",
                "value": "back"
            }
        ]
    }

    with open(output_path, 'w') as f:
        json.dump(template, f, indent=2)

    print(f"Template created at {output_path}")
    print("Edit this file to match your video, then convert to VideoAnnotation format")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Import annotations from external tools")
    parser.add_argument("input", help="Input annotation file (CSV or JSON)")
    parser.add_argument("video", help="Path to video file")
    parser.add_argument("--duration", type=float, required=True, help="Video duration in seconds")
    parser.add_argument("--format", choices=['cvat', 'labelstudio', 'simple'],
                       required=True, help="Input format")
    parser.add_argument("--output", help="Output JSON path (default: same as input with .json)")

    args = parser.parse_args()

    # Import based on format
    if args.format == 'cvat':
        annotation = import_from_cvat_csv(args.input, args.video, args.duration)
    elif args.format == 'labelstudio':
        annotation = import_from_label_studio(args.input, args.video, args.duration)
    elif args.format == 'simple':
        annotation = import_from_simple_json(args.input)
    else:
        print(f"Unknown format: {args.format}")
        exit(1)

    # Save to output
    output = args.output or os.path.splitext(args.input)[0] + "_imported.json"
    annotation.to_json(output)

    print(f"Imported annotation saved to {output}")
    print(f"States: {len(annotation.states)}, Cries: {len(annotation.cries)}, "
          f"Positions: {len(annotation.positions)}, Motions: {len(annotation.motions)}")

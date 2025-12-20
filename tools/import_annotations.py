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
            if label == 'state':
                # State is now a single label with a 'value' attribute
                state_value = attributes.get('value', attributes.get('state'))
                if state_value and state_value in ['asleep', 'stirring', 'awake']:
                    annotation.states.append(StateAnnotation(
                        start=start,
                        end=end,
                        state=state_value,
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


def import_from_datumaro(json_path: str, video_path: str, video_duration: float) -> VideoAnnotation:
    """
    Import annotations from Datumaro JSON export (CVAT's Datumaro 1.0 format).
    
    This is a simpler JSON format that CVAT can export.
    
    Args:
        json_path: Path to Datumaro JSON export
        video_path: Path to the video file
        video_duration: Duration of video in seconds
        
    Returns:
        VideoAnnotation object
    """
    annotation = VideoAnnotation(video_path=video_path, duration=video_duration)
    
    with open(json_path, 'r') as f:
        data = json.load(f)
    
    # Datumaro format has items (frames/videos) with annotations
    items = data.get('items', [])
    
    for item in items:
        annotations_list = item.get('annotations', [])
        
        for ann in annotations_list:
            # Get label and attributes
            label_id = ann.get('label_id')
            attributes = ann.get('attributes', {})
            
            # Get label name from categories
            categories = data.get('categories', {})
            label_categories = categories.get('label', {})
            labels = label_categories.get('labels', [])
            
            label = None
            if label_id is not None and label_id < len(labels):
                label = labels[label_id].get('name', '').lower()
            
            # For video annotations, we need frame info
            # Datumaro stores tracks, so we look for frame ranges
            frame = item.get('frame', 0)
            
            # Check if this is a track annotation with frame range
            points = ann.get('points', [])
            if 'frame' in ann:
                frame_start = ann['frame']
                frame_end = ann.get('frame_end', frame_start + 1)
            else:
                # Single frame annotation
                frame_start = frame
                frame_end = frame + 1
            
            # Convert frames to seconds (default 30fps)
            fps = item.get('fps', 30.0)
            start = frame_start / fps
            end = frame_end / fps
            
            # Parse based on label
            if label == 'state':
                state_value = attributes.get('value', attributes.get('state'))
                if state_value and state_value in ['asleep', 'stirring', 'awake']:
                    annotation.states.append(StateAnnotation(
                        start=start,
                        end=end,
                        state=state_value,
                        confidence=float(attributes.get('confidence')) if 'confidence' in attributes else None
                    ))
            
            elif label in ['crying', 'cry']:
                annotation.cries.append(CryAnnotation(
                    start=start,
                    end=end,
                    intensity=attributes.get('intensity')
                ))
            
            elif label == 'position':
                position_value = attributes.get('value')
                if position_value:
                    annotation.positions.append(PositionAnnotation(
                        start=start,
                        end=end,
                        position=position_value,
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

                # Get attributes from Label Studio
                attributes = value.get('attributes', {})

                # Similar categorization as CVAT
                if label == 'state':
                    # State is now a single label with a 'value' attribute
                    state_value = attributes.get('value', attributes.get('state'))
                    if state_value and state_value in ['asleep', 'stirring', 'awake']:
                        annotation.states.append(StateAnnotation(
                            start=start,
                            end=end,
                            state=state_value,
                            confidence=attributes.get('confidence')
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
            {"start": 0, "end": 120, "label": "state", "attributes": {"value": "asleep"}},
            {"start": 120, "end": 150, "label": "state", "attributes": {"value": "stirring"}},
            {"start": 140, "end": 160, "label": "crying", "attributes": {"intensity": "low"}},
            {"start": 0, "end": 300, "label": "position", "attributes": {"value": "back"}}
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
        label = item.get('label', item.get('type'))  # Support both 'label' and legacy 'type'
        attributes = item.get('attributes', {})
        
        # Legacy support: if 'value' is directly in item, treat it as an attribute
        if 'value' in item and 'value' not in attributes:
            attributes['value'] = item['value']

        if label == 'state':
            state_value = attributes.get('value')
            if state_value and state_value in ['asleep', 'stirring', 'awake']:
                annotation.states.append(StateAnnotation(
                    start=start,
                    end=end,
                    state=state_value,
                    confidence=attributes.get('confidence')
                ))
        elif label in ['crying', 'cry']:
            annotation.cries.append(CryAnnotation(
                start=start,
                end=end,
                intensity=attributes.get('intensity')
            ))
        elif label == 'position':
            position_value = attributes.get('value')
            if position_value:
                annotation.positions.append(PositionAnnotation(
                    start=start,
                    end=end,
                    position=position_value,
                    is_unsafe=attributes.get('unsafe', False),
                    notes=attributes.get('notes')
                ))
        elif label == 'motion':
            has_motion = attributes.get('value', attributes.get('has_motion'))
            if has_motion is not None:
                annotation.motions.append(MotionAnnotation(
                    start=start,
                    end=end,
                    has_motion=has_motion,
                    motion_level=attributes.get('level')
                ))

    return annotation


def create_annotation_template(video_path: str, duration: float, output_path: str):
    """
    Create a template JSON file for manual annotation.

    Args:
        video_path: Path to video file
        duration: Video duration in seconds
        output_path: Where to save the template
    
    Note: 
        For CVAT/Label Studio: Use 'state' as the label with attributes:
        - value: "asleep" | "stirring" | "awake"
        - confidence: 0.0-1.0 (optional)
    """
    template = {
        "video": video_path,
        "duration": duration,
        "annotations": [
            {
                "start": 0,
                "end": 60,
                "label": "state",
                "attributes": {
                    "value": "asleep",
                    "confidence": 1.0
                },
                "notes": "Baby sleeping peacefully"
            },
            {
                "start": 60,
                "end": 90,
                "label": "state",
                "attributes": {
                    "value": "stirring",
                    "confidence": 0.9
                },
                "notes": "Baby starting to move"
            },
            {
                "start": 85,
                "end": 95,
                "label": "crying",
                "attributes": {
                    "intensity": "low"
                }
            },
            {
                "start": 90,
                "end": 120,
                "label": "state",
                "attributes": {
                    "value": "awake",
                    "confidence": 1.0
                }
            },
            {
                "start": 0,
                "end": 120,
                "label": "position",
                "attributes": {
                    "value": "back"
                }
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
    parser.add_argument("--format", choices=['datumaro', 'cvat_csv', 'labelstudio', 'simple'],
                       help="Input format (auto-detects from file extension if not specified)")
    parser.add_argument("--output", help="Output JSON path (default: same as input with .json)")

    args = parser.parse_args()

    # Auto-detect format if not specified
    if not args.format:
        ext = os.path.splitext(args.input)[1].lower()
        if ext == '.json':
            # Try to detect which JSON format by looking at structure
            with open(args.input, 'r') as f:
                try:
                    data = json.load(f)
                    if 'categories' in data and 'items' in data:
                        args.format = 'datumaro'
                        print(f"Auto-detected format: datumaro (Datumaro 1.0)")
                    elif 'video' in data and 'annotations' in data:
                        args.format = 'simple'
                        print(f"Auto-detected format: simple")
                    else:
                        args.format = 'datumaro'
                        print(f"Auto-detected format: datumaro (default for JSON)")
                except:
                    args.format = 'simple'
                    print(f"Auto-detected format: simple (fallback)")
        elif ext == '.csv':
            args.format = 'cvat_csv'
            print(f"Auto-detected format: cvat_csv")
        else:
            print(f"Error: Could not auto-detect format from extension '{ext}'. Please specify --format")
            exit(1)

    # Import based on format
    if args.format == 'datumaro':
        annotation = import_from_datumaro(args.input, args.video, args.duration)
    elif args.format == 'cvat_csv':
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

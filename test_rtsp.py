#!/usr/bin/env python3
"""
Test RTSP camera connection and display live feed.

Usage:
    python test_rtsp.py rtsp://192.168.1.100:554/stream1
    python test_rtsp.py rtsp://username:password@192.168.1.100:554/live

Press 'q' to quit the video feed.
"""

import sys
import cv2
import argparse
import logging
from camera_sources import create_camera_source

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


def test_rtsp_stream(rtsp_url: str, resolution: tuple = (640, 480), fps: int = 15):
    """Test RTSP stream connection and display feed

    Args:
        rtsp_url: RTSP stream URL
        resolution: Target resolution as (width, height)
        fps: Target frames per second
    """
    logger.info(f"Testing RTSP connection: {rtsp_url}")
    logger.info(f"Target resolution: {resolution[0]}x{resolution[1]} @ {fps}fps")

    try:
        # Create camera configuration
        camera_config = {
            "device": rtsp_url,
            "resolution": list(resolution),
            "fps": fps,
        }

        # Create and configure camera
        camera = create_camera_source(camera_config)
        camera.configure(camera_config)
        camera.start()

        logger.info("Successfully connected to RTSP stream")
        logger.info("Press 'q' to quit")

        frame_count = 0
        while True:
            try:
                # Capture frame
                frame = camera.capture_array()

                # Convert RGB to BGR for OpenCV display
                frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)

                # Add frame info overlay
                info_text = f"Frame: {frame_count} | Resolution: {frame.shape[1]}x{frame.shape[0]}"
                cv2.putText(
                    frame_bgr,
                    info_text,
                    (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2,
                )

                # Display frame
                cv2.imshow("RTSP Test Feed", frame_bgr)

                frame_count += 1

                # Check for quit key
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    logger.info("Quit requested")
                    break

            except Exception as e:
                logger.error(f"Error capturing frame: {e}")
                break

    except Exception as e:
        logger.error(f"Failed to connect to RTSP stream: {e}")
        return False

    finally:
        # Clean up
        if "camera" in locals():
            camera.stop()
            camera.close()
        cv2.destroyAllWindows()

    logger.info(f"Test complete. Captured {frame_count} frames")
    return True


def main():
    parser = argparse.ArgumentParser(
        description="Test RTSP camera connection",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python test_rtsp.py rtsp://192.168.1.100:554/stream1
  python test_rtsp.py rtsp://admin:password@192.168.1.100:8554/live
  python test_rtsp.py rtsp://192.168.1.100:554/stream1 --resolution 1280 720 --fps 30
        """,
    )

    parser.add_argument("rtsp_url", help="RTSP stream URL")
    parser.add_argument(
        "--resolution",
        nargs=2,
        type=int,
        default=[640, 480],
        metavar=("WIDTH", "HEIGHT"),
        help="Target resolution (default: 640 480)",
    )
    parser.add_argument(
        "--fps", type=int, default=15, help="Target FPS (default: 15)"
    )

    args = parser.parse_args()

    # Validate RTSP URL
    if not args.rtsp_url.startswith("rtsp://"):
        logger.error("URL must start with rtsp://")
        sys.exit(1)

    # Run test
    success = test_rtsp_stream(
        args.rtsp_url, resolution=tuple(args.resolution), fps=args.fps
    )

    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()

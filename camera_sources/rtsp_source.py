"""RTSP camera source using OpenCV"""

import logging
import cv2
import numpy as np
from .base_camera import CameraSource

logger = logging.getLogger(__name__)


class RTSPCameraSource(CameraSource):
    """Camera source for RTSP streams (e.g., IP cameras, NAS feeds)

    Uses OpenCV's VideoCapture to connect to RTSP streams.
    Supports standard RTSP URLs like: rtsp://username:password@ip:port/stream
    """

    def __init__(self, rtsp_url: str):
        """Initialize RTSP camera source

        Args:
            rtsp_url: RTSP stream URL (e.g., rtsp://192.168.1.100:554/stream1)
        """
        self.rtsp_url = rtsp_url
        self.capture = None
        self.resolution = None
        self.fps = None
        logger.info(f"Initializing RTSP camera source: {rtsp_url}")

    def configure(self, config: dict) -> None:
        """Configure RTSP capture settings

        Args:
            config: Camera configuration with resolution and fps settings
        """
        self.resolution = tuple(config.get("resolution", [640, 480]))
        self.fps = config.get("fps", 15)

        # Create VideoCapture with RTSP URL
        self.capture = cv2.VideoCapture(self.rtsp_url)

        if not self.capture.isOpened():
            raise RuntimeError(f"Failed to open RTSP stream: {self.rtsp_url}")

        # Set buffer size to minimum to reduce latency
        self.capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        # Try to set FPS (may not work with all RTSP sources)
        self.capture.set(cv2.CAP_PROP_FPS, self.fps)

        # Try to set resolution (may not work with all RTSP sources)
        self.capture.set(cv2.CAP_PROP_FRAME_WIDTH, self.resolution[0])
        self.capture.set(cv2.CAP_PROP_FRAME_HEIGHT, self.resolution[1])

        # Log actual settings (may differ from requested)
        actual_width = int(self.capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        actual_height = int(self.capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        actual_fps = self.capture.get(cv2.CAP_PROP_FPS)

        logger.info(
            f"RTSP stream configured - Requested: {self.resolution[0]}x{self.resolution[1]}@{self.fps}fps, "
            f"Actual: {actual_width}x{actual_height}@{actual_fps}fps"
        )

        if (actual_width, actual_height) != self.resolution:
            logger.warning(
                f"RTSP stream resolution {actual_width}x{actual_height} differs from requested {self.resolution}. "
                "Frames will be resized."
            )

    def start(self) -> None:
        """Start RTSP capture (already started in configure)"""
        if self.capture is None or not self.capture.isOpened():
            raise RuntimeError("RTSP capture not configured or connection lost")
        logger.info("RTSP capture started")

    def capture_array(self) -> np.ndarray:
        """Capture a frame from RTSP stream

        Returns:
            numpy.ndarray: Frame in RGB888 format with shape (height, width, 3)

        Raises:
            RuntimeError: If frame capture fails
        """
        if self.capture is None:
            raise RuntimeError("RTSP capture not initialized")

        ret, frame = self.capture.read()

        if not ret or frame is None:
            raise RuntimeError("Failed to read frame from RTSP stream")

        # OpenCV returns BGR, convert to RGB
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Resize if needed to match configured resolution
        if frame.shape[1] != self.resolution[0] or frame.shape[0] != self.resolution[1]:
            frame = cv2.resize(frame, self.resolution)

        return frame

    def stop(self) -> None:
        """Stop RTSP capture"""
        if self.capture is not None:
            self.capture.release()
            logger.info("Stopped RTSP capture")

    def close(self) -> None:
        """Close RTSP capture resources"""
        self.stop()
        logger.info("Closed RTSP camera source")

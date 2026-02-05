"""Picamera2 camera source for Raspberry Pi"""

import logging
import numpy as np
from .base_camera import CameraSource

logger = logging.getLogger(__name__)

try:
    from picamera2 import Picamera2

    PICAMERA2_AVAILABLE = True
except ImportError:
    PICAMERA2_AVAILABLE = False
    logger.warning("Picamera2 not available - local camera support disabled")


class PiCameraSource(CameraSource):
    """Camera source using Raspberry Pi camera via Picamera2"""

    def __init__(self):
        """Initialize Picamera2 source"""
        if not PICAMERA2_AVAILABLE:
            raise RuntimeError(
                "Picamera2 is not available. Install it or use RTSP source instead."
            )

        self.camera = Picamera2()
        self.resolution = None

    def configure(self, config: dict) -> None:
        """Configure the Picamera2

        Args:
            config: Camera configuration with resolution and format settings
        """
        self.resolution = tuple(config.get("resolution", [640, 480]))

        camera_config = self.camera.create_preview_configuration(
            main={"size": self.resolution, "format": "RGB888"}
        )
        self.camera.configure(camera_config)
        logger.info(f"Configured Picamera2 with resolution {self.resolution}")

    def start(self) -> None:
        """Start Picamera2 capture"""
        self.camera.start()
        logger.info("Started Picamera2")

    def capture_array(self) -> np.ndarray:
        """Capture frame from Picamera2

        Returns:
            numpy.ndarray: Frame in RGB888 format
        """
        return self.camera.capture_array()

    def stop(self) -> None:
        """Stop Picamera2 capture"""
        try:
            self.camera.stop()
            logger.info("Stopped Picamera2")
        except Exception as e:
            logger.error(f"Error stopping Picamera2: {e}")

    def close(self) -> None:
        """Close Picamera2 resources"""
        try:
            self.camera.close()
            logger.info("Closed Picamera2")
        except Exception as e:
            logger.error(f"Error closing Picamera2: {e}")

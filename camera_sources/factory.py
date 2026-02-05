"""Factory for creating camera sources"""

import logging
from .base_camera import CameraSource
from .picamera_source import PiCameraSource, PICAMERA2_AVAILABLE
from .rtsp_source import RTSPCameraSource

logger = logging.getLogger(__name__)


def create_camera_source(camera_config: dict) -> CameraSource:
    """Create appropriate camera source based on configuration

    Determines camera type from the 'device' field:
    - If device starts with 'rtsp://' -> RTSPCameraSource
    - Otherwise (e.g., "local") -> PiCameraSource (Raspberry Pi camera)

    Args:
        camera_config: Camera configuration dictionary with 'device' field

    Returns:
        CameraSource: Configured camera source instance

    Raises:
        ValueError: If camera type cannot be determined or is unsupported
        RuntimeError: If required dependencies are missing
    """
    device = camera_config.get("device", "local")

    # Check if device is an RTSP URL
    if isinstance(device, str) and device.startswith("rtsp://"):
        logger.info(f"Creating RTSP camera source for: {device}")
        return RTSPCameraSource(device)
    else:
        # Default to Picamera2 for local camera
        if not PICAMERA2_AVAILABLE:
            raise RuntimeError(
                "Picamera2 is not available. To use local camera, install Picamera2. "
                "Alternatively, use an RTSP stream by setting camera.device to an rtsp:// URL."
            )
        logger.info("Creating Picamera2 camera source for local camera")
        return PiCameraSource()

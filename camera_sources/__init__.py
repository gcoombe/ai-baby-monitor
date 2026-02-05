"""Camera source abstractions for different camera types"""

from .base_camera import CameraSource
from .factory import create_camera_source

__all__ = ["CameraSource", "create_camera_source"]

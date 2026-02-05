"""Base camera source interface"""

from abc import ABC, abstractmethod
import numpy as np


class CameraSource(ABC):
    """Abstract base class for camera sources

    Provides a consistent interface for different camera types (Picamera2, RTSP, etc.)
    All implementations must return frames in RGB888 format as numpy arrays.
    """

    @abstractmethod
    def configure(self, config: dict) -> None:
        """Configure the camera with given settings

        Args:
            config: Camera configuration dictionary
        """
        pass

    @abstractmethod
    def start(self) -> None:
        """Start the camera capture"""
        pass

    @abstractmethod
    def capture_array(self) -> np.ndarray:
        """Capture a single frame from the camera

        Returns:
            numpy.ndarray: Frame in RGB888 format with shape (height, width, 3)
        """
        pass

    @abstractmethod
    def stop(self) -> None:
        """Stop the camera capture"""
        pass

    @abstractmethod
    def close(self) -> None:
        """Clean up camera resources"""
        pass

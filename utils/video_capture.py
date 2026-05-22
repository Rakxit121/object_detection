"""
video_capture.py — Video/Camera Input Abstraction

WHY abstract the video capture?
Whether we're reading from a webcam, a .mp4 file, or an RTSP network
stream, the code that uses frames shouldn't care about the source.
This is the "Open/Closed Principle" — open for extension (add new
sources), closed for modification (don't change detector code).

INDUSTRY PRACTICE:
Production systems abstract I/O layers. Your model shouldn't care
whether input comes from a file, camera, or cloud stream.
"""

import logging
import cv2
import numpy as np
from typing import Optional, Tuple

logger = logging.getLogger(__name__)


class VideoCapture:
    """
    A context-manager-friendly wrapper around cv2.VideoCapture.
    
    Handles:
    - Webcam input (source=0, 1, 2...)
    - Video file input (source="path/to/video.mp4")
    - RTSP/network stream input (source="rtsp://...")
    - Resolution setting
    - Graceful error handling and cleanup
    
    Usage:
        with VideoCapture(source=0) as cap:
            while cap.is_open():
                success, frame = cap.read()
    
    WHY use a context manager?
    It guarantees the camera is released when we're done — even if
    an exception occurs. Forgetting to release a camera is a very
    common bug that leaves the camera "stuck" and inaccessible.
    """

    def __init__(
        self,
        source: int | str = 0,
        width: int = 1280,
        height: int = 720,
    ) -> None:
        self.source = source
        self.width = width
        self.height = height
        self._cap: Optional[cv2.VideoCapture] = None

    def open(self) -> bool:
        """
        Open the video source. Returns True if successful.
        
        WHY cv2.CAP_DSHOW on Windows?
        DirectShow (CAP_DSHOW) is the Windows camera backend.
        Without it, OpenCV can take 3–5 seconds to open a webcam.
        On Linux/Mac, the default backend is fine.
        """
        import platform

        if isinstance(self.source, int):
            # Webcam — use platform-specific backend for speed
            if platform.system() == "Windows":
                self._cap = cv2.VideoCapture(self.source, cv2.CAP_DSHOW)
            else:
                self._cap = cv2.VideoCapture(self.source)
        else:
            # File or RTSP stream
            self._cap = cv2.VideoCapture(self.source)

        if not self._cap.isOpened():
            logger.error(f"Failed to open video source: {self.source}")
            return False

        # Set resolution (only meaningful for webcam, ignored for files)
        if isinstance(self.source, int):
            self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
            self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)

        actual_w = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        actual_h = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        logger.info(f"Video source opened: {self.source} | Resolution: {actual_w}x{actual_h}")

        return True

    def read(self) -> Tuple[bool, Optional[np.ndarray]]:
        """
        Read the next frame.
        
        Returns:
            (success: bool, frame: np.ndarray or None)
        
        IMPORTANT: Always check `success` before using the frame.
        At end of video file, success=False and frame=None.
        """
        if self._cap is None:
            return False, None
        success, frame = self._cap.read()
        return success, frame

    def is_open(self) -> bool:
        """Check if the video source is still open and readable."""
        return self._cap is not None and self._cap.isOpened()

    def get_fps(self) -> float:
        """Get the FPS metadata of the source (not processing FPS)."""
        if self._cap is None:
            return 0.0
        return self._cap.get(cv2.CAP_PROP_FPS)

    def get_resolution(self) -> Tuple[int, int]:
        """Returns (width, height) of the video source."""
        if self._cap is None:
            return (0, 0)
        w = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        return (w, h)

    def release(self) -> None:
        """Release the video source. Always call this when done."""
        if self._cap is not None:
            self._cap.release()
            self._cap = None
            logger.info("Video source released.")

    # Context manager support — lets us use `with VideoCapture(...) as cap:`
    def __enter__(self) -> "VideoCapture":
        self.open()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.release()

"""
threaded_capture.py — Non-Blocking Threaded Camera Input

THE PROBLEM this solves:
cv2.VideoCapture.read() is a BLOCKING call. This means your main
loop STOPS and WAITS for the camera to deliver the next frame.

If your camera delivers frames at 30 FPS (33ms each), and your
model takes 20ms to infer, your total loop time is:
  33ms (waiting for camera) + 20ms (inference) = 53ms → ~18 FPS

But you're wasting 33ms just WAITING. The CPU is idle.

THE SOLUTION: Read frames in a background thread.
The camera thread continuously grabs the latest frame.
The main thread grabs whatever the latest frame is — no waiting.

Result: Main loop time = max(camera_time, inference_time)
                       = max(33ms, 20ms) = 33ms → ~30 FPS

This is the PRODUCER-CONSUMER pattern — one of the most important
concurrency patterns in real-time systems engineering.

TRADEOFF:
- Pro: Eliminates camera blocking latency
- Con: You may skip frames (you get the latest, not every one)
- Con: Adds thread complexity and a shared resource (the frame)
- This is fine for real-time display; NOT fine for forensic recording
"""

import threading
import logging
from typing import Optional, Tuple

import cv2
import numpy as np

logger = logging.getLogger(__name__)


class ThreadedCapture:
    """
    A drop-in replacement for VideoCapture that reads frames
    in a background thread, eliminating blocking I/O in the main loop.
    
    Usage:
        cap = ThreadedCapture(source=0)
        cap.start()
        while True:
            success, frame = cap.read()
            # process frame...
        cap.stop()
    """

    def __init__(self, source: int | str = 0, width: int = 1280, height: int = 720) -> None:
        self.source = source
        self.width = width
        self.height = height

        self._cap: Optional[cv2.VideoCapture] = None
        self._frame: Optional[np.ndarray] = None
        self._success: bool = False

        # Threading primitives
        # Lock ensures only one thread reads/writes _frame at a time
        self._lock = threading.Lock()
        self._running = False
        self._thread: Optional[threading.Thread] = None

    def start(self) -> "ThreadedCapture":
        """Open the source and start the background reader thread."""
        import platform
        if isinstance(self.source, int) and platform.system() == "Windows":
            self._cap = cv2.VideoCapture(self.source, cv2.CAP_DSHOW)
        else:
            self._cap = cv2.VideoCapture(self.source)

        if not self._cap.isOpened():
            raise RuntimeError(f"Cannot open video source: {self.source}")

        if isinstance(self.source, int):
            self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
            self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)

        self._running = True
        # daemon=True means this thread dies automatically when main exits
        # Without this, your program would hang after pressing 'q'
        self._thread = threading.Thread(target=self._reader_loop, daemon=True)
        self._thread.start()
        logger.info(f"Threaded capture started: {self.source}")
        return self

    def _reader_loop(self) -> None:
        """
        Background thread: continuously reads the latest frame.
        
        WHY grab() instead of read()?
        cap.grab() captures the frame into an internal buffer but
        doesn't decode it. cap.retrieve() does the decode.
        
        Calling grab() in a tight loop keeps the buffer fresh.
        This is faster than read() (which grabs AND retrieves).
        We only retrieve when the main thread asks for a frame.
        
        INDUSTRY NOTE: This is how high-frequency camera SDKs work —
        separate acquire and decode phases.
        """
        while self._running:
            if self._cap and self._cap.isOpened():
                grabbed = self._cap.grab()
                if grabbed:
                    success, frame = self._cap.retrieve()
                    with self._lock:
                        self._success = success
                        self._frame = frame
                else:
                    with self._lock:
                        self._success = False

    def read(self) -> Tuple[bool, Optional[np.ndarray]]:
        """
        Return the most recent frame. Non-blocking.
        If no frame is available yet, returns (False, None).
        """
        with self._lock:
            if self._frame is None:
                return False, None
            # Return a copy to avoid the background thread overwriting
            # the frame while the main thread is processing it
            return self._success, self._frame.copy()

    def get_resolution(self) -> Tuple[int, int]:
        if self._cap is None:
            return (0, 0)
        return (
            int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        )

    def get_fps(self) -> float:
        return self._cap.get(cv2.CAP_PROP_FPS) if self._cap else 0.0

    def is_open(self) -> bool:
        return self._running and self._cap is not None and self._cap.isOpened()

    def stop(self) -> None:
        """Stop the background thread and release the camera."""
        self._running = False
        if self._thread:
            self._thread.join(timeout=2.0)
        if self._cap:
            self._cap.release()
        logger.info("Threaded capture stopped.")

    def __enter__(self) -> "ThreadedCapture":
        return self.start()

    def __exit__(self, *args) -> None:
        self.stop()

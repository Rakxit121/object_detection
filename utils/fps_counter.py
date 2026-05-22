"""
fps_counter.py — Frames Per Second Calculator

WHY this exists as its own module:
FPS calculation requires tracking time across frames. Putting this
logic in a dedicated class keeps main.py clean and makes FPS
calculation reusable across different parts of the system.

INDUSTRY NOTE:
A rolling average FPS is more stable than instantaneous FPS.
Instantaneous FPS can spike wildly frame-to-frame; rolling average
gives you the number that actually represents system performance.
"""

import time
from collections import deque


class FPSCounter:
    """
    Calculates frames per second using a rolling average.
    
    Rolling average means: instead of measuring just the last frame,
    we average over the last N frames. This smooths out spikes.
    
    Args:
        window_size: Number of recent frames to average over.
                     Larger = smoother but slower to react to changes.
                     Smaller = more responsive but noisier.
    """

    def __init__(self, window_size: int = 30) -> None:
        self._timestamps: deque = deque(maxlen=window_size)
        self._start_time: float = time.perf_counter()

    def tick(self) -> None:
        """
        Call this once per frame, after processing is complete.
        Records the timestamp of this frame.
        """
        self._timestamps.append(time.perf_counter())

    def get_fps(self) -> float:
        """
        Returns the rolling average FPS.
        
        HOW IT WORKS:
        If we have N timestamps over a total elapsed time T,
        then FPS = N / T.
        
        We look at the oldest and newest timestamps in our window
        to find T, then divide the window size by T.
        """
        if len(self._timestamps) < 2:
            return 0.0
        
        # Time elapsed between the oldest and newest timestamps in our window
        elapsed = self._timestamps[-1] - self._timestamps[0]
        
        if elapsed <= 0:
            return 0.0
        
        # Number of frames in that window / time elapsed = FPS
        return (len(self._timestamps) - 1) / elapsed

    def get_fps_string(self) -> str:
        """Returns a formatted string for display, e.g. 'FPS: 28.4'"""
        return f"FPS: {self.get_fps():.1f}"

    def reset(self) -> None:
        """Reset the counter. Useful when switching video sources."""
        self._timestamps.clear()
        self._start_time = time.perf_counter()

"""
optimiser.py — Runtime Performance Optimisation Strategies

This module provides drop-in optimisation wrappers that let you
tune the speed/accuracy tradeoff at runtime without touching the
core detector or main loop.

TECHNIQUES COVERED:
1. Frame Resizing        — process smaller frames, draw on original
2. Frame Skipping        — run inference every N frames
3. Resolution Downscale — persistent input size reduction
4. Adaptive Skipping     — auto-adjust based on actual FPS

WHY offer multiple strategies?
Different deployments have different constraints:
- Raspberry Pi: use aggressive downscaling + skipping
- Gaming laptop with GPU: use full resolution, no skipping
- Server: use skipping to reduce CPU cost
"""

import logging
import time
from typing import List, Optional, Tuple

import cv2
import numpy as np

logger = logging.getLogger(__name__)


class FrameSkipper:
    """
    Runs inference only every N frames.
    Between skipped frames, re-uses the previous detections.

    VISUAL EFFECT: Boxes appear to "stick" for N frames.
    This is acceptable for slow-moving scenes, not for fast motion.

    PERFORMANCE IMPACT:
    - Skip=2: ~2x throughput on CPU-bound systems
    - Skip=3: ~3x throughput, noticeable box lag on fast motion
    - Skip=1: no skipping (default)

    INDUSTRY USE: Common in IoT cameras, retail analytics, dashcams
    where objects don't move faster than a few pixels per frame.
    """

    def __init__(self, skip_frames: int = 2) -> None:
        self.skip_frames = max(1, skip_frames)
        self._frame_count = 0
        self._last_detections = []

    def should_run_inference(self) -> bool:
        """Returns True if this frame should go through the model."""
        self._frame_count += 1
        return (self._frame_count % self.skip_frames) == 0

    def update_detections(self, detections: list) -> None:
        self._last_detections = detections

    def get_last_detections(self) -> list:
        return self._last_detections


class ResolutionScaler:
    """
    Downscale frames before inference, then map detections back
    to the original resolution for drawing.

    WHY this works:
    YOLOv8 processes at 640x640 by default. If your webcam is
    1280x720, the model internally resizes anyway. By doing it
    ourselves at a smaller size (e.g. 416x416), we reduce the
    data the model processes, which speeds up inference.

    The detection boxes are returned in the scaled coordinate
    space — we scale them back up before drawing.

    PERFORMANCE IMPACT:
    - 640→416: ~1.5x speedup, minor accuracy loss
    - 640→320: ~2.5x speedup, moderate accuracy loss (misses small objects)

    BEGINNER MISTAKE: Scaling down then drawing on the scaled frame.
    Always draw on the ORIGINAL frame after scaling boxes back up.
    """

    def __init__(self, scale_factor: float = 0.75) -> None:
        if not (0.1 <= scale_factor <= 1.0):
            raise ValueError("scale_factor must be between 0.1 and 1.0")
        self.scale_factor = scale_factor
        logger.info(f"ResolutionScaler: scale_factor={scale_factor}")

    def downscale(self, frame: np.ndarray) -> np.ndarray:
        """Return a smaller version of the frame for inference."""
        h, w = frame.shape[:2]
        new_w = int(w * self.scale_factor)
        new_h = int(h * self.scale_factor)
        # INTER_LINEAR: fast, good quality for downscaling
        # INTER_AREA: slightly better quality but ~10% slower
        return cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

    def scale_boxes_up(self, detections: list) -> list:
        """
        Scale detection boxes back to original frame coordinates.

        Since we ran inference on a frame scaled by `scale_factor`,
        all pixel coordinates are smaller by that factor.
        We divide by scale_factor to restore original coordinates.
        """
        if self.scale_factor == 1.0:
            return detections

        from detector import Detection
        scaled = []
        inv = 1.0 / self.scale_factor
        for det in detections:
            x1, y1, x2, y2 = det.box
            scaled.append(
                Detection(
                    class_id=det.class_id,
                    class_name=det.class_name,
                    confidence=det.confidence,
                    box=(
                        int(x1 * inv),
                        int(y1 * inv),
                        int(x2 * inv),
                        int(y2 * inv),
                    ),
                )
            )
        return scaled


class AdaptiveFPSController:
    """
    Dynamically adjusts frame skip based on real measured FPS.

    Goal: maintain a target FPS (e.g. 25 FPS).
    If actual FPS < target, increase skip (reduce inference load).
    If actual FPS > target + margin, decrease skip (more quality).

    WHY this matters:
    A fixed skip setting assumes constant load. In practice, load
    varies (other processes, thermal throttling, scene complexity).
    Adaptive control maintains stable performance automatically.

    INDUSTRY EQUIVALENT: Quality-of-Service (QoS) controllers in
    video streaming (Netflix's ABR algorithm does something similar).
    """

    def __init__(self, target_fps: float = 25.0, window: int = 30) -> None:
        self.target_fps = target_fps
        self._timestamps: list = []
        self._window = window
        self._current_skip = 1
        self._max_skip = 5

    def tick(self) -> None:
        """Record this frame's timestamp."""
        now = time.perf_counter()
        self._timestamps.append(now)
        if len(self._timestamps) > self._window:
            self._timestamps.pop(0)

    def get_fps(self) -> float:
        if len(self._timestamps) < 2:
            return 0.0
        elapsed = self._timestamps[-1] - self._timestamps[0]
        return (len(self._timestamps) - 1) / elapsed if elapsed > 0 else 0.0

    def get_recommended_skip(self) -> int:
        """
        Returns current recommended frame skip value.
        Adjusts automatically every 30 frames.
        """
        if len(self._timestamps) < self._window:
            return self._current_skip

        fps = self.get_fps()

        if fps < self.target_fps * 0.85:
            # FPS too low — increase skip to reduce load
            self._current_skip = min(self._current_skip + 1, self._max_skip)
        elif fps > self.target_fps * 1.1 and self._current_skip > 1:
            # FPS comfortably above target — reduce skip for better quality
            self._current_skip -= 1

        return self._current_skip

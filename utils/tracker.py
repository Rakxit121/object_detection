"""
tracker.py — Lightweight Object Tracker (Centroid Tracking)

WHY tracking matters:
Detection tells you WHERE objects are per frame.
Tracking tells you WHICH object is WHICH across frames.

Without tracking:
  Frame 10: "There's a car somewhere"
  Frame 11: "There's a car somewhere" (is it the same car? different car?)

With tracking:
  Frame 10: "Car #3 is at position A"
  Frame 11: "Car #3 has moved to position B" — same identity maintained

INDUSTRY APPLICATIONS:
- Retail: "How long did person #7 spend near product X?"
- Traffic: "Count vehicles crossing this line"
- Sports: "Track player #9's movement heatmap"
- Security: "Alert if person #2 enters the restricted zone"

ALGORITHM CHOICE: Centroid Tracking
We use centroid (centre-point) matching — simplest robust tracker.

HOW IT WORKS:
1. Compute centroid (cx, cy) for each new detection
2. Compute distance from each new centroid to each tracked centroid
3. Match new detections to existing tracks (minimum distance = same object)
4. Assign new IDs to unmatched detections
5. Remove tracks that haven't been seen for N frames

ALTERNATIVES:
- DeepSORT: Uses appearance features (deep embedding) for better re-ID.
            Used in professional surveillance and sports analytics.
- ByteTrack: Uses ALL detections (even low-confidence ones) for matching.
             Currently state-of-the-art for pedestrian tracking.
- SORT: Kalman filter + Hungarian algorithm. Better motion prediction.

WHY not use DeepSORT here?
It requires an additional re-ID network, adding latency.
Centroid tracking is sufficient for demos, portfolios, and many
real-world cases with non-overlapping tracks.
"""

import logging
from collections import OrderedDict
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.spatial import distance as dist

logger = logging.getLogger(__name__)


class Track:
    """Represents one tracked object over time."""
    def __init__(self, track_id: int, centroid: Tuple[int, int], class_name: str) -> None:
        self.track_id = track_id
        self.centroid = centroid
        self.class_name = class_name
        self.disappeared = 0          # Frames since last matched detection
        self.history: List[Tuple[int, int]] = [centroid]  # Movement trail

    def update(self, centroid: Tuple[int, int]) -> None:
        self.centroid = centroid
        self.disappeared = 0
        self.history.append(centroid)
        # Keep only last 30 positions for trail drawing
        if len(self.history) > 30:
            self.history.pop(0)


class CentroidTracker:
    """
    Tracks objects across frames using centroid distance matching.

    Args:
        max_disappeared: Frames an object can vanish before its
                         track is deleted. Higher = more robust to
                         occlusion, but stale tracks linger longer.
        max_distance:    Maximum pixel distance between centroids
                         to be considered the same object.
                         Set based on typical object movement per frame.
    """

    def __init__(self, max_disappeared: int = 30, max_distance: int = 80) -> None:
        self.max_disappeared = max_disappeared
        self.max_distance = max_distance
        self._next_id = 0
        self.tracks: Dict[int, Track] = OrderedDict()

    def _get_centroid(self, box: Tuple[int, int, int, int]) -> Tuple[int, int]:
        x1, y1, x2, y2 = box
        return (int((x1 + x2) / 2), int((y1 + y2) / 2))

    def update(self, detections: list) -> Dict[int, Track]:
        """
        Update tracker with new detections from the current frame.

        Returns the current set of active tracks.

        MATCHING ALGORITHM:
        We use scipy's cdist (pairwise distance matrix) + greedy matching.
        For production, Hungarian algorithm (scipy.optimize.linear_sum_assignment)
        gives optimal matching but is slightly slower for small N.
        """
        # If no detections this frame
        if not detections:
            for track in self.tracks.values():
                track.disappeared += 1
            self._remove_stale_tracks()
            return self.tracks

        # Compute centroids for new detections
        new_centroids = [self._get_centroid(det.box) for det in detections]
        new_class_names = [det.class_name for det in detections]

        # If no existing tracks — register all as new
        if not self.tracks:
            for centroid, class_name in zip(new_centroids, new_class_names):
                self._register(centroid, class_name)
            return self.tracks

        # Build pairwise distance matrix: existing tracks vs new detections
        existing_centroids = np.array([t.centroid for t in self.tracks.values()])
        new_centroids_arr = np.array(new_centroids)
        distance_matrix = dist.cdist(existing_centroids, new_centroids_arr)

        # Greedy matching: for each existing track, find nearest new detection
        # Sort rows by minimum distance (most confident matches first)
        track_ids = list(self.tracks.keys())
        row_mins = distance_matrix.min(axis=1).argsort()
        used_cols = set()
        matched_rows = set()

        for row in row_mins:
            col = distance_matrix[row].argmin()
            if col in used_cols:
                # This detection already claimed — find next best
                sorted_cols = distance_matrix[row].argsort()
                col = next((c for c in sorted_cols if c not in used_cols), None)
                if col is None:
                    continue

            # Only match if within max distance threshold
            if distance_matrix[row, col] > self.max_distance:
                continue

            track_id = track_ids[row]
            self.tracks[track_id].update(new_centroids[col])
            used_cols.add(col)
            matched_rows.add(row)

        # Increment disappeared for unmatched existing tracks
        for row, track_id in enumerate(track_ids):
            if row not in matched_rows:
                self.tracks[track_id].disappeared += 1

        # Register new tracks for unmatched detections
        for col, (centroid, class_name) in enumerate(zip(new_centroids, new_class_names)):
            if col not in used_cols:
                self._register(centroid, class_name)

        self._remove_stale_tracks()
        return self.tracks

    def _register(self, centroid: Tuple[int, int], class_name: str) -> None:
        self.tracks[self._next_id] = Track(self._next_id, centroid, class_name)
        logger.debug(f"New track registered: ID={self._next_id} | class={class_name}")
        self._next_id += 1

    def _remove_stale_tracks(self) -> None:
        stale = [tid for tid, t in self.tracks.items()
                 if t.disappeared > self.max_disappeared]
        for tid in stale:
            logger.debug(f"Track removed: ID={tid}")
            del self.tracks[tid]

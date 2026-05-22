"""
drawing.py — Rendering Utilities for Detection Visualisation

WHY separate from detector.py?
The detector does the hard work: model inference, NMS, filtering.
The drawing module only cares about visuals: boxes, labels, FPS.
This separation means you can swap out the visual style without
touching the detection logic — and vice versa.

INDUSTRY PRACTICE:
In production systems, you often separate detection from rendering
entirely — the API returns JSON detections, a separate frontend
renders them. This module is the "frontend" of our system.
"""

import cv2
import numpy as np
from typing import List, Tuple


# A set of distinct colours for different classes.
# Using HSV space to generate perceptually distinct colours,
# then converting to BGR for OpenCV.
def generate_colour_palette(num_colours: int = 80) -> List[Tuple[int, int, int]]:
    """
    Generate visually distinct BGR colours for each class.
    
    WHY generate programmatically?
    With 80 COCO classes, hand-picking 80 distinct colours is tedious
    and error-prone. HSV colour space lets us distribute hues evenly.
    """
    palette = []
    for i in range(num_colours):
        hue = int(180 * i / num_colours)          # Spread hues across 0-180 (OpenCV HSV range)
        hsv_colour = np.array([[[hue, 220, 220]]], dtype=np.uint8)
        bgr_colour = cv2.cvtColor(hsv_colour, cv2.COLOR_HSV2BGR)[0][0]
        palette.append((int(bgr_colour[0]), int(bgr_colour[1]), int(bgr_colour[2])))
    return palette


# Pre-generate the palette once at module load — no need to recompute per frame
COLOUR_PALETTE = generate_colour_palette(80)


def draw_detection(
    frame: np.ndarray,
    box: Tuple[int, int, int, int],
    label: str,
    confidence: float,
    class_id: int,
    show_label: bool = True,
    show_confidence: bool = True,
    box_thickness: int = 2,
    font_scale: float = 0.6,
) -> np.ndarray:
    """
    Draw a single bounding box + label on a frame.
    
    Args:
        frame:           The OpenCV BGR frame (modified in-place)
        box:             (x1, y1, x2, y2) in pixel coordinates
        label:           Class name string, e.g. "car"
        confidence:      Detection score, e.g. 0.87
        class_id:        Integer class index (used to pick colour)
        show_label:      Whether to display the class name
        show_confidence: Whether to show the confidence score
        box_thickness:   Pixel width of the bounding box outline
        font_scale:      Size of the label text
    
    Returns:
        The frame with the detection drawn (same object, modified in-place)
    
    BEGINNER MISTAKE:
    Many beginners always use green boxes. Using class-specific colours
    makes it far easier to visually distinguish detections at a glance —
    especially when there are many overlapping objects.
    """
    x1, y1, x2, y2 = box
    colour = COLOUR_PALETTE[class_id % len(COLOUR_PALETTE)]

    # Draw the bounding box rectangle
    cv2.rectangle(frame, (x1, y1), (x2, y2), colour, box_thickness)

    if show_label or show_confidence:
        # Build the label string: "car: 87%" or just "car" depending on settings
        parts = []
        if show_label:
            parts.append(label)
        if show_confidence:
            parts.append(f"{confidence:.0%}")
        display_text = " ".join(parts)

        # Measure text size so we can draw a filled background rectangle
        # This makes labels readable over any background colour
        (text_w, text_h), baseline = cv2.getTextSize(
            display_text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1
        )

        # Position the label above the box, but clamp to frame edge
        label_y = max(y1 - 5, text_h + 5)

        # Draw filled rectangle behind text (for readability)
        cv2.rectangle(
            frame,
            (x1, label_y - text_h - baseline - 2),
            (x1 + text_w + 4, label_y + 2),
            colour,
            thickness=-1,  # -1 = filled
        )

        # Draw the text in white over the coloured background
        cv2.putText(
            frame,
            display_text,
            (x1 + 2, label_y - baseline),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (255, 255, 255),  # White text
            thickness=1,
            lineType=cv2.LINE_AA,  # Anti-aliased = smoother text
        )

    return frame


def draw_fps(
    frame: np.ndarray,
    fps: float,
    position: Tuple[int, int] = (10, 30),
    font_scale: float = 0.8,
    colour: Tuple[int, int, int] = (0, 255, 0),
) -> np.ndarray:
    """
    Overlay the FPS counter on the frame.
    
    WHY bottom-left default?
    Detections tend to cluster in the middle of the frame.
    Top-left corner is usually free and visible.
    """
    cv2.putText(
        frame,
        f"FPS: {fps:.1f}",
        position,
        cv2.FONT_HERSHEY_SIMPLEX,
        font_scale,
        colour,
        thickness=2,
        lineType=cv2.LINE_AA,
    )
    return frame


def draw_detection_count(
    frame: np.ndarray,
    count: int,
    position: Tuple[int, int] = (10, 65),
) -> np.ndarray:
    """Overlay the total number of detections on the frame."""
    cv2.putText(
        frame,
        f"Objects: {count}",
        position,
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 200, 255),  # Yellow-ish
        thickness=2,
        lineType=cv2.LINE_AA,
    )
    return frame

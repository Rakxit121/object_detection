"""
main_advanced.py — Feature-Complete Detection Loop

Extends main.py with:
- Threaded camera capture (eliminates blocking)
- Frame skipping (improves CPU throughput)
- Resolution scaling (reduces inference load)
- Object tracking (persistent IDs across frames)
- Track trail rendering (visualise motion history)
- Save output video
- Adaptive FPS control

Usage:
    python main_advanced.py
    python main_advanced.py --source video.mp4 --track --save
    python main_advanced.py --skip 2 --scale 0.75
"""

import argparse
import logging
import sys
import time
from pathlib import Path

import cv2
import yaml
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))

from detector import ObjectDetector
from utils.fps_counter import FPSCounter
from utils.threaded_capture import ThreadedCapture
from utils.drawing import draw_detection, draw_fps, draw_detection_count
from utils.optimiser import FrameSkipper, ResolutionScaler
from utils.tracker import CentroidTracker

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


def load_config(path: str = "config/config.yaml") -> dict:
    p = Path(path)
    if p.exists():
        with open(p) as f:
            return yaml.safe_load(f) or {}
    return {}


def parse_args(config: dict) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Advanced Object Detection System")
    inf = config.get("inference", {})
    vid = config.get("video", {})
    out = config.get("output", {})

    p.add_argument("--source", default=vid.get("source", 0))
    p.add_argument("--model", default=config.get("model", {}).get("name", "yolov8n.pt"))
    p.add_argument("--conf", type=float, default=inf.get("confidence_threshold", 0.5))
    p.add_argument("--skip", type=int, default=1,
                   help="Run inference every N frames. 1=every frame, 2=every other, etc.")
    p.add_argument("--scale", type=float, default=1.0,
                   help="Resolution scale for inference (0.5=half size). Default=1.0")
    p.add_argument("--track", action="store_true",
                   help="Enable centroid object tracking (persistent IDs)")
    p.add_argument("--trails", action="store_true",
                   help="Draw movement trails for tracked objects")
    p.add_argument("--save", action="store_true", default=out.get("save_video", False))
    p.add_argument("--output", default=out.get("output_path", "outputs/result.mp4"))
    p.add_argument("--no-display", action="store_true")
    args = p.parse_args()

    if isinstance(args.source, str) and args.source.isdigit():
        args.source = int(args.source)
    return args


def draw_track_id(frame: np.ndarray, centroid: tuple, track_id: int, class_name: str) -> None:
    """Draw a track ID label at the centroid of a tracked object."""
    cx, cy = centroid
    cv2.circle(frame, (cx, cy), 4, (0, 0, 255), -1)
    cv2.putText(
        frame,
        f"#{track_id} {class_name}",
        (cx + 6, cy - 6),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (0, 0, 255),
        1,
        cv2.LINE_AA,
    )


def draw_trails(frame: np.ndarray, tracks: dict) -> None:
    """
    Draw movement history trails for each tracked object.
    
    WHY trails?
    Trails make object motion direction and speed immediately visible.
    Used in sports analytics, traffic flow analysis, and security.
    The trail fades by drawing segments with decreasing opacity.
    """
    for track in tracks.values():
        history = track.history
        if len(history) < 2:
            continue
        for i in range(1, len(history)):
            alpha = i / len(history)  # 0.0 (old) → 1.0 (recent)
            thickness = max(1, int(alpha * 3))
            colour = (
                int(255 * (1 - alpha)),   # B fades
                int(200 * alpha),          # G increases
                50,
            )
            cv2.line(frame, history[i - 1], history[i], colour, thickness)


def run(config: dict, args: argparse.Namespace) -> None:
    # ── Initialise components ──────────────────────────────
    detector = ObjectDetector(
        model_name=args.model,
        confidence_threshold=args.conf,
        iou_threshold=config.get("inference", {}).get("iou_threshold", 0.45),
        device=config.get("inference", {}).get("device", "auto"),
        filter_classes=config.get("filter_classes", []),
    )

    skipper = FrameSkipper(skip_frames=args.skip)
    scaler = ResolutionScaler(scale_factor=args.scale) if args.scale < 1.0 else None
    tracker = CentroidTracker(max_disappeared=25, max_distance=80) if args.track else None
    fps_counter = FPSCounter(window_size=30)

    last_detections = []
    active_tracks = {}

    # ── Open threaded camera ───────────────────────────────
    vid_cfg = config.get("video", {})
    cap = ThreadedCapture(
        source=args.source,
        width=vid_cfg.get("width", 1280),
        height=vid_cfg.get("height", 720),
    ).start()

    # Wait for first frame
    for _ in range(30):
        ok, _ = cap.read()
        if ok:
            break
        time.sleep(0.05)

    resolution = cap.get_resolution()
    source_fps = cap.get_fps() or 25.0
    video_writer = None

    if args.save:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        video_writer = cv2.VideoWriter(args.output, fourcc, source_fps, resolution)
        logger.info(f"Saving to: {args.output}")

    # ── Controls legend ────────────────────────────────────
    logger.info("Controls: 'q'=quit | '+'=raise conf | '-'=lower conf | 't'=toggle tracking")

    try:
        while cap.is_open():
            ok, frame = cap.read()
            if not ok or frame is None:
                time.sleep(0.005)
                continue

            # ── Inference (with optional skip + scale) ─────
            if skipper.should_run_inference():
                inference_frame = scaler.downscale(frame) if scaler else frame
                detections = detector.detect(inference_frame)

                if scaler:
                    detections = scaler.scale_boxes_up(detections)

                last_detections = detections
                skipper.update_detections(detections)
            else:
                detections = skipper.get_last_detections()

            # ── Tracking ───────────────────────────────────
            if tracker:
                active_tracks = tracker.update(detections)

            # ── Rendering ─────────────────────────────────
            if args.trails and tracker:
                draw_trails(frame, active_tracks)

            for det in detections:
                draw_detection(
                    frame=frame,
                    box=det.box,
                    label=det.class_name,
                    confidence=det.confidence,
                    class_id=det.class_id,
                    show_label=config.get("display", {}).get("show_labels", True),
                    show_confidence=config.get("display", {}).get("show_confidence", True),
                )

            if tracker:
                for track in active_tracks.values():
                    draw_track_id(frame, track.centroid, track.track_id, track.class_name)

            fps_counter.tick()
            draw_fps(frame, fps_counter.get_fps())
            draw_detection_count(frame, len(detections))

            # ── Skip indicator ─────────────────────────────
            if args.skip > 1:
                cv2.putText(frame, f"Skip: {args.skip}", (10, 100),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (180, 180, 0), 1, cv2.LINE_AA)

            if video_writer:
                video_writer.write(frame)

            # ── Display ────────────────────────────────────
            if not args.no_display:
                cv2.imshow("Advanced Object Detection | q=quit", frame)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                elif key in (ord("+"), ord("=")):
                    detector.update_confidence_threshold(
                        min(0.95, detector.confidence_threshold + 0.05))
                elif key == ord("-"):
                    detector.update_confidence_threshold(
                        max(0.05, detector.confidence_threshold - 0.05))
                elif key == ord("t"):
                    args.track = not args.track
                    tracker = CentroidTracker() if args.track else None
                    logger.info(f"Tracking: {'ON' if args.track else 'OFF'}")

    finally:
        cap.stop()
        if video_writer:
            video_writer.release()
        cv2.destroyAllWindows()
        logger.info(f"Done. Final FPS: {fps_counter.get_fps():.1f}")


if __name__ == "__main__":
    config = load_config()
    args = parse_args(config)
    run(config, args)

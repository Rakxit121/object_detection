"""
main.py — Real-Time Object Detection System Entry Point

This is the orchestration layer. It:
1. Loads configuration
2. Initialises the detector and video capture
3. Runs the main processing loop
4. Handles keyboard input and graceful shutdown

WHY keep main.py thin?
main.py should be a conductor, not a performer. It coordinates
the components but doesn't implement detection or drawing logic.
This is called "separation of concerns" — one of the most
important principles in software engineering.

BEGINNER MISTAKE: Putting all code in main.py.
It works for a prototype but becomes impossible to maintain or test.

Usage:
    python main.py                       # Use settings from config.yaml
    python main.py --source 0            # Force webcam
    python main.py --source video.mp4    # Use a video file
    python main.py --model yolov8s.pt   # Use a different model
    python main.py --conf 0.6            # Higher confidence threshold
"""

import argparse
import logging
import sys
from pathlib import Path

import cv2
import yaml

# Add project root to Python path (makes imports clean regardless of cwd)
sys.path.insert(0, str(Path(__file__).parent))

from detector import ObjectDetector
from utils import FPSCounter, VideoCapture, draw_detection, draw_fps, draw_detection_count

# ─────────────────────────────────────────────────────────────
# LOGGING SETUP
# ─────────────────────────────────────────────────────────────
# WHY structured logging instead of print()?
# Logging gives you levels (DEBUG, INFO, WARNING, ERROR),
# timestamps, and the ability to route output to files.
# In production, you'd ship these logs to a service like Datadog.
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


def load_config(config_path: str = "config/config.yaml") -> dict:
    """Load and return the YAML configuration file."""
    path = Path(config_path)
    if not path.exists():
        logger.warning(f"Config file not found at {config_path}. Using defaults.")
        return {}
    with open(path, "r") as f:
        return yaml.safe_load(f)


def parse_args(config: dict) -> argparse.Namespace:
    """
    Parse command-line arguments, with config.yaml as defaults.
    
    WHY CLI args override config?
    Config is the baseline. CLI args let you experiment quickly
    without editing files. This pattern (config + CLI override)
    is standard in production ML systems (MLflow, Hydra, etc.).
    """
    parser = argparse.ArgumentParser(description="Real-Time Object Detection System")
    
    parser.add_argument(
        "--source",
        default=config.get("video", {}).get("source", 0),
        help="Video source: 0 for webcam, path for video file, RTSP URL for stream",
    )
    parser.add_argument(
        "--model",
        default=config.get("model", {}).get("name", "yolov8n.pt"),
        help="YOLO model: yolov8n.pt, yolov8s.pt, yolov8m.pt",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=config.get("inference", {}).get("confidence_threshold", 0.5),
        help="Confidence threshold (0.0 to 1.0)",
    )
    parser.add_argument(
        "--save",
        action="store_true",
        default=config.get("output", {}).get("save_video", False),
        help="Save output video to disk",
    )
    parser.add_argument(
        "--no-display",
        action="store_true",
        help="Run without showing a window (useful for servers)",
    )

    args = parser.parse_args()

    # If source is a digit string (e.g. "0"), convert to int for webcam
    if isinstance(args.source, str) and args.source.isdigit():
        args.source = int(args.source)

    return args


def setup_video_writer(
    output_path: str,
    resolution: tuple,
    fps: float,
    codec: str = "mp4v",
) -> cv2.VideoWriter:
    """
    Initialise a VideoWriter for saving output.
    
    WHY use VideoWriter vs screen recording?
    VideoWriter gives you programmatic control: you can annotate
    and save specific streams, embed metadata, or pipe to other
    processes. It's how production systems archive footage.
    """
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*codec)
    writer = cv2.VideoWriter(output_path, fourcc, fps or 20.0, resolution)
    if not writer.isOpened():
        logger.warning(f"Could not open VideoWriter at {output_path}")
    else:
        logger.info(f"Saving output to: {output_path}")
    return writer


def run(config: dict, args: argparse.Namespace) -> None:
    """
    Main detection loop.
    
    This function is the core event loop:
      read frame → detect → draw → display → repeat
    
    It handles:
    - Graceful start and shutdown
    - Keyboard controls
    - Optional video saving
    - FPS display
    """
    inference_cfg = config.get("inference", {})
    display_cfg = config.get("display", {})
    output_cfg = config.get("output", {})
    video_cfg = config.get("video", {})

    # ── Initialise detector ──────────────────────────────────
    logger.info(f"Loading model: {args.model}")
    detector = ObjectDetector(
        model_name=args.model,
        confidence_threshold=args.conf,
        iou_threshold=inference_cfg.get("iou_threshold", 0.45),
        device=inference_cfg.get("device", "auto"),
        filter_classes=config.get("filter_classes", []),
    )

    # ── Initialise video capture ─────────────────────────────
    fps_counter = FPSCounter(window_size=30)
    video_writer = None

    with VideoCapture(
        source=args.source,
        width=video_cfg.get("width", 1280),
        height=video_cfg.get("height", 720),
    ) as cap:

        if not cap.is_open():
            logger.error("Could not open video source. Exiting.")
            return

        resolution = cap.get_resolution()
        source_fps = cap.get_fps()

        # Setup video writer if saving
        if args.save:
            output_path = output_cfg.get("output_path", "outputs/result.mp4")
            codec = output_cfg.get("codec", "mp4v")
            video_writer = setup_video_writer(output_path, resolution, source_fps, codec)

        logger.info("Starting detection loop. Press 'q' to quit.")
        logger.info("Keyboard controls: 'q' = quit | '+' = raise conf | '-' = lower conf")

        # ── Main processing loop ─────────────────────────────
        while cap.is_open():
            success, frame = cap.read()

            if not success:
                logger.info("End of video stream.")
                break

            # ── Run detection ────────────────────────────────
            detections = detector.detect(frame)

            # ── Render detections onto frame ──────────────────
            for det in detections:
                draw_detection(
                    frame=frame,
                    box=det.box,
                    label=det.class_name,
                    confidence=det.confidence,
                    class_id=det.class_id,
                    show_label=display_cfg.get("show_labels", True),
                    show_confidence=display_cfg.get("show_confidence", True),
                    box_thickness=display_cfg.get("box_thickness", 2),
                    font_scale=display_cfg.get("font_scale", 0.6),
                )

            # ── Overlay FPS and count ─────────────────────────
            fps_counter.tick()
            if display_cfg.get("show_fps", True):
                draw_fps(frame, fps_counter.get_fps())

            draw_detection_count(frame, len(detections))

            # ── Save frame if configured ──────────────────────
            if video_writer is not None:
                video_writer.write(frame)

            # ── Display frame ─────────────────────────────────
            if not args.no_display:
                cv2.imshow("Real-Time Object Detection | press 'q' to quit", frame)

                # ── Keyboard controls ─────────────────────────
                key = cv2.waitKey(1) & 0xFF

                if key == ord("q"):
                    logger.info("Quit key pressed.")
                    break
                elif key == ord("+") or key == ord("="):
                    new_conf = min(0.95, detector.confidence_threshold + 0.05)
                    detector.update_confidence_threshold(new_conf)
                elif key == ord("-"):
                    new_conf = max(0.05, detector.confidence_threshold - 0.05)
                    detector.update_confidence_threshold(new_conf)

    # ── Cleanup ───────────────────────────────────────────────
    # WHY explicit cleanup?
    # OpenCV windows don't always close automatically.
    # VideoWriter must be explicitly released to flush the file buffer —
    # without this, saved videos may be corrupted or incomplete.
    if video_writer is not None:
        video_writer.release()
        logger.info("VideoWriter released.")

    cv2.destroyAllWindows()
    logger.info(f"Session ended. Average FPS: {fps_counter.get_fps():.1f}")


if __name__ == "__main__":
    config = load_config()
    args = parse_args(config)

    logger.info("=" * 55)
    logger.info("  Real-Time Object Detection System")
    logger.info(f"  Source : {args.source}")
    logger.info(f"  Model  : {args.model}")
    logger.info(f"  Conf   : {args.conf}")
    logger.info(f"  Save   : {args.save}")
    logger.info("=" * 55)

    run(config, args)

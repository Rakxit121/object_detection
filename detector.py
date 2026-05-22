"""
detector.py — Core Object Detection Engine

This is the heart of the system. It:
1. Loads the YOLO model onto the right device (GPU/CPU)
2. Runs inference on a single frame
3. Filters by confidence and class
4. Returns clean, structured detection results

WHY isolate this in its own class?
The detector is stateful (it holds the loaded model) and has one
clear job. This makes it independently testable and easy to swap
out — you could replace YOLOv8 with a custom model without touching
main.py, because the interface (detect method) stays the same.

ENGINEERING TERM: This is the "Strategy Pattern" — the detector
is a strategy for "how do we detect objects?" that can be swapped.
"""

import logging
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np
import torch

logger = logging.getLogger(__name__)


@dataclass
class Detection:
    """
    A single detected object in a frame.
    
    WHY use a dataclass instead of a raw dict?
    Dataclasses give you:
    - Type hints (better IDE support)
    - Attribute access instead of dict["key"]
    - Easy printing/debugging
    - Can be extended with methods if needed
    
    In production, you might use Pydantic instead for validation.
    """
    class_id: int           # Integer index into COCO class list
    class_name: str         # Human-readable name, e.g. "car"
    confidence: float       # Detection score 0.0–1.0
    box: tuple              # (x1, y1, x2, y2) in pixels


class ObjectDetector:
    """
    Wraps YOLOv8 for clean, production-style object detection.
    
    Responsibilities:
    - Load model from file or download from Ultralytics hub
    - Auto-select GPU/CPU device
    - Run inference and parse results
    - Filter by confidence threshold and class whitelist
    
    Args:
        model_name:           Model file path or name ('yolov8n.pt', etc.)
        confidence_threshold: Minimum confidence score (0.0–1.0)
        iou_threshold:        NMS IoU threshold (0.0–1.0)
        device:               'auto', 'cpu', 'cuda', or 'mps'
        filter_classes:       List of class names to keep (empty = all)
    """

    def __init__(
        self,
        model_name: str = "yolov8n.pt",
        confidence_threshold: float = 0.5,
        iou_threshold: float = 0.45,
        device: str = "auto",
        filter_classes: Optional[List[str]] = None,
    ) -> None:
        self.model_name = model_name
        self.confidence_threshold = confidence_threshold
        self.iou_threshold = iou_threshold
        self.filter_classes = [c.lower() for c in (filter_classes or [])]

        # Resolve the device
        self.device = self._resolve_device(device)
        logger.info(f"Using device: {self.device}")

        # Load the model
        self.model = self._load_model()

        # Class names lookup from the model
        # COCO has 80 classes: person, bicycle, car, ...
        self.class_names: dict = self.model.names
        logger.info(f"Model loaded: {model_name} | Classes: {len(self.class_names)}")

    def _resolve_device(self, device: str) -> str:
        """
        Determine the best available device.
        
        Priority: CUDA (NVIDIA GPU) > MPS (Apple Silicon) > CPU
        
        WHY check for MPS?
        Since PyTorch 1.12, Apple Silicon (M1/M2/M3) has Metal
        Performance Shaders (MPS) acceleration. It's 3–5x faster
        than CPU inference for models like YOLO.
        """
        if device != "auto":
            return device

        if torch.cuda.is_available():
            device_str = "cuda"
            gpu_name = torch.cuda.get_device_name(0)
            logger.info(f"CUDA GPU detected: {gpu_name}")
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            device_str = "mps"
            logger.info("Apple Silicon MPS detected")
        else:
            device_str = "cpu"
            logger.info("No GPU detected — running on CPU")

        return device_str

    def _load_model(self):
        """
        Load the YOLO model.
        
        HOW Ultralytics model loading works:
        - If the model file exists locally, it loads from disk
        - If not, it downloads from Ultralytics hub automatically
        - The model is moved to the target device
        
        First run will download ~6MB (nano) to ~50MB (medium).
        Subsequent runs use the cached download.
        """
        try:
            from ultralytics import YOLO
            model = YOLO(self.model_name)
            # Warm up the model with a dummy inference
            # WHY? First inference is always slower due to JIT compilation.
            # Warming up ensures the first real frame isn't unusually slow.
            logger.info("Warming up model...")
            dummy = np.zeros((640, 640, 3), dtype=np.uint8)
            model(dummy, device=self.device, verbose=False)
            logger.info("Model warmed up.")
            return model
        except ImportError:
            raise ImportError(
                "ultralytics package not found. Run: pip install ultralytics"
            )
        except Exception as e:
            raise RuntimeError(f"Failed to load model '{self.model_name}': {e}")

    def detect(self, frame: np.ndarray) -> List[Detection]:
        """
        Run object detection on a single frame.
        
        Args:
            frame: A BGR numpy array (standard OpenCV format)
        
        Returns:
            List of Detection objects, filtered and ready to render
        
        HOW the pipeline works:
        1. Frame fed to YOLO (handles resize + normalise internally)
        2. YOLO returns raw predictions
        3. Ultralytics applies NMS internally
        4. We parse results into our Detection dataclass
        5. We filter by confidence + class whitelist
        
        BEGINNER MISTAKE: Manually resizing frames before passing to YOLO.
        Ultralytics handles preprocessing internally — you just pass the
        raw frame and let it manage the rest.
        """
        try:
            results = self.model(
                frame,
                conf=self.confidence_threshold,
                iou=self.iou_threshold,
                device=self.device,
                verbose=False,  # Suppress per-frame terminal output
            )
        except Exception as e:
            logger.error(f"Inference error: {e}")
            return []

        detections: List[Detection] = []

        for result in results:
            boxes = result.boxes
            if boxes is None:
                continue

            for box in boxes:
                # Extract scalar values from tensors
                # .item() converts a 1-element tensor to a Python scalar
                class_id = int(box.cls.item())
                confidence = float(box.conf.item())
                class_name = self.class_names.get(class_id, "unknown").lower()

                # Apply class filter if configured
                if self.filter_classes and class_name not in self.filter_classes:
                    continue

                # Get bounding box in xyxy format (x1, y1, x2, y2)
                # and convert to integers for pixel coordinates
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                bbox = (int(x1), int(y1), int(x2), int(y2))

                detections.append(
                    Detection(
                        class_id=class_id,
                        class_name=class_name,
                        confidence=confidence,
                        box=bbox,
                    )
                )

        return detections

    def update_confidence_threshold(self, threshold: float) -> None:
        """Dynamically update the confidence threshold at runtime."""
        self.confidence_threshold = max(0.0, min(1.0, threshold))
        logger.info(f"Confidence threshold updated to: {self.confidence_threshold}")

    def get_class_names(self) -> List[str]:
        """Return list of all class names this model can detect."""
        return [self.class_names[i] for i in sorted(self.class_names.keys())]

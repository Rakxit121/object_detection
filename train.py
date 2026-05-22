"""
train.py — Custom YOLOv8 Model Training Pipeline

WHY train a custom model?
The pre-trained model detects 80 COCO classes (people, cars, cats...).
If you need to detect something NOT in COCO — a specific product,
a defect, a logo, a custom object — you must train your own model.

TRANSFER LEARNING (the key concept):
Instead of training from scratch (needs millions of images),
we start from a pre-trained YOLO model (already learned to detect
edges, shapes, textures) and fine-tune it on our custom classes.

Think of it like: the model already knows how to "see."
We're just teaching it what NEW things to look for.

DATASET REQUIREMENTS (rule of thumb):
- Minimum: ~100 images per class (expect mediocre results)
- Good:    ~500 images per class
- Great:  ~1000+ images per class with varied conditions
- Labels must cover: different angles, distances, lighting, backgrounds

ANNOTATION FORMAT — YOLO label files:
Each image gets a .txt file with the same name.
Each line = one object: class_id cx cy width height
All values normalised to [0, 1] relative to image dimensions.

Example (image 640x480, car at pixel box [100,50,300,200]):
  cx = (100+300)/2 / 640 = 0.3125
  cy = (50+200)/2 / 480 = 0.2604
  w  = (300-100) / 640 = 0.3125
  h  = (200-50) / 480 = 0.3125
  → label line: "2 0.3125 0.2604 0.3125 0.3125"

TOOLS FOR ANNOTATION:
- Roboflow (cloud, easiest, free tier) — recommended for beginners
- CVAT (open source, self-hosted)
- LabelImg (desktop, open source)
- Label Studio (open source, versatile)
"""

import logging
import sys
from pathlib import Path

logger = logging.getLogger(__name__)


# ── Dataset directory structure ────────────────────────────
"""
Expected layout (YOLO format):

custom_dataset/
├── data.yaml              ← Dataset config (classes, paths)
├── images/
│   ├── train/             ← Training images (80% of data)
│   │   ├── img001.jpg
│   │   └── ...
│   └── val/               ← Validation images (20% of data)
│       ├── img101.jpg
│       └── ...
└── labels/
    ├── train/             ← Label .txt files matching train images
    │   ├── img001.txt
    │   └── ...
    └── val/               ← Label .txt files matching val images
        ├── img101.txt
        └── ...
"""


def create_dataset_yaml(
    dataset_path: str,
    class_names: list,
    output_path: str = "custom_dataset/data.yaml",
) -> str:
    """
    Create the data.yaml file that YOLOv8 uses to find your dataset.
    
    This file tells the trainer:
    - Where to find train/val images
    - How many classes there are
    - What the class names are
    """
    import yaml

    dataset_path = Path(dataset_path).resolve()
    config = {
        "path": str(dataset_path),
        "train": "images/train",
        "val": "images/val",
        "nc": len(class_names),       # number of classes
        "names": class_names,
    }

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)

    with open(output, "w") as f:
        yaml.dump(config, f, default_flow_style=False, sort_keys=False)

    logger.info(f"Dataset YAML created: {output}")
    logger.info(f"Classes ({len(class_names)}): {class_names}")
    return str(output)


def train_custom_model(
    data_yaml: str,
    base_model: str = "yolov8n.pt",
    epochs: int = 50,
    batch_size: int = 16,
    image_size: int = 640,
    project_name: str = "custom_detector",
    run_name: str = "v1",
    device: str = "auto",
) -> None:
    """
    Fine-tune YOLOv8 on a custom dataset.

    Args:
        data_yaml:    Path to your data.yaml file
        base_model:   Starting checkpoint. Options:
                        yolov8n.pt  — nano (fastest training, least accurate)
                        yolov8s.pt  — small (good balance)
                        yolov8m.pt  — medium (better accuracy, slower)
                      Larger base = better feature extraction, but needs
                      more data and GPU memory to fine-tune effectively.
        epochs:       Number of full passes through training data.
                      More epochs = more learning (up to a point).
                      Watch for overfitting: val_loss starts rising
                      while train_loss keeps falling.
        batch_size:   Images per gradient update.
                      Larger = more stable gradients, needs more VRAM.
                      CPU training: use batch_size=4 or 8.
                      GPU (8GB VRAM): batch_size=16–32.
        image_size:   Training resolution. Must be multiple of 32.
                      640 = standard. 416 = faster. 1280 = more accurate.
        project_name: Output directory name (results saved here)
        run_name:     Sub-run name (timestamp or version label)
        device:       'auto', 'cpu', 'cuda', '0' (GPU index)

    KEY HYPERPARAMETERS (advanced):
    These are set by YOLO defaults. For custom tuning:
    - lr0=0.01        Initial learning rate
    - lrf=0.01        Final LR fraction (cosine decay)
    - momentum=0.937  SGD momentum
    - weight_decay=0.0005  Regularisation (prevents overfitting)
    - warmup_epochs=3.0   Gradual LR warmup at start
    - augment=True    Auto-augmentation (flip, scale, mosaic, etc.)
    
    DATA AUGMENTATION (built into YOLO training):
    YOLO applies these automatically during training:
    - Random horizontal flip
    - Random scale/translate/rotate
    - HSV colour jitter (hue, saturation, value)
    - Mosaic augmentation (4 images combined into 1)
    - MixUp (blend two images)
    This dramatically improves generalisation with small datasets.
    """
    try:
        from ultralytics import YOLO
    except ImportError:
        logger.error("Run: pip install ultralytics")
        return

    logger.info("=" * 60)
    logger.info("STARTING CUSTOM MODEL TRAINING")
    logger.info(f"  Base model : {base_model}")
    logger.info(f"  Dataset    : {data_yaml}")
    logger.info(f"  Epochs     : {epochs}")
    logger.info(f"  Batch size : {batch_size}")
    logger.info(f"  Image size : {image_size}")
    logger.info("=" * 60)

    model = YOLO(base_model)

    results = model.train(
        data=data_yaml,
        epochs=epochs,
        batch=batch_size,
        imgsz=image_size,
        project=project_name,
        name=run_name,
        device=device if device != "auto" else None,
        # Augmentation settings
        flipud=0.0,       # No vertical flip (usually unnatural)
        fliplr=0.5,       # 50% horizontal flip
        mosaic=1.0,       # Mosaic augmentation (very effective)
        mixup=0.1,        # Mild MixUp
        # Early stopping: stop if no improvement for 20 epochs
        patience=20,
        # Save best model checkpoint
        save=True,
        save_period=10,   # Also save every 10 epochs
        # Logging
        verbose=True,
        plots=True,       # Generate training curves
    )

    logger.info("Training complete!")
    logger.info(f"Best model saved at: {project_name}/{run_name}/weights/best.pt")
    return results


def evaluate_model(model_path: str, data_yaml: str) -> dict:
    """
    Evaluate a trained model and report key metrics.

    METRICS EXPLAINED:

    Precision: Of all the boxes we drew, what fraction were correct?
      Precision = True Positives / (True Positives + False Positives)
      High precision = few false alarms.
      
    Recall: Of all real objects, what fraction did we find?
      Recall = True Positives / (True Positives + False Negatives)
      High recall = few missed detections.
      
    F1 Score: Harmonic mean of precision and recall.
      F1 = 2 * (Precision * Recall) / (Precision + Recall)
      Use when you need balance between both.
      
    mAP50: Mean Average Precision at IoU threshold 0.50.
      AP = area under the Precision-Recall curve for ONE class.
      mAP = average AP across ALL classes.
      mAP50 is the main benchmark metric for object detection.
      
    mAP50-95: mAP averaged across IoU thresholds 0.50 to 0.95.
      Stricter — requires tighter box predictions.
      This is the COCO challenge official metric.

    TYPICAL BENCHMARKS (mAP50):
      <0.50 — Poor. More data or better training needed.
      0.50–0.70 — Fair. Usable for non-critical applications.
      0.70–0.85 — Good. Solid production quality.
      0.85–0.95 — Excellent. Strong real-world performance.
      >0.95 — Outstanding. Check for dataset leakage.
    """
    from ultralytics import YOLO

    logger.info(f"Evaluating: {model_path}")
    model = YOLO(model_path)
    metrics = model.val(data=data_yaml)

    logger.info("=" * 50)
    logger.info("EVALUATION RESULTS")
    logger.info(f"  mAP50      : {metrics.box.map50:.4f}")
    logger.info(f"  mAP50-95   : {metrics.box.map:.4f}")
    logger.info(f"  Precision  : {metrics.box.mp:.4f}")
    logger.info(f"  Recall     : {metrics.box.mr:.4f}")
    logger.info("=" * 50)

    return {
        "map50": metrics.box.map50,
        "map50_95": metrics.box.map,
        "precision": metrics.box.mp,
        "recall": metrics.box.mr,
    }


def export_model(model_path: str, export_format: str = "onnx") -> None:
    """
    Export trained model to a deployment format.

    FORMATS EXPLAINED:

    ONNX (Open Neural Network Exchange):
      - Universal format supported by most inference engines
      - 1.5–2x faster than PyTorch on CPU (via ONNX Runtime)
      - Supported by: ONNX Runtime, TensorRT, OpenVINO, CoreML
      - Best for: cross-platform deployment
      
    TensorRT:
      - NVIDIA-specific optimised format
      - 3–8x faster than PyTorch on NVIDIA GPUs
      - Applies layer fusion, quantisation, kernel auto-tuning
      - Best for: NVIDIA GPU production deployments
      - Requires: NVIDIA GPU + TensorRT library
      
    CoreML:
      - Apple-specific format for iPhone/Mac
      - Runs on Apple Neural Engine (very fast)
      - Best for: iOS/macOS apps
      
    TFLite:
      - TensorFlow Lite for mobile/embedded
      - Best for: Android apps, Raspberry Pi
    """
    from ultralytics import YOLO

    model = YOLO(model_path)
    export_path = model.export(format=export_format)
    logger.info(f"Model exported to {export_format}: {export_path}")


if __name__ == "__main__":
    # ── EXAMPLE: Full training workflow ───────────────────
    # Step 1: Create dataset YAML (edit class names to match YOUR classes)
    yaml_path = create_dataset_yaml(
        dataset_path="custom_dataset",
        class_names=["helmet", "no_helmet"],  # YOUR custom classes
    )

    # Step 2: Train
    train_custom_model(
        data_yaml=yaml_path,
        base_model="yolov8n.pt",
        epochs=50,
        batch_size=16,
    )

    # Step 3: Evaluate best checkpoint
    evaluate_model(
        model_path="custom_detector/v1/weights/best.pt",
        data_yaml=yaml_path,
    )

    # Step 4: Export for deployment
    export_model(
        model_path="custom_detector/v1/weights/best.pt",
        export_format="onnx",
    )

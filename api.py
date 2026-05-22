"""
api.py — REST API for Object Detection

WHY serve detection as an API?
Your webcam loop is a local application. An API makes detection
accessible to ANY client: web apps, mobile apps, other services.

PRODUCTION PATTERN:
Frontend (React/iOS/Android) → HTTP POST image → Detection API → JSON response

This is how companies like AWS Rekognition, Google Vision API,
and Azure Computer Vision work — you send an image, they send
back structured JSON detections.

Usage:
    pip install fastapi uvicorn python-multipart
    python api.py
    # Then POST to http://localhost:8000/detect

Example curl:
    curl -X POST "http://localhost:8000/detect" \
         -F "file=@image.jpg"

Example Python client:
    import requests
    with open("image.jpg", "rb") as f:
        response = requests.post("http://localhost:8000/detect",
                                 files={"file": f})
    print(response.json())
"""

import io
import logging
import sys
from pathlib import Path
from typing import List, Optional

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

logger = logging.getLogger(__name__)

# ── FastAPI imports (optional dependency) ──────────────────
try:
    from fastapi import FastAPI, File, HTTPException, UploadFile, Query
    from fastapi.responses import JSONResponse
    from pydantic import BaseModel
    import uvicorn
    from PIL import Image
    HAS_FASTAPI = True
except ImportError:
    HAS_FASTAPI = False


# ── Response schema ────────────────────────────────────────
# WHY Pydantic models?
# They auto-validate, auto-document (Swagger UI), and serialise to JSON.
# This is the industry standard for FastAPI response schemas.
class BoundingBox(BaseModel):
    x1: int
    y1: int
    x2: int
    y2: int


class DetectionResponse(BaseModel):
    class_id: int
    class_name: str
    confidence: float
    box: BoundingBox


class DetectResponse(BaseModel):
    detections: List[DetectionResponse]
    total_count: int
    model_name: str
    inference_time_ms: float


# ── App factory ────────────────────────────────────────────
def create_app(model_name: str = "yolov8n.pt", confidence: float = 0.5) -> "FastAPI":
    """
    Create and configure the FastAPI application.
    
    WHY a factory function instead of a global app?
    Factory functions let you parameterise the app (different models,
    different configs). Also makes testing easier — you can create
    fresh app instances per test without global state pollution.
    """
    if not HAS_FASTAPI:
        raise ImportError("Run: pip install fastapi uvicorn python-multipart pillow")

    from detector import ObjectDetector
    import time

    app = FastAPI(
        title="Real-Time Object Detection API",
        description="YOLOv8-powered object detection REST API",
        version="1.0.0",
    )

    # Load detector once at startup — NOT per request
    # WHY? Model loading takes 2–5 seconds. Loading per request = unusable.
    # This is called "model serving" — load once, serve many.
    detector = ObjectDetector(model_name=model_name, confidence_threshold=confidence)
    logger.info(f"API detector loaded: {model_name}")

    @app.get("/health")
    async def health():
        """
        Health check endpoint.
        WHY? Load balancers and Kubernetes use this to know if the
        service is alive. If this returns non-200, traffic is rerouted.
        """
        return {"status": "healthy", "model": model_name}

    @app.post("/detect", response_model=DetectResponse)
    async def detect(
        file: UploadFile = File(...),
        confidence: float = Query(default=0.5, ge=0.0, le=1.0),
    ):
        """
        Detect objects in an uploaded image.
        
        Args:
            file: Image file (JPEG, PNG, etc.)
            confidence: Override confidence threshold for this request
        
        Returns:
            JSON with list of detections, count, and timing info
        """
        # Validate content type
        if not file.content_type.startswith("image/"):
            raise HTTPException(status_code=400, detail="File must be an image")

        # Read uploaded bytes → PIL Image → NumPy array → OpenCV BGR
        # WHY this conversion chain?
        # FastAPI gives us bytes. PIL reads any image format reliably.
        # OpenCV expects BGR NumPy arrays for our detector.
        try:
            contents = await file.read()
            pil_image = Image.open(io.BytesIO(contents)).convert("RGB")
            frame = np.array(pil_image)[:, :, ::-1]  # RGB → BGR
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"Could not read image: {e}")

        # Override confidence if provided
        original_conf = detector.confidence_threshold
        detector.update_confidence_threshold(confidence)

        # Run inference and time it
        start = time.perf_counter()
        detections = detector.detect(frame)
        inference_ms = (time.perf_counter() - start) * 1000

        detector.update_confidence_threshold(original_conf)

        # Serialise to response schema
        response_detections = [
            DetectionResponse(
                class_id=d.class_id,
                class_name=d.class_name,
                confidence=round(d.confidence, 4),
                box=BoundingBox(x1=d.box[0], y1=d.box[1], x2=d.box[2], y2=d.box[3]),
            )
            for d in detections
        ]

        return DetectResponse(
            detections=response_detections,
            total_count=len(detections),
            model_name=model_name,
            inference_time_ms=round(inference_ms, 2),
        )

    @app.get("/classes")
    async def list_classes():
        """Return all class names the model can detect."""
        return {"classes": detector.get_class_names(), "total": len(detector.get_class_names())}

    return app


if __name__ == "__main__":
    if not HAS_FASTAPI:
        print("Install FastAPI: pip install fastapi uvicorn python-multipart pillow")
        sys.exit(1)

    app = create_app(model_name="yolov8n.pt", confidence=0.5)
    # reload=True for development; remove for production
    uvicorn.run(app, host="0.0.0.0", port=8000, log_level="info")

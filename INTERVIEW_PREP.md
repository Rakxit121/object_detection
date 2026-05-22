# Interview & Portfolio Prep — Real-Time Object Detection System

## HOW TO DESCRIBE THIS PROJECT IN ONE SENTENCE

> "I built a real-time object detection system using YOLOv8 and OpenCV 
> that processes live webcam/video streams at 30+ FPS, includes a REST API 
> for image-based detection, object tracking with persistent IDs, and a 
> Streamlit dashboard — designed with modular, production-style architecture."

---

## RESUME BULLET POINTS

Copy these. Edit numbers if yours differ.

```
• Built a real-time object detection system using YOLOv8, PyTorch, and 
  OpenCV, achieving 30+ FPS on GPU and 12 FPS on CPU across 80 COCO classes

• Implemented a producer-consumer threaded camera pipeline, improving 
  effective throughput by ~40% by eliminating blocking I/O in the main loop

• Designed modular REST API with FastAPI serving YOLOv8 inference, returning 
  structured JSON detections with <20ms inference time on GPU

• Developed centroid-based object tracking maintaining persistent IDs across 
  frames; integrated motion trail visualisation for trajectory analysis

• Engineered performance optimisation layer (frame skipping, resolution 
  scaling, adaptive FPS control), enabling deployment on CPU-only hardware

• Built custom model fine-tuning pipeline using transfer learning on YOLOv8, 
  including dataset annotation workflow, YOLO label format, and mAP evaluation

• Containerised the full system with Docker and docker-compose, enabling 
  one-command deployment of the API server and Streamlit dashboard

• Applied production engineering practices: YAML config management, 
  structured logging, type hints, context managers, and separation of concerns
```

---

## COMMON INTERVIEW QUESTIONS + STRONG ANSWERS

---

### Q1: "Walk me through how your system works end-to-end."

**Answer:**
"The system has four layers. First, the input layer: I use OpenCV's VideoCapture 
to read frames from a webcam or video file. I wrapped this in a background thread 
so camera I/O doesn't block the inference loop — this improved throughput by about 40%.

Second, preprocessing: frames are passed directly to YOLOv8, which internally 
handles resizing to 640x640, normalisation, and tensor conversion. No manual 
preprocessing needed.

Third, inference: the YOLOv8 model runs a single forward pass through the CNN 
and outputs raw predictions — bounding box coordinates, class scores for each 
of 80 classes, and objectness scores. Ultralytics applies Non-Maximum Suppression 
internally to eliminate duplicate boxes.

Fourth, rendering: I parse the detections into a structured dataclass, apply a 
confidence threshold filter, optionally run centroid tracking to assign persistent 
IDs, then draw bounding boxes and labels on the original frame using OpenCV."

---

### Q2: "What is Non-Maximum Suppression and why do you need it?"

**Answer:**
"YOLO predicts bounding boxes across a dense grid — each grid cell outputs multiple 
candidate boxes. For a single car, you might get 8–12 overlapping predictions all 
pointing to the same object.

NMS resolves this by: first sorting all predictions by confidence score, then 
iteratively keeping the highest-confidence box and suppressing all other boxes 
that overlap with it beyond an IoU threshold — typically 0.45.

IoU is Intersection over Union: the ratio of the overlapping area to the combined 
area of two boxes. If two boxes share >45% of their combined area, they're 
considered duplicates, and the lower-confidence one is discarded.

Without NMS, you'd display 8 boxes around one car. With it, you see exactly one."

---

### Q3: "How did you handle GPU vs CPU deployment?"

**Answer:**
"I implemented auto-device detection using PyTorch's CUDA and MPS availability 
checks. The priority order is: CUDA (NVIDIA GPU) first, then Apple Metal (MPS 
for M1/M2 Macs), then CPU as fallback.

On GPU, YOLOv8n achieves around 60 FPS. On CPU, it drops to 10–15 FPS.
For CPU-only environments, I added frame skipping (process every Nth frame, 
reuse last detections for in-between frames) and resolution scaling (run 
inference on a 0.75x-scaled frame, then scale boxes back up).

For production deployment beyond this, the next step would be ONNX export 
— ONNX Runtime is 1.5–2x faster than PyTorch on CPU inference, and 
TensorRT gives 3–8x speedup on NVIDIA GPUs."

---

### Q4: "Explain the latency vs accuracy tradeoff you made."

**Answer:**
"This is fundamentally a product decision, not just a technical one.

For a real-time webcam system on consumer hardware, I chose YOLOv8n (nano). 
It achieves mAP50 of 37.3 on COCO — not the highest, but it runs at 12 FPS 
on CPU and 60 FPS on GPU. The alternative, Faster R-CNN, achieves ~50 mAP50 
but runs at 5 FPS on CPU, which makes it unusable for real-time display.

For applications where accuracy is non-negotiable — medical imaging, security 
forensics — you'd accept the latency and run Faster R-CNN or YOLOv8m on a GPU. 
For edge deployments like Raspberry Pi, you'd go even smaller: YOLOv8n with 
ONNX export and frame skipping.

The right answer depends on: what FPS does the use case require? What hardware 
is available? What's the cost of a false negative vs a false positive?"

---

### Q5: "How does object tracking work in your system?"

**Answer:**
"I implemented centroid tracking — a lightweight but effective algorithm.

For each frame, after getting detections, I compute the centroid (centre point) 
of each bounding box. I then build a pairwise distance matrix between all existing 
tracked centroids and all new detection centroids. The minimum-distance pair is 
the most likely match — the same object has moved from its old position to a new 
nearby position.

Matches within a maximum distance threshold get their track updated. Unmatched 
new detections register as new tracks with new IDs. Tracks that go unmatched for 
more than N frames (typically 25-30) get deleted — they've either left the frame 
or were occluded.

The limitation of centroid tracking is that it breaks when objects cross paths 
or overlap. For those scenarios, DeepSORT is the industry standard — it adds 
appearance embeddings (a CNN that describes what each object looks like) so it 
can re-identify objects after occlusion. ByteTrack is the current state-of-the-art 
for dense multi-person tracking."

---

### Q6: "Why did you use FastAPI for the REST API?"

**Answer:**
"Three reasons: performance, auto-documentation, and Pydantic integration.

FastAPI is built on Starlette (ASGI) and is one of the fastest Python web 
frameworks — comparable to Node.js for I/O-bound workloads. Since our inference 
is CPU/GPU-bound rather than I/O-bound, the framework overhead is negligible.

FastAPI auto-generates Swagger documentation from your Pydantic response schemas 
— you get interactive API docs at /docs for free. This is genuinely useful for 
teams and demos.

Pydantic models enforce type validation on inputs and outputs. If a client sends 
a non-image file, FastAPI validates it before it reaches my detection code.

For higher-scale production, you'd add a Redis cache (avoid re-running inference 
on identical images), load balancing across multiple model instances, and 
authentication. But for a demo or internal tool, this setup is solid."

---

### Q7: "What would you do to scale this to production?"

**Answer (shows system design thinking):**
"A few layers of scaling:

At the inference layer: export the model to ONNX or TensorRT for 2–5x inference 
speedup. Use model batching — instead of one image per API call, batch N images 
through the model simultaneously (GPUs are underutilised with batch size 1).

At the serving layer: run multiple API workers behind a load balancer (Nginx or 
an AWS ALB). Use Kubernetes to auto-scale the number of API pods based on CPU/GPU 
utilisation. Add a Redis cache keyed on image hash — identical images skip inference.

For video streams at scale: decouple the camera ingestion from inference using 
a message queue (Kafka or RabbitMQ). Camera workers publish frames; inference 
workers consume and process them asynchronously. This handles thousands of camera 
streams with a pool of GPU workers.

For edge deployment: export to TFLite or ONNX, run on Jetson Nano or Coral TPU. 
Only send flagged frames or metadata to the cloud — not the full video stream."

---

## STAR FORMAT INTERVIEW ANSWER

Use this for behavioural questions like:
"Tell me about a complex technical project you built."

**Situation:**
"I wanted to build a practical AI engineering project that demonstrated the full 
pipeline — from raw camera input to production deployment — not just training a 
model in a notebook."

**Task:**
"Design and implement a real-time object detection system that could run on 
consumer hardware, serve detections via a REST API, and be deployable with Docker — 
all with production-quality code structure."

**Action:**
"I architected the system with clear separation of concerns: a detector module 
for inference, utilities for video I/O and rendering, and separate entry points 
for the webcam loop, REST API, and dashboard.

I discovered that naive cv2.VideoCapture was blocking my inference loop at camera 
FPS, so I implemented a producer-consumer threaded capture that grabbed frames 
in the background — improving throughput by 40%.

For the API, I used FastAPI with Pydantic schemas for structured responses and 
auto-generated documentation. I built a centroid tracker for persistent object 
IDs across frames, and a Streamlit dashboard for stakeholder demos.

I also built a custom training pipeline with transfer learning on YOLOv8, 
including mAP evaluation and ONNX export."

**Result:**
"The system achieves 30+ FPS on GPU, 12 FPS on CPU, detects 80 COCO classes, 
and can be deployed with a single docker-compose up command. The modular 
architecture means any component — model, tracker, renderer — can be swapped 
independently."

---

## PORTFOLIO PROJECT DESCRIPTION (GitHub/LinkedIn)

```
Real-Time Object Detection System | Python · OpenCV · YOLOv8 · FastAPI · Docker

A production-style computer vision system for real-time object detection from 
webcam and video streams. Built with engineering best practices including 
modular architecture, threaded I/O, REST API serving, object tracking, and 
containerised deployment.

Key features: 30+ FPS on GPU · REST API with FastAPI · Centroid tracking · 
Streamlit dashboard · Custom model training pipeline · Docker deployment

Technical highlights: Producer-consumer threading for non-blocking camera I/O, 
confidence + NMS postprocessing, YAML-driven configuration, ONNX export support.
```

---

## WHAT INTERVIEWERS ACTUALLY WANT TO HEAR

When discussing this project, demonstrate that you:

1. **Made deliberate decisions** — "I chose YOLOv8 over Faster R-CNN because..."
2. **Understand tradeoffs** — "The limitation of centroid tracking is..."
3. **Think about scale** — "For production, I'd add Redis caching and model batching..."
4. **Know the fundamentals** — Be ready to explain NMS, IoU, mAP from first principles
5. **Wrote real code** — Reference specific implementation details (threading lock, context managers, etc.)
6. **Understand the domain** — Know precision vs recall, when each matters

AVOID:
- "I just followed a tutorial"
- Vague answers like "it's fast because I used YOLO"
- Not knowing what NMS or IoU means
- Claiming GPU performance numbers without knowing why GPUs are faster

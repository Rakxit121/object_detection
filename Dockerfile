# ─────────────────────────────────────────────────────────────────
# Dockerfile — Object Detection System
# ─────────────────────────────────────────────────────────────────
#
# WHY Docker?
# "It works on my machine" is the classic deployment failure.
# Docker packages your code + dependencies + OS libraries into
# a single container image that runs identically everywhere:
# your laptop, a teammate's machine, AWS, GCP, Azure, edge devices.
#
# HOW IT WORKS:
# 1. Start from a base image (Python pre-installed)
# 2. Install system dependencies (libGL for OpenCV)
# 3. Install Python packages
# 4. Copy your code in
# 5. Set the entrypoint
#
# MULTI-STAGE BUILD NOTE:
# For production, you'd use a multi-stage build to keep the final
# image small. Here we use a single stage for clarity.
#
# GPU VARIANT:
# Replace FROM line with: FROM nvidia/cuda:12.0-runtime-ubuntu22.04
# Then add: ENV NVIDIA_VISIBLE_DEVICES=all
# Run with: docker run --gpus all ...

FROM python:3.11-slim

# ── System dependencies ────────────────────────────────────────
# libGL.so.1     : Required by OpenCV for image display
# libglib2.0-0   : Required by OpenCV threading
# libsm6, libxext6, libxrender-dev : X11 display libraries
RUN apt-get update && apt-get install -y \
    libgl1-mesa-glx \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    wget \
    && rm -rf /var/lib/apt/lists/*
# rm -rf cleans package cache — keeps image smaller

# ── Working directory ──────────────────────────────────────────
WORKDIR /app

# ── Install Python dependencies ────────────────────────────────
# Copy requirements FIRST (before code).
# WHY? Docker caches layers. If code changes but requirements don't,
# Docker reuses the cached pip install layer → much faster rebuilds.
# This is called "layer ordering optimisation" — a real production trick.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# ── Copy application code ──────────────────────────────────────
COPY . .

# ── Create output directory ────────────────────────────────────
RUN mkdir -p outputs models

# ── Environment variables ──────────────────────────────────────
# Prevents Python from writing .pyc files (unnecessary in containers)
ENV PYTHONDONTWRITEBYTECODE=1
# Ensures print/logging appears immediately (not buffered)
ENV PYTHONUNBUFFERED=1

# ── Health check ───────────────────────────────────────────────
# Docker/K8s can monitor container health via this command
HEALTHCHECK --interval=30s --timeout=10s --start-period=60s \
    CMD python -c "from detector import ObjectDetector; print('ok')" || exit 1

# ── Default command ────────────────────────────────────────────
# For API serving (most common Docker deployment):
CMD ["python", "api.py"]

# For webcam detection (needs --device /dev/video0 at runtime):
# CMD ["python", "main.py", "--no-display"]

# ─────────────────────────────────────────────────────────────────
# BUILD & RUN COMMANDS:
#
# Build the image:
#   docker build -t object-detection:latest .
#
# Run the API server:
#   docker run -p 8000:8000 object-detection:latest
#
# Run with webcam access:
#   docker run --device /dev/video0 object-detection:latest \
#     python main.py --no-display
#
# Run with GPU (requires nvidia-container-toolkit):
#   docker run --gpus all -p 8000:8000 object-detection:latest
#
# Save output to host machine:
#   docker run -v $(pwd)/outputs:/app/outputs object-detection:latest \
#     python main.py --source /path/to/video.mp4 --save --no-display
# ─────────────────────────────────────────────────────────────────

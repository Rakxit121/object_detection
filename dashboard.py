"""
dashboard.py — Streamlit Web Dashboard

WHY Streamlit?
Streamlit turns Python scripts into interactive web UIs with almost
no frontend code. For ML engineers, this is the fastest way to
demo a model to stakeholders who aren't running terminals.

Industry context:
- Internal tools teams use Streamlit for rapid demo prototypes
- Data science teams use it for model monitoring dashboards
- You'd replace Streamlit with React/Vue for a polished product

Usage:
    pip install streamlit
    streamlit run dashboard.py
    # Opens http://localhost:8501 in your browser

ARCHITECTURE NOTE:
Streamlit reruns the entire script on every interaction.
This means we must cache expensive operations (model loading)
using @st.cache_resource — otherwise the model reloads on
every slider adjustment, which takes 5+ seconds each time.
"""

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))

try:
    import streamlit as st
    from PIL import Image
    import cv2
    HAS_STREAMLIT = True
except ImportError:
    HAS_STREAMLIT = False
    print("Install: pip install streamlit pillow")


if HAS_STREAMLIT:
    # ── Page config ────────────────────────────────────────
    st.set_page_config(
        page_title="Object Detection Dashboard",
        page_icon="🎯",
        layout="wide",
    )

    st.title("🎯 Real-Time Object Detection Dashboard")
    st.markdown("Powered by **YOLOv8** + **Streamlit**")

    # ── Sidebar controls ───────────────────────────────────
    st.sidebar.header("⚙️ Settings")

    model_choice = st.sidebar.selectbox(
        "Model",
        ["yolov8n.pt", "yolov8s.pt", "yolov8m.pt"],
        help="Nano=fastest, Small=balanced, Medium=most accurate",
    )

    confidence = st.sidebar.slider(
        "Confidence Threshold",
        min_value=0.1,
        max_value=0.95,
        value=0.5,
        step=0.05,
        help="Minimum confidence score to show a detection",
    )

    iou_threshold = st.sidebar.slider(
        "NMS IoU Threshold",
        min_value=0.1,
        max_value=0.9,
        value=0.45,
        step=0.05,
        help="Higher = more overlapping boxes kept",
    )

    # ── Model loader (cached) ──────────────────────────────
    # @st.cache_resource caches objects that should persist across reruns
    # Perfect for ML models — load once, keep in memory
    @st.cache_resource
    def load_detector(model_name: str, conf: float, iou: float):
        from detector import ObjectDetector
        return ObjectDetector(
            model_name=model_name,
            confidence_threshold=conf,
            iou_threshold=iou,
        )

    detector = load_detector(model_choice, confidence, iou_threshold)
    # Update thresholds without reloading model
    detector.update_confidence_threshold(confidence)

    # ── Tabs: Image upload vs Webcam ───────────────────────
    tab1, tab2 = st.tabs(["📷 Image Upload", "📊 Detection Stats"])

    with tab1:
        st.subheader("Upload an image to detect objects")
        uploaded = st.file_uploader(
            "Choose an image",
            type=["jpg", "jpeg", "png", "bmp", "webp"],
        )

        if uploaded:
            col1, col2 = st.columns(2)

            # Read image
            pil_img = Image.open(uploaded).convert("RGB")
            original_arr = np.array(pil_img)
            bgr_frame = original_arr[:, :, ::-1]  # RGB → BGR

            with col1:
                st.markdown("**Original**")
                st.image(pil_img, use_column_width=True)

            # Run detection
            with st.spinner("Running detection..."):
                start = time.perf_counter()
                detections = detector.detect(bgr_frame)
                elapsed_ms = (time.perf_counter() - start) * 1000

            # Draw detections on a copy
            from utils.drawing import draw_detection
            result_frame = bgr_frame.copy()
            for det in detections:
                draw_detection(
                    frame=result_frame,
                    box=det.box,
                    label=det.class_name,
                    confidence=det.confidence,
                    class_id=det.class_id,
                )

            # Convert back to RGB for Streamlit display
            result_rgb = result_frame[:, :, ::-1]

            with col2:
                st.markdown("**Detected**")
                st.image(result_rgb, use_column_width=True)

            # ── Metrics row ────────────────────────────────
            m1, m2, m3 = st.columns(3)
            m1.metric("Objects Detected", len(detections))
            m2.metric("Inference Time", f"{elapsed_ms:.1f} ms")
            m3.metric("Model", model_choice)

            # ── Detection table ────────────────────────────
            if detections:
                st.subheader("Detection Details")
                import pandas as pd
                rows = [
                    {
                        "Class": d.class_name,
                        "Confidence": f"{d.confidence:.1%}",
                        "x1": d.box[0],
                        "y1": d.box[1],
                        "x2": d.box[2],
                        "y2": d.box[3],
                    }
                    for d in detections
                ]
                st.dataframe(pd.DataFrame(rows), use_container_width=True)

                # ── Class frequency bar chart ──────────────
                from collections import Counter
                import pandas as pd
                counts = Counter(d.class_name for d in detections)
                df_counts = pd.DataFrame(
                    counts.items(), columns=["Class", "Count"]
                ).sort_values("Count", ascending=False)
                st.bar_chart(df_counts.set_index("Class"))
            else:
                st.info("No objects detected above the confidence threshold.")

    with tab2:
        st.subheader("Model Information")

        class_names = detector.get_class_names()
        st.metric("Total Detectable Classes", len(class_names))

        col1, col2 = st.columns(2)
        with col1:
            st.markdown("**All COCO Classes (first 40)**")
            for name in class_names[:40]:
                st.markdown(f"• {name}")
        with col2:
            st.markdown("**All COCO Classes (last 40)**")
            for name in class_names[40:]:
                st.markdown(f"• {name}")

        st.divider()
        st.markdown("""
        ### Performance Tips
        - **yolov8n** — fastest, ~6ms GPU, ~80ms CPU. Best for real-time.
        - **yolov8s** — balanced, ~12ms GPU, ~150ms CPU.
        - **yolov8m** — most accurate, ~25ms GPU, ~300ms CPU.
        - Lower confidence threshold → more detections (including false positives)
        - Higher IoU threshold → more overlapping boxes kept
        """)

else:
    print("Streamlit not installed. Run: pip install streamlit")


import streamlit as st
import cv2
import numpy as np
import os
import csv
import io
import tempfile
import platform
import time
from collections import Counter
from datetime import datetime, timedelta

from detector import Detector
from utils.fps import FPSCounter
from utils.counter import ObjectCounter


# ==================================================
# 1. CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="VisionTrack AI",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded"
)

MODEL_PATH = "models/yolov8n.pt"
DISPLAY_WIDTH = 900

os.makedirs("input", exist_ok=True)
os.makedirs("output", exist_ok=True)


# ==================================================
# 2. SESSION STATE
# ==================================================

DEFAULTS = {
    "page": "Overview",
    "confidence": 0.45,
    "image_size": 640,
    "show_confidence": True,
    "show_track_ids": True,
    "compact_table": False,
    "history": [],
    "live_records": [],
    "live_running": False,
    "last_result": None,
    "last_image": None,
    "last_image_records": [],
    "last_video": None,
    "last_video_records": [],
    "last_video_stats": {},
    "settings_saved": False
}

for key, value in DEFAULTS.items():
    if key not in st.session_state:
        st.session_state[key] = value


# ==================================================
# 3. CUSTOM STYLING
# ==================================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background: #f6f8fc;
    color: #172033;
}

.block-container {
    padding-top: 1.5rem;
    padding-bottom: 2rem;
    max-width: 1500px;
}

[data-testid="stSidebar"] {
    background: #ffffff;
    border-right: 1px solid #e8edf5;
}

[data-testid="stSidebar"] * {
    color: #253047;
}

h1, h2, h3 {
    color: #172033;
    font-weight: 700;
}

p, label, .stCaption {
    color: #64748b;
}

[data-testid="stMetric"] {
    background: #ffffff;
    border: 1px solid #e7ecf4;
    border-radius: 14px;
    padding: 18px;
    box-shadow: 0 2px 8px rgba(20, 35, 60, 0.03);
}

[data-testid="stMetricLabel"] {
    color: #64748b;
}

[data-testid="stMetricValue"] {
    color: #172033;
}

.stButton > button,
.stDownloadButton > button {
    border-radius: 9px;
    font-weight: 600;
    min-height: 42px;
}

.stButton > button[kind="primary"] {
    background: #2563eb;
    border-color: #2563eb;
}

[data-testid="stFileUploader"] {
    background: #ffffff;
    border: 1px dashed #b8c6dc;
    border-radius: 12px;
    padding: 12px;
}

div[data-testid="stDataFrame"] {
    border: 1px solid #e7ecf4;
    border-radius: 10px;
}

.vt-brand {
    font-size: 23px;
    font-weight: 800;
    color: #172033;
    letter-spacing: -0.7px;
}

.vt-subtitle {
    color: #718096;
    font-size: 13px;
    margin-top: -5px;
}

.vt-eyebrow {
    color: #2563eb;
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 1px;
    text-transform: uppercase;
}

.vt-card {
    background: white;
    border: 1px solid #e7ecf4;
    border-radius: 14px;
    padding: 18px;
}

.vt-muted {
    color: #718096;
    font-size: 13px;
}

hr {
    border-color: #e8edf5;
}
</style>
""", unsafe_allow_html=True)


# ==================================================
# 4. LOAD YOLO MODEL
# ==================================================

@st.cache_resource
def load_detector():
    return Detector(MODEL_PATH)


try:
    detector = load_detector()
    MODEL_READY = True
except Exception as error:
    detector = None
    MODEL_READY = False
    MODEL_ERROR = str(error)


# ==================================================
# 5. GENERAL HELPERS
# ==================================================

def now_string():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def resize_frame(frame, max_width=DISPLAY_WIDTH):
    height, width = frame.shape[:2]

    if width > max_width:
        scale = max_width / width
        frame = cv2.resize(
            frame,
            (int(width * scale), int(height * scale))
        )

    return frame


def run_detection(frame):
    return detector.track(
        frame,
        conf=st.session_state.confidence,
        imgsz=int(st.session_state.image_size)
    )


def get_detection_records(result, frame_number=1):
    records = []

    if result.boxes is None or len(result.boxes) == 0:
        return records

    boxes = result.boxes
    coordinates = boxes.xyxy.cpu().numpy()
    class_ids = boxes.cls.cpu().numpy().astype(int)
    confidences = boxes.conf.cpu().numpy()

    track_ids = None
    if boxes.id is not None:
        track_ids = boxes.id.cpu().numpy().astype(int)

    timestamp = now_string()

    for index, coords in enumerate(coordinates):
        x1, y1, x2, y2 = coords
        class_id = int(class_ids[index])

        track_id = None
        if track_ids is not None:
            track_id = int(track_ids[index])

        records.append({
            "timestamp": timestamp,
            "frame": int(frame_number),
            "track_id": track_id,
            "class_id": class_id,
            "class_name": detector.class_names[class_id],
            "confidence": round(float(confidences[index]), 4),
            "x1": round(float(x1), 2),
            "y1": round(float(y1), 2),
            "x2": round(float(x2), 2),
            "y2": round(float(y2), 2)
        })

    return records


def get_class_counts(records):
    counts = Counter()
    for record in records:
        counts[record["class_name"]] += 1
    return dict(counts)


def get_unique_track_count(records):
    return len({
        record["track_id"]
        for record in records
        if record.get("track_id") is not None
    })


def create_csv_download(records):
    if not records:
        return b""

    output = io.StringIO()
    writer = csv.DictWriter(
        output,
        fieldnames=list(records[0].keys())
    )
    writer.writeheader()
    writer.writerows(records)

    return output.getvalue().encode("utf-8")


def add_history(input_type, filename, records, duration=0, fps=0):
    entry = {
        "id": f"{time.time_ns()}",
        "timestamp": now_string(),
        "type": input_type,
        "filename": filename,
        "detections": len(records),
        "unique_objects": get_unique_track_count(records),
        "classes": len(get_class_counts(records)),
        "duration": round(float(duration), 2),
        "fps": round(float(fps), 2),
        "status": "Completed",
        "records": records
    }

    st.session_state.history.insert(0, entry)


def save_uploaded_video(uploaded_file):
    extension = os.path.splitext(uploaded_file.name)[1] or ".mp4"

    temp_file = tempfile.NamedTemporaryFile(
        delete=False,
        suffix=extension,
        dir="input"
    )

    temp_file.write(uploaded_file.getvalue())
    temp_file.close()

    return temp_file.name


def get_runtime_info():
    try:
        import torch
        device = "CUDA" if torch.cuda.is_available() else "CPU"
        if platform.system() == "Darwin":
            device = "Apple Silicon / CPU" if not torch.backends.mps.is_available() else "Apple Silicon / MPS"
    except Exception:
        device = platform.system()

    return {
        "python": platform.python_version(),
        "streamlit": st.__version__,
        "device": device,
        "model": "YOLOv8n",
        "tracker": "ByteTrack"
    }


def records_to_dataframe(records):
    import pandas as pd
    if not records:
        return pd.DataFrame()
    return pd.DataFrame(records)


def show_class_chart(records):
    counts = get_class_counts(records)

    if counts:
        st.bar_chart(counts)
    else:
        st.info("No detections available to display.")


def show_records_table(records):
    if not records:
        st.info("No detection records available.")
        return

    display_records = records

    if st.session_state.compact_table:
        display_records = [
            {
                "timestamp": r["timestamp"],
                "frame": r["frame"],
                "track_id": r["track_id"],
                "class_name": r["class_name"],
                "confidence": r["confidence"]
            }
            for r in records
        ]

    st.dataframe(
        display_records,
        use_container_width=True,
        hide_index=True
    )


def page_heading(title, subtitle):
    st.markdown(f'<div class="vt-eyebrow">VISIONTRACK AI</div>', unsafe_allow_html=True)
    st.title(title)
    st.markdown(
        f'<p class="vt-subtitle">{subtitle}</p>',
        unsafe_allow_html=True
    )


# ==================================================
# 6. SIDEBAR NAVIGATION
# ==================================================

with st.sidebar:
    st.markdown(
        '<div class="vt-brand">🎯 VisionTrack AI</div>'
        '<div class="vt-subtitle">See More. Track Smarter.</div>',
        unsafe_allow_html=True
    )

    st.divider()

    st.caption("WORKSPACE")

    pages = [
        "Overview",
        "Image Detection",
        "Video Tracking",
        "Live Detection",
        "Analytics",
        "Detection History",
        "Settings"
    ]

    selected_page = st.radio(
        "Navigation",
        pages,
        label_visibility="collapsed",
        key="page"
    )

    st.divider()

    st.caption("AI ENGINE")

    if MODEL_READY:
        st.success("YOLOv8n · Online")
        st.caption("Tracker: ByteTrack")
    else:
        st.error("Model unavailable")
        st.caption(MODEL_ERROR)

    st.divider()

    st.caption("DETECTION PREFERENCES")

    st.session_state.confidence = st.slider(
        "Confidence threshold",
        min_value=0.10,
        max_value=1.00,
        value=float(st.session_state.confidence),
        step=0.05
    )

    st.session_state.image_size = st.selectbox(
        "Inference image size",
        [384, 640, 960, 1280],
        index=[384, 640, 960, 1280].index(
            st.session_state.image_size
        ) if st.session_state.image_size in [384, 640, 960, 1280] else 1
    )

    st.divider()
    st.caption("Local workspace · No account required")


# ==================================================
# 7. MODEL AVAILABILITY CHECK
# ==================================================

if not MODEL_READY:
    st.error(
        "The YOLO model could not be loaded. "
        "Check that models/yolov8n.pt exists and your environment is active."
    )
    st.stop()


# ==================================================
# STAGE 2 CONTINUES BELOW
# Add the remaining page implementations here.
# ==================================================

# ==================================================
# 8. OVERVIEW DASHBOARD
# ==================================================

if selected_page == "Overview":

    page_heading(
        "Overview Dashboard",
        "Monitor your object detection and tracking workspace."
    )

    history = st.session_state.history

    total_detections = sum(item["detections"] for item in history)
    total_runs = len(history)
    total_unique = sum(item["unique_objects"] for item in history)

    all_records = []
    for item in history:
        all_records.extend(item["records"])

    classes = get_class_counts(all_records)

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Detections", f"{total_detections:,}")
    col2.metric("Processing Runs", f"{total_runs:,}")
    col3.metric("Unique Tracked Objects", f"{total_unique:,}")
    col4.metric("Object Classes", len(classes))

    st.divider()

    st.subheader("Quick Actions")

    a, b, c = st.columns(3)

    with a:
        st.markdown("### 🖼️ Image Detection")
        st.caption("Detect and classify objects in images.")
        if st.button("Open Image Detection", use_container_width=True):
            st.session_state.page = "Image Detection"
            st.rerun()

    with b:
        st.markdown("### 🎞️ Video Tracking")
        st.caption("Track objects across video frames.")
        if st.button("Open Video Tracking", use_container_width=True):
            st.session_state.page = "Video Tracking"
            st.rerun()

    with c:
        st.markdown("### 📷 Live Detection")
        st.caption("Run object detection using your camera.")
        if st.button("Open Live Detection", use_container_width=True):
            st.session_state.page = "Live Detection"
            st.rerun()

    st.divider()

    left, right = st.columns(2)

    with left:
        st.subheader("Detected Object Classes")
        if classes:
            st.bar_chart(classes)
        else:
            st.info("Class statistics will appear after your first detection.")

    with right:
        st.subheader("Recent Activity")

        if history:
            for item in history[:5]:
                st.markdown(
                    f"**{item['filename']}**  \n"
                    f"{item['type']} · {item['timestamp']}  \n"
                    f"{item['detections']} detections · {item['status']}"
                )
                st.divider()
        else:
            st.info("No detection activity yet.")


# ==================================================
# 9. IMAGE DETECTION
# ==================================================

elif selected_page == "Image Detection":

    page_heading(
        "Image Detection",
        "Upload an image and detect objects using YOLOv8n."
    )

    uploaded_image = st.file_uploader(
        "Upload an image",
        type=["jpg", "jpeg", "png"],
        key="image_upload"
    )

    if uploaded_image:

        file_bytes = np.frombuffer(
            uploaded_image.getvalue(),
            dtype=np.uint8
        )

        frame = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

        if frame is None:
            st.error("Unable to read this image.")
        else:

            st.caption(
                f"{uploaded_image.name} · "
                f"{frame.shape[1]} × {frame.shape[0]} pixels"
            )

            original_col, result_col = st.columns(2)

            with original_col:
                st.subheader("Original Image")
                st.image(
                    cv2.cvtColor(frame, cv2.COLOR_BGR2RGB),
                    use_container_width=True
                )

            with result_col:
                st.subheader("Detection Result")

                if st.button(
                    "Run Detection",
                    type="primary",
                    use_container_width=True
                ):

                    start_time = time.time()

                    with st.spinner("Running YOLOv8 inference..."):
                        result = run_detection(frame)
                        annotated = result.plot()

                    duration = time.time() - start_time
                    records = get_detection_records(result)

                    st.session_state.last_image = annotated
                    st.session_state.last_image_records = records
                    st.session_state.last_result = {
                        "filename": uploaded_image.name,
                        "duration": duration,
                        "timestamp": now_string()
                    }

                    add_history(
                        "Image",
                        uploaded_image.name,
                        records,
                        duration=duration
                    )

                    st.rerun()

                if st.session_state.last_image is not None:
                    st.image(
                        cv2.cvtColor(
                            st.session_state.last_image,
                            cv2.COLOR_BGR2RGB
                        ),
                        use_container_width=True
                    )

    if st.session_state.last_image is not None:

        records = st.session_state.last_image_records

        st.divider()
        st.subheader("Detection Summary")

        col1, col2, col3 = st.columns(3)

        col1.metric("Total Detections", len(records))
        col2.metric("Object Classes", len(get_class_counts(records)))
        col3.metric(
            "Average Confidence",
            f"{np.mean([r['confidence'] for r in records]) * 100:.1f}%"
            if records else "—"
        )

        left, right = st.columns(2)

        with left:
            st.subheader("Class Distribution")
            show_class_chart(records)

        with right:
            st.subheader("Detection Records")
            show_records_table(records)

        if records:
            st.download_button(
                "Download Detection CSV",
                data=create_csv_download(records),
                file_name="visiontrack_image_results.csv",
                mime="text/csv"
            )

        if st.session_state.last_image is not None:
            success, encoded = cv2.imencode(
                ".jpg",
                st.session_state.last_image
            )

            if success:
                st.download_button(
                    "Download Annotated Image",
                    data=encoded.tobytes(),
                    file_name="visiontrack_annotated.jpg",
                    mime="image/jpeg"
                )


# ==================================================
# 10. VIDEO TRACKING
# ==================================================

elif selected_page == "Video Tracking":

    page_heading(
        "Video Tracking",
        "Track unique objects across video frames with ByteTrack."
    )

    uploaded_video = st.file_uploader(
        "Upload a video",
        type=["mp4", "avi", "mov", "mkv"],
        key="video_upload"
    )

    if uploaded_video:

        st.video(uploaded_video)

        if st.button(
            "Start Video Tracking",
            type="primary",
            use_container_width=True
        ):

            input_path = save_uploaded_video(uploaded_video)

            output_path = os.path.join(
                "output",
                f"tracked_{datetime.now().strftime('%Y%m%d_%H%M%S')}.mp4"
            )

            cap = cv2.VideoCapture(input_path)

            if not cap.isOpened():
                st.error("Unable to open the uploaded video.")
                if os.path.exists(input_path):
                    os.remove(input_path)

            else:

                input_fps = cap.get(cv2.CAP_PROP_FPS)
                if input_fps <= 0:
                    input_fps = 25

                width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

                output_width = min(width, DISPLAY_WIDTH)
                output_height = int(height * output_width / width)

                writer = cv2.VideoWriter(
                    output_path,
                    cv2.VideoWriter_fourcc(*"mp4v"),
                    input_fps,
                    (output_width, output_height)
                )

                if not writer.isOpened():
                    st.error("Unable to create the output video.")
                    cap.release()
                    os.remove(input_path)
                    st.stop()

                fps_counter = FPSCounter()
                object_counter = ObjectCounter()

                records = []
                processed_frames = 0
                start_time = time.time()

                video_placeholder = st.empty()
                progress = st.progress(0)
                status = st.empty()

                try:
                    while True:

                        ret, frame = cap.read()
                        if not ret:
                            break

                        processed_frames += 1

                        result = run_detection(frame)
                        annotated = result.plot()

                        frame_records = get_detection_records(
                            result,
                            processed_frames
                        )

                        records.extend(frame_records)

                        track_ids = [
                            r["track_id"] for r in frame_records
                            if r["track_id"] is not None
                        ]

                        class_ids = [
                            r["class_id"] for r in frame_records
                            if r["track_id"] is not None
                        ]

                        if track_ids:
                            object_counter.update(
                                track_ids,
                                class_ids,
                                detector.class_names
                            )

                        annotated = cv2.resize(
                            annotated,
                            (output_width, output_height)
                        )

                        writer.write(annotated)

                        display_frame = resize_frame(annotated)

                        video_placeholder.image(
                            cv2.cvtColor(
                                display_frame,
                                cv2.COLOR_BGR2RGB
                            ),
                            use_container_width=True
                        )

                        current_fps = fps_counter.update()

                        status.metric(
                            "Processing FPS",
                            current_fps
                        )

                        if total_frames > 0:
                            progress.progress(
                                min(processed_frames / total_frames, 1.0)
                            )

                finally:
                    cap.release()
                    writer.release()

                    if os.path.exists(input_path):
                        os.remove(input_path)

                duration = time.time() - start_time
                average_fps = (
                    processed_frames / duration if duration > 0 else 0
                )

                st.session_state.last_video = output_path
                st.session_state.last_video_records = records
                st.session_state.last_video_stats = {
                    "frames": processed_frames,
                    "unique": len(object_counter.unique_ids),
                    "detections": len(records),
                    "duration": duration,
                    "fps": average_fps,
                    "filename": uploaded_video.name
                }

                add_history(
                    "Video",
                    uploaded_video.name,
                    records,
                    duration=duration,
                    fps=average_fps
                )

                st.success("Video tracking completed.")

    if st.session_state.last_video_stats:

        stats = st.session_state.last_video_stats
        records = st.session_state.last_video_records

        st.divider()
        st.subheader("Tracking Summary")

        col1, col2, col3, col4 = st.columns(4)

        col1.metric("Unique Objects", stats["unique"])
        col2.metric("Processed Frames", stats["frames"])
        col3.metric("Average FPS", f"{stats['fps']:.1f}")
        col4.metric("Processing Time", f"{stats['duration']:.1f}s")

        st.subheader("Tracked Objects by Class")
        show_class_chart(records)

        st.subheader("Detection Records")
        show_records_table(records)

        if st.session_state.last_video and os.path.exists(
            st.session_state.last_video
        ):
            with open(st.session_state.last_video, "rb") as video_file:
                st.download_button(
                    "Download Tracked Video",
                    data=video_file.read(),
                    file_name="visiontrack_tracked_video.mp4",
                    mime="video/mp4"
                )

        if records:
            st.download_button(
                "Export Tracking Data (CSV)",
                data=create_csv_download(records),
                file_name="visiontrack_tracking_data.csv",
                mime="text/csv"
            )


# ==================================================
# 11. LIVE DETECTION
# ==================================================

elif selected_page == "Live Detection":

    page_heading(
        "Live Detection",
        "Run YOLOv8n detection on your connected camera."
    )

    st.info(
        "This mode uses your computer's camera through OpenCV. "
        "Allow camera access if macOS asks for permission."
    )

    st.warning(
        "The camera session runs in this Streamlit execution. "
        "It automatically ends after 30 seconds."
    )

    if st.button(
        "Start Camera",
        type="primary",
        use_container_width=True
    ):

        cap = cv2.VideoCapture(0)

        if not cap.isOpened():
            st.error("Unable to access your camera.")
        else:

            fps_counter = FPSCounter()
            object_counter = ObjectCounter()
            records = []

            camera_placeholder = st.empty()
            metrics_placeholder = st.empty()
            timer_placeholder = st.empty()

            start_time = time.time()
            frame_number = 0

            try:
                while cap.isOpened():

                    if time.time() - start_time >= 30:
                        break

                    ret, frame = cap.read()

                    if not ret:
                        st.error("Unable to read camera frame.")
                        break

                    frame_number += 1

                    result = run_detection(frame)
                    annotated = result.plot()

                    frame_records = get_detection_records(
                        result,
                        frame_number
                    )

                    records.extend(frame_records)

                    track_ids = [
                        r["track_id"] for r in frame_records
                        if r["track_id"] is not None
                    ]

                    class_ids = [
                        r["class_id"] for r in frame_records
                        if r["track_id"] is not None
                    ]

                    if track_ids:
                        object_counter.update(
                            track_ids,
                            class_ids,
                            detector.class_names
                        )

                    current_fps = fps_counter.update()

                    camera_placeholder.image(
                        cv2.cvtColor(
                            resize_frame(annotated),
                            cv2.COLOR_BGR2RGB
                        ),
                        use_container_width=True
                    )

                    with metrics_placeholder.container():
                        a, b, c = st.columns(3)
                        a.metric("Current Detections", len(frame_records))
                        b.metric(
                            "Unique Tracked Objects",
                            len(object_counter.unique_ids)
                        )
                        c.metric("Processing FPS", current_fps)

                    remaining = max(
                        0,
                        30 - int(time.time() - start_time)
                    )

                    timer_placeholder.caption(
                        f"Camera session time remaining: {remaining}s"
                    )

            except Exception as error:
                st.error(f"Camera error: {error}")

            finally:
                cap.release()

            duration = time.time() - start_time
            average_fps = frame_number / duration if duration > 0 else 0

            st.session_state.live_records = records

            add_history(
                "Webcam",
                "Webcam Session",
                records,
                duration=duration,
                fps=average_fps
            )

            st.success("Camera session ended.")

            st.subheader("Session Summary")

            a, b, c = st.columns(3)
            a.metric("Frames Processed", frame_number)
            b.metric(
                "Unique Tracked Objects",
                len(object_counter.unique_ids)
            )
            c.metric("Total Detections", len(records))

    if st.session_state.live_records:

        st.subheader("Live Session Class Distribution")
        show_class_chart(st.session_state.live_records)

        st.subheader("Live Session Records")
        show_records_table(st.session_state.live_records)

        st.download_button(
            "Download Live Detection CSV",
            data=create_csv_download(st.session_state.live_records),
            file_name="visiontrack_live_results.csv",
            mime="text/csv"
        )


# ==================================================
# 12. ANALYTICS
# ==================================================

elif selected_page == "Analytics":

    page_heading(
        "Analytics",
        "Explore metrics from actual detection sessions."
    )

    history = st.session_state.history

    date_range = st.selectbox(
        "Date Range",
        ["All Time", "Last 7 Days", "Last 30 Days", "Last 90 Days"]
    )

    source_filter = st.selectbox(
        "Input Source",
        ["All", "Image", "Video", "Webcam"]
    )

    filtered = history[:]

    if source_filter != "All":
        filtered = [
            item for item in filtered
            if item["type"] == source_filter
        ]

    if date_range != "All Time":
        days = int(date_range.split()[1])
        cutoff = datetime.now() - timedelta(days=days)

        filtered = [
            item for item in filtered
            if datetime.strptime(
                item["timestamp"],
                "%Y-%m-%d %H:%M:%S"
            ) >= cutoff
        ]

    total_runs = len(filtered)
    total_detections = sum(x["detections"] for x in filtered)

    all_records = []
    for item in filtered:
        all_records.extend(item["records"])

    confidences = [
        record["confidence"] for record in all_records
    ]

    fps_values = [
        item["fps"] for item in filtered
        if item["fps"] > 0
    ]

    avg_confidence = (
        np.mean(confidences) * 100 if confidences else 0
    )

    peak_fps = max(fps_values) if fps_values else 0

    a, b, c, d = st.columns(4)

    a.metric("Inference Runs", total_runs)
    b.metric("Total Detections", total_detections)
    c.metric(
        "Average Confidence",
        f"{avg_confidence:.1f}%" if confidences else "—"
    )
    d.metric(
        "Peak Processing FPS",
        f"{peak_fps:.1f}" if fps_values else "—"
    )

    st.divider()

    left, right = st.columns(2)

    with left:
        st.subheader("Class Distribution")
        show_class_chart(all_records)

    with right:
        st.subheader("Detection by Input Type")

        source_counts = Counter(
            item["type"] for item in filtered
        )

        if source_counts:
            st.bar_chart(dict(source_counts))
        else:
            st.info("No session data available.")

    st.subheader("Detection Runs")

    if filtered:
        run_counts = {}

        for item in filtered:
            day = item["timestamp"][:10]
            run_counts[day] = run_counts.get(day, 0) + item["detections"]

        st.line_chart(run_counts)

        st.subheader("Recent Session Performance")

        for item in filtered[:10]:
            st.markdown(
                f"**{item['filename']}** · {item['type']}  \n"
                f"{item['timestamp']} · "
                f"{item['detections']} detections · "
                f"{item['fps']:.1f} FPS"
            )
            st.divider()
    else:
        st.info(
            "Analytics will appear after you complete image, video, "
            "or webcam detection sessions."
        )


# ==================================================
# 13. DETECTION HISTORY
# ==================================================

elif selected_page == "Detection History":

    page_heading(
        "Detection History",
        "Review and manage your detection sessions."
    )

    history = st.session_state.history

    search_text = st.text_input(
        "Search by filename",
        placeholder="Search files..."
    )

    col1, col2 = st.columns(2)

    with col1:
        type_filter = st.selectbox(
            "Input Type",
            ["All", "Image", "Video", "Webcam"]
        )

    with col2:
        status_filter = st.selectbox(
            "Status",
            ["All", "Completed"]
        )

    filtered = history[:]

    if search_text:
        filtered = [
            item for item in filtered
            if search_text.lower() in item["filename"].lower()
        ]

    if type_filter != "All":
        filtered = [
            item for item in filtered
            if item["type"] == type_filter
        ]

    if status_filter != "All":
        filtered = [
            item for item in filtered
            if item["status"] == status_filter
        ]

    st.caption(f"{len(filtered)} matching session(s)")

    if filtered:

        for item in filtered:

            with st.expander(
                f"{item['filename']} · {item['type']} · "
                f"{item['timestamp']}"
            ):

                a, b, c = st.columns(3)

                a.metric("Detections", item["detections"])
                b.metric("Unique Objects", item["unique_objects"])
                c.metric("Classes", item["classes"])

                st.caption(
                    f"Status: {item['status']} · "
                    f"Duration: {item['duration']}s · "
                    f"FPS: {item['fps']}"
                )

                if item["records"]:
                    st.dataframe(
                        item["records"],
                        use_container_width=True,
                        hide_index=True
                    )

                    st.download_button(
                        "Download Session CSV",
                        data=create_csv_download(item["records"]),
                        file_name=f"history_{item['id']}.csv",
                        mime="text/csv",
                        key=f"history_download_{item['id']}"
                    )

                if st.button(
                    "Delete Session",
                    key=f"delete_{item['id']}"
                ):
                    st.session_state.history = [
                        x for x in st.session_state.history
                        if x["id"] != item["id"]
                    ]
                    st.rerun()

    else:
        st.info("No matching detection sessions found.")


# ==================================================
# 14. SETTINGS
# ==================================================

elif selected_page == "Settings":

    page_heading(
        "Settings",
        "View system information and configure detection preferences."
    )

    runtime = get_runtime_info()

    st.subheader("System Status")

    a, b, c = st.columns(3)

    a.metric("Detection Model", runtime["model"])
    b.metric("Tracking Algorithm", runtime["tracker"])
    c.metric("Compute Device", runtime["device"])

    st.divider()

    st.subheader("Detection Preferences")

    confidence = st.slider(
        "Default Confidence Threshold",
        min_value=0.10,
        max_value=1.00,
        value=float(st.session_state.confidence),
        step=0.05,
        key="settings_confidence"
    )

    image_size = st.selectbox(
        "Inference Image Size",
        [384, 640, 960, 1280],
        index=[384, 640, 960, 1280].index(
            st.session_state.image_size
        ),
        key="settings_image_size"
    )

    st.divider()

    st.subheader("Display Preferences")

    show_confidence = st.checkbox(
        "Show confidence labels",
        value=st.session_state.show_confidence
    )

    show_track_ids = st.checkbox(
        "Show ByteTrack IDs",
        value=st.session_state.show_track_ids
    )

    compact_table = st.checkbox(
        "Compact detection tables",
        value=st.session_state.compact_table
    )

    if st.button(
        "Save Preferences",
        type="primary",
        use_container_width=True
    ):

        st.session_state.confidence = confidence
        st.session_state.image_size = image_size
        st.session_state.show_confidence = show_confidence
        st.session_state.show_track_ids = show_track_ids
        st.session_state.compact_table = compact_table
        st.session_state.settings_saved = True

        st.success("Preferences applied to this session.")

    st.divider()

    st.subheader("Application Information")

    info_col1, info_col2 = st.columns(2)

    info_col1.markdown(f"**Python Version:** {runtime['python']}")
    info_col1.markdown(f"**Streamlit Version:** {runtime['streamlit']}")

    info_col2.markdown(f"**Model:** {runtime['model']}")
    info_col2.markdown(f"**Tracker:** {runtime['tracker']}")

    st.caption(
        "VisionTrack AI · YOLOv8n Object Detection · ByteTrack Tracking"
    )


# ==================================================
# 15. FOOTER
# ==================================================

st.divider()

st.markdown(
    """
    <div style="text-align:center; color:#8492a6; font-size:13px;">
        VisionTrack AI · See More. Track Smarter. · YOLOv8n + ByteTrack
    </div>
    """,
    unsafe_allow_html=True
)

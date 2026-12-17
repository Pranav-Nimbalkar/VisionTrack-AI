
import os
import sys
import cv2
import csv
import uuid
import base64
import tempfile
import time
from datetime import datetime
from collections import Counter
from pathlib import Path

from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel

# Project paths
ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from detector import Detector

MODEL_PATH = ROOT_DIR / "models" / "yolov8n.pt"
OUTPUT_DIR = ROOT_DIR / "output"
OUTPUT_DIR.mkdir(exist_ok=True)

app = FastAPI(title="VisionTrack AI API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

detector = Detector(str(MODEL_PATH))

history = []
settings = {
    "confidence": 0.5,
    "image_size": 384,
    "show_confidence": True,
    "show_labels": True,
    "show_track_ids": True,
}

class SettingsUpdate(BaseModel):
    confidence: float | None = None
    image_size: int | None = None
    show_confidence: bool | None = None
    show_labels: bool | None = None
    show_track_ids: bool | None = None


def encode_image(image):
    success, buffer = cv2.imencode(".jpg", image)
    if not success:
        raise RuntimeError("Could not encode image.")
    return base64.b64encode(buffer).decode("utf-8")


def add_history(mode, filename, detections, processing_time):
    record = {
        "id": str(uuid.uuid4()),
        "mode": mode,
        "filename": filename,
        "date": datetime.now().isoformat(timespec="seconds"),
        "detections": detections,
        "processing_time": round(processing_time, 3),
        "objects": sum(detections.values()),
    }
    history.insert(0, record)
    return record


def result_summary(result):
    counts = Counter()
    detections = []

    if result.boxes is not None:
        for box in result.boxes:
            class_id = int(box.cls[0].item())
            class_name = detector.class_names[class_id]
            confidence = float(box.conf[0].item())
            track_id = None

            if box.id is not None:
                track_id = int(box.id[0].item())

            counts[class_name] += 1
            detections.append({
                "class": class_name,
                "confidence": round(confidence, 4),
                "track_id": track_id,
            })

    return dict(counts), detections


@app.get("/api/health")
def health():
    return {
        "status": "online",
        "model": "YOLOv8n",
        "tracker": "ByteTrack",
        "message": "VisionTrack AI backend is running.",
    }


@app.get("/api/settings")
def get_settings():
    return settings


@app.put("/api/settings")
def update_settings(payload: SettingsUpdate):
    updates = payload.model_dump(exclude_none=True)

    if "confidence" in updates and not 0.05 <= updates["confidence"] <= 1:
        raise HTTPException(400, "Confidence must be between 0.05 and 1.")

    if "image_size" in updates and updates["image_size"] not in [320, 384, 416, 512, 640, 768, 1024]:
        raise HTTPException(400, "Unsupported image size.")

    settings.update(updates)
    return settings


@app.post("/api/detect/image")
async def detect_image(
    file: UploadFile = File(...),
    confidence: float | None = Form(None),
):
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(400, "Please upload a valid image.")

    content = await file.read()
    image_array = __import__("numpy").frombuffer(content, dtype="uint8")
    frame = cv2.imdecode(image_array, cv2.IMREAD_COLOR)

    if frame is None:
        raise HTTPException(400, "Could not read the uploaded image.")

    conf = confidence if confidence is not None else settings["confidence"]
    start = time.time()

    results = detector.model.predict(
        source=frame,
        conf=conf,
        imgsz=settings["image_size"],
        verbose=False,
    )

    result = results[0]
    annotated = result.plot(
        labels=settings["show_labels"],
        conf=settings["show_confidence"],
    )

    counts, detections = result_summary(result)
    elapsed = time.time() - start

    record = add_history("Image", file.filename or "image", counts, elapsed)

    return {
        "record": record,
        "detections": detections,
        "class_counts": counts,
        "total_objects": len(detections),
        "processing_time": round(elapsed, 3),
        "image": encode_image(annotated),
    }


@app.post("/api/detect/frame")
async def detect_frame(
    file: UploadFile = File(...),
    confidence: float | None = Form(None),
):
    content = await file.read()
    import numpy as np

    frame = cv2.imdecode(np.frombuffer(content, dtype=np.uint8), cv2.IMREAD_COLOR)

    if frame is None:
        raise HTTPException(400, "Invalid camera frame.")

    conf = confidence if confidence is not None else settings["confidence"]
    start = time.time()

    result = detector.track(
        frame,
        conf=conf,
        imgsz=settings["image_size"],
    )

    annotated = result.plot(
        labels=settings["show_labels"],
        conf=settings["show_confidence"],
    )

    counts, detections = result_summary(result)

    return {
        "detections": detections,
        "class_counts": counts,
        "total_objects": len(detections),
        "fps_processing": round(1 / max(time.time() - start, 0.001), 1),
        "image": encode_image(annotated),
    }


@app.post("/api/detect/video")
async def detect_video(
    file: UploadFile = File(...),
    confidence: float | None = Form(None),
):
    allowed = (".mp4", ".avi", ".mov", ".mkv")
    filename = file.filename or "video"

    if not filename.lower().endswith(allowed):
        raise HTTPException(400, "Upload an MP4, AVI, MOV, or MKV video.")

    job_id = str(uuid.uuid4())
    input_path = OUTPUT_DIR / f"{job_id}_input{Path(filename).suffix}"
    output_path = OUTPUT_DIR / f"{job_id}_tracked.mp4"

    input_path.write_bytes(await file.read())

    capture = cv2.VideoCapture(str(input_path))
    if not capture.isOpened():
        input_path.unlink(missing_ok=True)
        raise HTTPException(400, "Could not open the uploaded video.")

    fps = capture.get(cv2.CAP_PROP_FPS) or 25
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))

    if width <= 0 or height <= 0:
        capture.release()
        input_path.unlink(missing_ok=True)
        raise HTTPException(400, "Invalid video dimensions.")

    writer = cv2.VideoWriter(
        str(output_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )

    if not writer.isOpened():
        capture.release()
        input_path.unlink(missing_ok=True)
        raise HTTPException(500, "Could not create processed video.")

    class_counts = Counter()
    unique_ids = set()
    frame_count = 0
    start = time.time()
    conf = confidence if confidence is not None else settings["confidence"]

    try:
        while True:
            success, frame = capture.read()
            if not success:
                break

            result = detector.track(
                frame,
                conf=conf,
                imgsz=settings["image_size"],
            )

            annotated = result.plot(
                labels=settings["show_labels"],
                conf=settings["show_confidence"],
            )
            writer.write(annotated)

            counts, detections = result_summary(result)
            for detection in detections:
                class_counts[detection["class"]] += 1
                if detection["track_id"] is not None:
                    unique_ids.add(detection["track_id"])

            frame_count += 1
    finally:
        capture.release()
        writer.release()
        input_path.unlink(missing_ok=True)

    elapsed = time.time() - start

    if frame_count == 0:
        output_path.unlink(missing_ok=True)
        raise HTTPException(400, "No frames could be processed.")

    record = add_history(
        "Video",
        filename,
        dict(class_counts),
        elapsed,
    )

    return {
        "record": record,
        "video_id": job_id,
        "video_url": f"/api/videos/{job_id}",
        "class_counts": dict(class_counts),
        "total_objects": len(unique_ids),
        "unique_tracked_objects": len(unique_ids),
        "frames_processed": frame_count,
        "video_fps": round(fps, 2),
        "processing_time": round(elapsed, 3),
        "processing_fps": round(frame_count / max(elapsed, 0.001), 2),
    }


@app.get("/api/videos/{video_id}")
def get_video(video_id: str):
    path = OUTPUT_DIR / f"{video_id}_tracked.mp4"
    if not path.exists():
        raise HTTPException(404, "Processed video not found.")
    return FileResponse(path, media_type="video/mp4", filename="visiontrack_output.mp4")


@app.get("/api/history")
def get_history():
    return history


@app.delete("/api/history/{record_id}")
def delete_history(record_id: str):
    global history
    original_length = len(history)
    history = [item for item in history if item["id"] != record_id]

    if len(history) == original_length:
        raise HTTPException(404, "History record not found.")

    return {"message": "Record deleted."}


@app.delete("/api/history")
def clear_history():
    history.clear()
    return {"message": "Detection history cleared."}


@app.get("/api/analytics")
def analytics():
    total_runs = len(history)
    total_objects = sum(item["objects"] for item in history)
    total_time = sum(item["processing_time"] for item in history)

    class_totals = Counter()
    mode_totals = Counter()

    for item in history:
        class_totals.update(item["detections"])
        mode_totals[item["mode"]] += 1

    return {
        "total_runs": total_runs,
        "total_objects": total_objects,
        "average_processing_time": round(total_time / total_runs, 3) if total_runs else 0,
        "class_distribution": dict(class_totals),
        "mode_distribution": dict(mode_totals),
        "recent_history": history[:10],
    }


@app.get("/api/export/csv")
def export_csv():
    rows = []

    for item in history:
        rows.append({
            "ID": item["id"],
            "Mode": item["mode"],
            "Filename": item["filename"],
            "Date": item["date"],
            "Total Objects": item["objects"],
            "Processing Time (s)": item["processing_time"],
            "Class Counts": str(item["detections"]),
        })

    import io
    buffer = io.StringIO()
    fieldnames = [
        "ID", "Mode", "Filename", "Date",
        "Total Objects", "Processing Time (s)", "Class Counts",
    ]

    writer = csv.DictWriter(buffer, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(rows)

    from fastapi.responses import Response
    return Response(
        content=buffer.getvalue(),
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=visiontrack_history.csv"},
    )

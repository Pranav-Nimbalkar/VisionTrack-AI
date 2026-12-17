
# VisionTrack AI

### See More. Track Smarter.

VisionTrack AI is a computer vision application for real-time object detection and multi-object tracking using YOLOv8 and ByteTrack. It supports image, video, and webcam inputs, providing annotated visual outputs, tracking statistics, and downloadable detection reports.

## Features

- **Image Detection:** Detect objects in uploaded images.
- **Video Tracking:** Detect and track objects across video frames.
- **Live Webcam Detection:** Perform real-time object detection using a webcam.
- **Object Tracking:** Track detected objects using ByteTrack IDs.
- **Object Counting:** Count unique tracked objects.
- **Class-wise Statistics:** View tracked objects grouped by class.
- **Performance Monitoring:** Display processing FPS.
- **Detection Export:** Download detection records in CSV format.
- **Annotated Outputs:** View and download processed images and videos.
- **Configurable Confidence:** Adjust the detection confidence threshold.

## Tech Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Streamlit | Interactive web application |
| YOLOv8 | Object detection |
| ByteTrack | Multi-object tracking |
| OpenCV | Image and video processing |
| NumPy | Numerical operations |
| PyTorch | Deep learning framework |

## Project Structure

```text
CodeAlpha_ObjectDetectionTracking/
│
├── app.py
├── detector.py
├── requirements.txt
├── README.md
│
├── models/
│   └── yolov8n.pt
│
├── utils/
│   ├── counter.py
│   ├── drawing.py
│   └── fps.py
│
├── input/
│   └── Sample images and videos
│
└── output/
    └── Generated detection results
```

## Installation

### 1. Clone the Repository

```bash
git clone https://github.com/rameeshas2/CodeAlpha_ObjectDetectionTracking.git
cd CodeAlpha_ObjectDetectionTracking
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
```

Activate it:

**macOS / Linux**
```bash
source venv/bin/activate
```

**Windows**
```bash
venv\Scripts\activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Application

```bash
streamlit run app.py
```

The application will open in your browser.

## How It Works

1. Select an input source: image, video, or webcam.
2. Configure the detection confidence threshold.
3. Run object detection using YOLOv8.
4. Apply ByteTrack to associate detected objects across video frames.
5. Calculate tracking statistics and object counts.
6. View annotated results and export detection records.

## Detection Output

The application provides:

- Annotated images and videos.
- Bounding boxes and object labels.
- Confidence scores.
- Tracking IDs when available.
- Unique tracked object counts.
- Class-wise tracking statistics.
- CSV reports containing timestamps, frame numbers, object classes, confidence scores, tracking IDs, and bounding-box coordinates.

## Model

The project uses the YOLOv8 Nano model (`yolov8n.pt`), selected for its lightweight architecture and efficient object detection performance.

## Limitations

- Detection performance depends on image quality, lighting, and hardware.
- Tracking IDs may change when objects leave and re-enter the scene.
- Processing speed depends on the input resolution and available computing resources.
- The current implementation uses a predefined YOLOv8 model rather than a custom-trained model.

## Future Improvements

- Advanced analytics dashboard.
- Detection history and session management.
- Improved tracking visualization.
- Custom model support.
- Optimized inference for edge devices.

## Acknowledgements

This project is based on and extends the original object detection and tracking implementation:

[Original Repository](https://github.com/rameeshas2/CodeAlpha_ObjectDetectionTracking)

YOLOv8 by [Ultralytics](https://github.com/ultralytics/ultralytics).

ByteTrack by [ifzhang/ByteTrack](https://github.com/ifzhang/ByteTrack).


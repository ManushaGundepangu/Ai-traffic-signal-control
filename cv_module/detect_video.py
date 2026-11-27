"""
Runs TWO YOLOv8 models on each frame:
1. The original pretrained model — reliable car/bike/bus/truck counting
2. The fine-tuned emergency model — ambulance/firetruck/police detection
Combines both into one result.
"""

import os
import json
import cv2
from ultralytics import YOLO

# Original model's classes (COCO) — reliable, unchanged from before
NORMAL_VEHICLE_CLASSES = {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}

# Fine-tuned model's classes — only used to check for emergency vehicles
EMERGENCY_MODEL_CLASSES = {
    0: "ambulance", 3: "emergency_vehicle", 4: "firetruck", 7: "police_car",
    10: "ambulance", 11: "emergency_vehicle", 12: "firetruck",
}
EMERGENCY_NAMES = {"ambulance", "emergency_vehicle", "firetruck", "police_car"}

CONF_THRESHOLD = 0.35
EMERGENCY_CONF_THRESHOLD = 0.15  # lower, since this model is less trained

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
_normal_model = None
_emergency_model = None


def get_normal_model():
    global _normal_model
    if _normal_model is None:
        _normal_model = YOLO("yolov8n.pt")
    return _normal_model


def get_emergency_model():
    global _emergency_model
    if _emergency_model is None:
        _emergency_model = YOLO(os.path.join(BASE_DIR, "emergency_model.pt"))
    return _emergency_model


def detect_from_video(video_path, hour=18, date=19, day_name="Friday", output_path=None):
    normal_model = get_normal_model()
    emergency_model = get_emergency_model()

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Could not open video: {video_path}")

    frame_num = 0
    totals = {"car": 0, "motorcycle": 0, "bus": 0, "truck": 0}
    emergency_detected = False

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        frame_num += 1
        if frame_num % 5 != 0:
            continue

        # ---- Pass 1: normal vehicles (reliable, original model) ----
        results1 = normal_model(frame, conf=CONF_THRESHOLD,
                                 classes=list(NORMAL_VEHICLE_CLASSES.keys()), verbose=False)
        for box in results1[0].boxes:
            cls_id = int(box.cls[0])
            totals[NORMAL_VEHICLE_CLASSES[cls_id]] += 1

        # ---- Pass 2: emergency vehicles only (new fine-tuned model) ----
        results2 = emergency_model(frame, conf=EMERGENCY_CONF_THRESHOLD, verbose=False)
        for box in results2[0].boxes:
            cls_id = int(box.cls[0])
            cls_name = EMERGENCY_MODEL_CLASSES.get(cls_id)
            if cls_name in EMERGENCY_NAMES:
                emergency_detected = True

    cap.release()

    processed_frames = frame_num // 5 if frame_num else 1
    avg = {k: round(v / processed_frames) for k, v in totals.items()}

    data = {
        "car": avg["car"], "bike": avg["motorcycle"],
        "bus": avg["bus"], "truck": avg["truck"],
        "hour": hour, "date": date, "day_name": day_name,
        "emergency_detected": emergency_detected,
    }

    if output_path is None:
        output_path = os.path.join(BASE_DIR, "live_traffic_data.json")

    with open(output_path, "w") as f:
        json.dump(data, f, indent=2)

    return data, frame_num
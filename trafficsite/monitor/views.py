import os
import json
import joblib
import pandas as pd
import numpy as np
from datetime import datetime
from django.shortcuts import render
from django.shortcuts import redirect
from django.core.files.storage import default_storage


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "..", "..", "ml_models")
import sys
sys.path.append(os.path.join(BASE_DIR, "..", "..", "ml_models"))
from junction_predict import get_junction_status

sys.path.append(os.path.join(BASE_DIR, "..", "..", "cv_module"))
from detect_video import detect_from_video

HISTORY_PATH = os.path.join(BASE_DIR, "..", "..", "cv_module", "history_log.jsonl")
SEQ_LEN = 6

model = joblib.load(os.path.join(MODEL_DIR, "best_model.pkl"))
target_encoder = joblib.load(os.path.join(MODEL_DIR, "target_encoder.pkl"))
day_encoder = joblib.load(os.path.join(MODEL_DIR, "day_encoder.pkl"))
features = joblib.load(os.path.join(MODEL_DIR, "feature_list.pkl"))

# ---- LSTM forecast model (optional — dashboard still works if these files are missing) ----
LSTM_AVAILABLE = True
try:
    from tensorflow import keras
    lstm_model = keras.models.load_model(os.path.join(MODEL_DIR, "lstm_model.keras"))
    lstm_scaler = joblib.load(os.path.join(MODEL_DIR, "lstm_scaler.pkl"))
except Exception:
    LSTM_AVAILABLE = False


def log_reading(row_dict, prediction):
    """Append this reading to a simple history log file (one JSON object per line)."""
    entry = {
        "timestamp": datetime.now().strftime("%H:%M:%S"),
        "hour": row_dict["Hour"], "date": row_dict["Date"], "day_num": row_dict["DayOfWeek_num"],
        "car": row_dict["CarCount"], "bike": row_dict["BikeCount"],
        "bus": row_dict["BusCount"], "truck": row_dict["TruckCount"],
        "vehicle_count": row_dict["CarCount"] + row_dict["BikeCount"] + row_dict["BusCount"] + row_dict["TruckCount"],
        "prediction": prediction,
    }
    with open(HISTORY_PATH, "a") as f:
        f.write(json.dumps(entry) + "\n")


def read_history(limit=20):
    """Read the last `limit` logged readings."""
    if not os.path.exists(HISTORY_PATH):
        return []
    with open(HISTORY_PATH, "r") as f:
        lines = [json.loads(line) for line in f if line.strip()]
    return lines[-limit:]


CONGESTION_SCORE = {"low": 1, "normal": 2, "high": 3, "heavy": 4}


def get_lstm_forecast(history):
    """Use the last SEQ_LEN logged readings to forecast the NEXT congestion level."""
    if not LSTM_AVAILABLE or len(history) < SEQ_LEN:
        return None

    recent = history[-SEQ_LEN:]
    rows = [[r["hour"], r["date"], r["day_num"], r["car"], r["bike"], r["bus"], r["truck"]] for r in recent]
    X = lstm_scaler.transform(np.array(rows))
    X = X.reshape(1, SEQ_LEN, len(features))

    pred_probs = lstm_model.predict(X, verbose=0)[0]
    pred_idx = int(np.argmax(pred_probs))
    pred_label = target_encoder.inverse_transform([pred_idx])[0]
    confidence = round(float(pred_probs[pred_idx]) * 100, 1)
    return {"label": pred_label, "confidence": confidence}


def dashboard_view(request):
    live_data_path = os.path.join(BASE_DIR, "..", "..", "cv_module", "live_traffic_data.json")
    with open(live_data_path, "r") as f:
        live_data = json.load(f)

    hour, date, day_name = live_data["hour"], live_data["date"], live_data["day_name"]
    car, bike, bus, truck = live_data["car"], live_data["bike"], live_data["bus"], live_data["truck"]

    day_num = int(day_encoder.transform([day_name])[0])
    row_dict = {
        "Hour": hour, "Date": date, "DayOfWeek_num": day_num,
        "CarCount": car, "BikeCount": bike, "BusCount": bus, "TruckCount": truck,
    }
    row = pd.DataFrame([row_dict])[features]

    pred_idx = model.predict(row)[0]
    pred_label = target_encoder.inverse_transform([pred_idx])[0]
    confidence = round(model.predict_proba(row)[0].max() * 100, 1)
    signal_time = {"low": 15, "normal": 25, "high": 40, "heavy": 60}.get(pred_label, 25)

    # ---- Log this reading, then read back history for the trend chart ----
    log_reading(row_dict, pred_label)
    history = read_history(limit=20)

    trend_labels = [h["timestamp"] for h in history]
    trend_scores = [CONGESTION_SCORE.get(h["prediction"], 2) for h in history]
    trend_counts = [h["vehicle_count"] for h in history]

    # ---- SHAP explanation (unchanged from before) ----
    import shap
    explainer = shap.TreeExplainer(model)
    shap_values = explainer(row)
    contributions = list(zip(features, shap_values[0].values[:, pred_idx]))
    contributions.sort(key=lambda x: abs(x[1]), reverse=True)
    FEATURE_LABELS = {
        "Hour": "time of day", "Date": "date", "DayOfWeek_num": "day of the week",
        "CarCount": "number of cars", "BikeCount": "number of bikes",
        "BusCount": "number of buses", "TruckCount": "number of trucks",
    }
    top_reasons = [FEATURE_LABELS.get(f, f) for f, v in contributions[:2] if v > 0]
    explanation_text = ("This is mainly because of the " + " and ".join(top_reasons) + ".") if top_reasons \
        else "This reflects typical conditions for this time and location."

    # ---- LSTM forecast ----
    forecast = get_lstm_forecast(history)

    context = {
        "vehicle_count": car + bike + bus + truck,
        "car": car, "bike": bike, "bus": bus, "truck": truck,
        "prediction": pred_label,
        "confidence": confidence,
        "signal_time": signal_time,
        "explanation_text": explanation_text,
        "trend_labels": json.dumps(trend_labels),
        "trend_scores": json.dumps(trend_scores),
        "trend_counts": json.dumps(trend_counts),
        "history_count": len(history),
        "forecast": forecast,
        "emergency_detected": live_data.get("emergency_detected", False),
    }
    return render(request, "monitor/dashboard.html", context)

def junction_view(request):
    results = get_junction_status()
    return render(request, "monitor/junction.html", {"directions": results})

def upload_view(request):
    if request.method == "POST" and request.FILES.get("video"):
        video_file = request.FILES["video"]

        # Save the uploaded file temporarily
        upload_dir = os.path.join(BASE_DIR, "..", "..", "cv_module", "uploads")
        os.makedirs(upload_dir, exist_ok=True)
        save_path = os.path.join(upload_dir, video_file.name)

        with open(save_path, "wb+") as dest:
            for chunk in video_file.chunks():
                dest.write(chunk)

        # Run YOLOv8 detection on the uploaded video — this may take a moment
        try:
            data, frames_processed = detect_from_video(save_path)
            return render(request, "monitor/upload.html", {
                "success": True, "data": data, "frames_processed": frames_processed,
            })
        except Exception as e:
            return render(request, "monitor/upload.html", {"error": str(e)})

    return render(request, "monitor/upload.html", {})

def upload_junction_view(request):
    if request.method == "POST":
        upload_dir = os.path.join(BASE_DIR, "..", "..", "cv_module", "uploads")
        junction_dir = os.path.join(BASE_DIR, "..", "..", "cv_module", "junction_data")
        os.makedirs(upload_dir, exist_ok=True)
        os.makedirs(junction_dir, exist_ok=True)

        results = {}
        errors = {}

        for direction in ["north", "south", "east", "west"]:
            video_file = request.FILES.get(direction)
            if not video_file:
                continue  # allow skipping a direction — keeps its old data

            save_path = os.path.join(upload_dir, f"{direction}_{video_file.name}")
            with open(save_path, "wb+") as dest:
                for chunk in video_file.chunks():
                    dest.write(chunk)

            output_path = os.path.join(junction_dir, f"{direction}.json")
            try:
                data, frames = detect_from_video(save_path, output_path=output_path)
                results[direction] = {"data": data, "frames": frames}
            except Exception as e:
                errors[direction] = str(e)

        return render(request, "monitor/upload.html", {
            "junction_success": True, "junction_results": results, "junction_errors": errors,
        })

    return render(request, "monitor/upload.html", {})

def results_view(request):
    return render(request, "monitor/results.html")
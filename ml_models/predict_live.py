import pandas as pd
import joblib

model = joblib.load("best_model.pkl")
target_encoder = joblib.load("target_encoder.pkl")
day_encoder = joblib.load("day_encoder.pkl")
features = joblib.load("feature_list.pkl")

def predict_congestion(hour, date, day_name, car, bike, bus, truck):
    """Takes a live traffic snapshot and predicts congestion level."""
    day_num = day_encoder.transform([day_name])[0]

    row = pd.DataFrame([{
        "Hour": hour,
        "Date": date,
        "DayOfWeek_num": day_num,
        "CarCount": car,
        "BikeCount": bike,
        "BusCount": bus,
        "TruckCount": truck,
    }])[features]

    pred_idx = model.predict(row)[0]
    pred_label = target_encoder.inverse_transform([pred_idx])[0]
    confidence = model.predict_proba(row)[0].max()

    # Simple adaptive signal-timing rule based on prediction
    signal_time = {"low": 15, "normal": 25, "high": 40, "heavy": 60}.get(pred_label, 25)

    return pred_label, confidence, signal_time


# ---- Example: using your YOLOv8 output (9 vehicles avg, mostly cars) ----
if __name__ == "__main__":
    label, conf, green_time = predict_congestion(
        hour=14, date=12, day_name="Tuesday",
        car=9, bike=0, bus=0, truck=0
    )
    print(f"Predicted congestion: {label} (confidence: {conf:.1%})")
    print(f"Recommended green signal time: {green_time} seconds")
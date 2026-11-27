import os
import json
import joblib
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
JUNCTION_DIR = os.path.join(BASE_DIR, "..", "cv_module", "junction_data")

model = joblib.load(os.path.join(BASE_DIR, "best_model.pkl"))
target_encoder = joblib.load(os.path.join(BASE_DIR, "target_encoder.pkl"))
day_encoder = joblib.load(os.path.join(BASE_DIR, "day_encoder.pkl"))
features = joblib.load(os.path.join(BASE_DIR, "feature_list.pkl"))

DIRECTIONS = ["north", "south", "east", "west"]

# ---------- Congestion "weight" — how much this direction NEEDS the green light ----------
# low/normal/high/heavy don't just get a fixed time each — they get a WEIGHT,
# then the total cycle is split proportionally to weight (see coordinator below)
CONGESTION_WEIGHT = {"low": 1, "normal": 2, "high": 3, "heavy": 4}

#MIN_GREEN = 10   # every direction gets AT LEAST this much (prevents starvation)
#MAX_GREEN = 50   # no direction gets MORE than this (prevents one direction hogging the cycle)
#TOTAL_CYCLE = 120 
MIN_GREEN = 10
MAX_GREEN = 70    # demo value — raised to visibly show severity differentiation
RECOMMENDED_MAX_GREEN = 50   # real-world safety/fairness cap, documented for deployment
TOTAL_CYCLE = 120 # total seconds available across all 4 directions per full cycle


def predict_direction(direction_name):
    """Load one direction's traffic data and predict its congestion."""
    path = os.path.join(JUNCTION_DIR, f"{direction_name}.json")

    # ---- Fail-safe: if this direction's data is missing/broken, don't crash the whole junction ----
    try:
        with open(path, "r") as f:
            data = json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return {
            "direction": direction_name, "prediction": "normal", "confidence": 0,
            "car": 0, "bike": 0, "bus": 0, "truck": 0, "vehicle_count": 0,
            "fallback": True,  # flag so the dashboard can show "using default"
        }

    day_num = day_encoder.transform([data["day_name"]])[0]
    row = pd.DataFrame([{
        "Hour": data["hour"], "Date": data["date"], "DayOfWeek_num": day_num,
        "CarCount": data["car"], "BikeCount": data["bike"],
        "BusCount": data["bus"], "TruckCount": data["truck"],
    }])[features]

    pred_idx = model.predict(row)[0]
    pred_label = target_encoder.inverse_transform([pred_idx])[0]
    confidence = round(model.predict_proba(row)[0].max() * 100, 1)

    return {
        "direction": direction_name, "prediction": pred_label, "confidence": confidence,
        "car": data["car"], "bike": data["bike"], "bus": data["bus"], "truck": data["truck"],
        "vehicle_count": data["car"] + data["bike"] + data["bus"] + data["truck"],
        "emergency_detected": data.get("emergency_detected", False),
        "fallback": False,
    }


def coordinate_signals(direction_results):
    """
    THE ACTUAL COORDINATOR: takes all 4 predictions and fairly splits
    the shared TOTAL_CYCLE between them based on how congested each is.
    """
    weights = [
        CONGESTION_WEIGHT.get(d["prediction"], 2) + (d["vehicle_count"] / 100)
        for d in direction_results
    ]
    total_weight = sum(weights)

    for d, w in zip(direction_results, weights):
        raw_share = (w / total_weight) * TOTAL_CYCLE
        clamped = max(MIN_GREEN, min(MAX_GREEN, round(raw_share)))
        d["raw_share"] = round(raw_share, 1)
        d["green_time"] = clamped

    return direction_results


def get_junction_status(emergency_direction=None):
    results = [predict_direction(d) for d in DIRECTIONS]
    results = coordinate_signals_with_emergency(results, emergency_direction)
    return results


#if __name__ == "__main__":
  #  for r in get_junction_status():
   #     print(r)

def coordinate_signals_with_emergency(direction_results, emergency_direction=None):
    """If emergency_direction is set, that direction gets max green time immediately,
    others drop to minimum to clear the way."""
    if emergency_direction is None:
        return coordinate_signals(direction_results)

    for d in direction_results:
        if d["direction"] == emergency_direction:
            d["green_time"] = MAX_GREEN
            d["raw_share"] = MAX_GREEN
            d["emergency"] = True
        else:
            d["green_time"] = MIN_GREEN
            d["raw_share"] = MIN_GREEN
            d["emergency"] = False
    return direction_results


def get_junction_status():
    results = [predict_direction(d) for d in DIRECTIONS]
    emergency_dir = next((d["direction"] for d in results if d.get("emergency_detected")), None)

    if emergency_dir:
        for d in results:
            d["green_time"] = MAX_GREEN if d["direction"] == emergency_dir else MIN_GREEN
            d["raw_share"] = d["green_time"]
        return results

    return coordinate_signals(results)

if __name__ == "__main__":
    # Manual test: two "heavy" scenarios with different vehicle counts
    test_a = [{"prediction": "heavy", "vehicle_count": 130}] + [{"prediction": "low", "vehicle_count": 10}] * 3
    test_b = [{"prediction": "heavy", "vehicle_count": 150}] + [{"prediction": "low", "vehicle_count": 10}] * 3

    print("Scenario A (130 heavy):", coordinate_signals(test_a)[0]["green_time"] if "green_time" in coordinate_signals(test_a)[0] else "check output")

    for r in coordinate_signals(test_a):
        print(r)
    print()
    for r in coordinate_signals(test_b):
        print(r)   



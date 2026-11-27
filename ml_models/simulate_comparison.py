import os
import random
import joblib
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
model = joblib.load(os.path.join(BASE_DIR, "best_model.pkl"))
target_encoder = joblib.load(os.path.join(BASE_DIR, "target_encoder.pkl"))
day_encoder = joblib.load(os.path.join(BASE_DIR, "day_encoder.pkl"))
features = joblib.load(os.path.join(BASE_DIR, "feature_list.pkl"))

df = pd.read_csv(os.path.join(BASE_DIR, "..", "data", "Traffic.csv"))
df['Hour'] = pd.to_datetime(df['Time']).dt.hour
df['DayOfWeek_num'] = day_encoder.transform(df['Day of the week'])

CONGESTION_WEIGHT = {"low": 1, "normal": 2, "high": 3, "heavy": 4}
MIN_GREEN = 10
MAX_GREEN = 50
TOTAL_CYCLE = 120
N_TRIALS = 300  # number of random junction scenarios to simulate


def predict_row(row_df):
    pred_idx = model.predict(row_df)[0]
    return target_encoder.inverse_transform([pred_idx])[0]


def adaptive_green_times(predictions):
    weights = [CONGESTION_WEIGHT[p] for p in predictions]
    total_w = sum(weights)
    return [max(MIN_GREEN, min(MAX_GREEN, round((w / total_w) * TOTAL_CYCLE))) for w in weights]


def weighted_avg_wait(green_times, vehicle_counts):
    """Person-weighted average wait: busier directions count more (more people waiting)."""
    waits = [(TOTAL_CYCLE - g) / 2 for g in green_times]
    total_vehicles = sum(vehicle_counts)
    if total_vehicles == 0:
        return sum(waits) / len(waits)
    return sum(w * v for w, v in zip(waits, vehicle_counts)) / total_vehicles


fixed_waits = []
adaptive_waits = []

for trial in range(N_TRIALS):
    sample_rows = df.sample(4, random_state=trial)  # 4 random real traffic moments = 4 directions
    
    predictions = [predict_row(sample_rows.iloc[[i]][features]) for i in range(len(sample_rows))]
    vehicle_counts = (sample_rows['CarCount'] + sample_rows['BikeCount'] +
                       sample_rows['BusCount'] + sample_rows['TruckCount']).tolist()

    # Fixed-time baseline: every direction always gets an equal share, ignoring demand
    fixed_green = [TOTAL_CYCLE / 4] * 4
    fixed_waits.append(weighted_avg_wait(fixed_green, vehicle_counts))

    # Our adaptive system: green time depends on predicted congestion
    adaptive_green = adaptive_green_times(predictions)
    adaptive_waits.append(weighted_avg_wait(adaptive_green, vehicle_counts))

avg_fixed = sum(fixed_waits) / N_TRIALS
avg_adaptive = sum(adaptive_waits) / N_TRIALS
improvement = (avg_fixed - avg_adaptive) / avg_fixed * 100

print(f"Simulated {N_TRIALS} random 4-direction junction scenarios, sampled from real traffic data.")
print(f"Average wait time — Fixed-time signals:  {avg_fixed:.2f} seconds")
print(f"Average wait time — Our Adaptive system:  {avg_adaptive:.2f} seconds")
print(f"Improvement: {improvement:.1f}% reduction in average waiting time")

# ---- Chart 1: Bar chart comparison ----
plt.figure(figsize=(6, 5))
bars = plt.bar(["Fixed-Time\nSignals", "Our Adaptive\nAI System"],
                [avg_fixed, avg_adaptive], color=["#d8462f", "#1d9e75"])
plt.ylabel("Average Wait Time (seconds)")
plt.title(f"Average Vehicle Wait Time\n({improvement:.1f}% reduction with adaptive system)")
for bar in bars:
    h = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2, h + 0.5, f"{h:.1f}s", ha='center', fontweight='bold')
plt.tight_layout()
plt.savefig(os.path.join(BASE_DIR, "..", "outputs_plots", "wait_time_comparison.png"), dpi=150)
print("\nSaved chart: outputs_plots/wait_time_comparison.png")
# ============================================================
# SECOND SIMULATION: specifically under imbalanced/congested conditions
# ============================================================
print("\n" + "=" * 60)
print("Now simulating IMBALANCED scenarios (one direction much busier)")
print("=" * 60)

# Sort the dataset by total vehicle count, so we can deliberately pick
# high-traffic rows for one direction and low-traffic rows for others —
# this simulates a realistic rush-hour scenario, not randomness.
df['TotalVehicles'] = df['CarCount'] + df['BikeCount'] + df['BusCount'] + df['TruckCount']
busy_rows = df.nlargest(150, 'TotalVehicles')   # the 150 busiest real recorded moments
quiet_rows = df.nsmallest(150, 'TotalVehicles')  # the 150 quietest real recorded moments

fixed_waits_congested = []
adaptive_waits_congested = []

for trial in range(N_TRIALS):
    # One direction gets a genuinely busy real moment; the other 3 get quiet real moments
    busy_direction = busy_rows.sample(1, random_state=trial)
    quiet_directions = quiet_rows.sample(3, random_state=trial + 1000)
    sample_rows = pd.concat([busy_direction, quiet_directions])

    predictions = [predict_row(sample_rows.iloc[[i]][features]) for i in range(len(sample_rows))]
    vehicle_counts = sample_rows['TotalVehicles'].tolist()

    fixed_green = [TOTAL_CYCLE / 4] * 4
    fixed_waits_congested.append(weighted_avg_wait(fixed_green, vehicle_counts))

    adaptive_green = adaptive_green_times(predictions)
    adaptive_waits_congested.append(weighted_avg_wait(adaptive_green, vehicle_counts))

avg_fixed_c = sum(fixed_waits_congested) / N_TRIALS
avg_adaptive_c = sum(adaptive_waits_congested) / N_TRIALS
improvement_c = (avg_fixed_c - avg_adaptive_c) / avg_fixed_c * 100

print(f"Average wait time — Fixed-time signals:   {avg_fixed_c:.2f} seconds")
print(f"Average wait time — Our Adaptive system:   {avg_adaptive_c:.2f} seconds")
print(f"Improvement under congestion: {improvement_c:.1f}% reduction in average waiting time")

# ---- Chart 3: Side-by-side comparison of BOTH scenarios ----
plt.figure(figsize=(8, 5))
x = ["Typical\n(Random Mix)", "Congested\n(Imbalanced)"]
fixed_vals = [avg_fixed, avg_fixed_c]
adaptive_vals = [avg_adaptive, avg_adaptive_c]

x_pos = range(len(x))
width = 0.35
plt.bar([p - width/2 for p in x_pos], fixed_vals, width, label="Fixed-Time", color="#d8462f")
plt.bar([p + width/2 for p in x_pos], adaptive_vals, width, label="Adaptive AI", color="#1d9e75")
plt.xticks(list(x_pos), x)
plt.ylabel("Average Wait Time (seconds)")
plt.title("Adaptive vs Fixed-Time Signals: Typical vs Congested Conditions")
plt.legend()
for i, (f, a) in enumerate(zip(fixed_vals, adaptive_vals)):
    plt.text(i - width/2, f + 0.5, f"{f:.1f}s", ha='center', fontsize=9)
    plt.text(i + width/2, a + 0.5, f"{a:.1f}s", ha='center', fontsize=9)
plt.tight_layout()
plt.savefig(os.path.join(BASE_DIR, "..", "outputs_plots", "wait_time_typical_vs_congested.png"), dpi=150)
print("\nSaved chart: outputs_plots/wait_time_typical_vs_congested.png")

# ---- Chart 2: Per-trial comparison (shows consistency, not just average) ----
plt.figure(figsize=(9, 5))
plt.plot(fixed_waits, label="Fixed-Time", color="#d8462f", alpha=0.7)
plt.plot(adaptive_waits, label="Adaptive AI", color="#1d9e75", alpha=0.7)
plt.xlabel("Simulated Scenario #")
plt.ylabel("Average Wait Time (seconds)")
plt.title("Wait Time Across 300 Random Traffic Scenarios")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(BASE_DIR, "..", "outputs_plots", "wait_time_trials.png"), dpi=150)
print("Saved chart: outputs_plots/wait_time_trials.png")
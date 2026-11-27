import pandas as pd
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.metrics import precision_recall_curve, average_precision_score
from sklearn.preprocessing import label_binarize

# 1. Load model and saved encoders
model = joblib.load("best_model.pkl")
target_encoder = joblib.load("target_encoder.pkl")
features = joblib.load("feature_list.pkl")
day_encoder = joblib.load("day_encoder.pkl")

print("Model:", type(model).__name__)

# 2. Load and prepare dataset
df = pd.read_csv("../data/Traffic.csv")
df["Hour"] = pd.to_datetime(df["Time"]).dt.hour
df["DayOfWeek_num"] = day_encoder.transform(df["Day of the week"])

X = df[features]
y = target_encoder.transform(df["Traffic Situation"])

# 3. Recreate the test split used during training
_, X_test, _, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 4. Get probabilities and binarize labels
probabilities = model.predict_proba(X_test)
classes = model.classes_
y_test_binary = label_binarize(y_test, classes=classes)

# 5. Compute micro-averaged Precision-Recall curve (combines all classes into ONE line)
precision, recall, _ = precision_recall_curve(
    y_test_binary.ravel(),        # flattens all classes together
    probabilities.ravel()
)

overall_ap = average_precision_score(
    y_test_binary,
    probabilities,
    average="micro"
)

# 6. Plot the single combined curve
fig, ax = plt.subplots(figsize=(10, 7))

ax.step(
    recall,
    precision,
    where="post",
    linewidth=2.5,
    color="#1c7293",
    label=f"Overall (Micro-avg AP = {overall_ap:.3f})"
)

ax.set_xlabel("Recall", fontsize=13)
ax.set_ylabel("Precision", fontsize=13)
ax.set_title(f"Precision-Recall Curve ({type(model).__name__})", fontsize=15)
ax.set_xlim(0, 1)
ax.set_ylim(0.6, 1.01)
ax.grid(True, linestyle="--", alpha=0.4)
ax.legend(loc="lower left")
fig.tight_layout()

# 7. Save graph
filename = "Best_Model_Precision_Recall_Curve.png"
fig.savefig(filename, dpi=300, bbox_inches="tight")
plt.close(fig)

print("Saved graph:", filename)
print("Test samples:", len(y_test))
print("Probability shape:", probabilities.shape)
print("Graph location: ml_models/" + filename)
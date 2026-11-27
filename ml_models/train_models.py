import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report
)
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
import joblib

# ---------- Load data ----------
df = pd.read_csv("../data/Traffic.csv")

# ---------- Feature engineering ----------
# Convert "12:00:00 AM" style text into just the hour (0-23) as a number
df['Hour'] = pd.to_datetime(df['Time']).dt.hour

# Convert day names ("Monday", "Tuesday"...) into numbers (0-6)
day_encoder = LabelEncoder()
df['DayOfWeek_num'] = day_encoder.fit_transform(df['Day of the week'])

# ---------- Select features (inputs) and target (output) ----------
FEATURES = ['Hour', 'Date', 'DayOfWeek_num', 'CarCount', 'BikeCount', 'BusCount', 'TruckCount']
TARGET = 'Traffic Situation'

X = df[FEATURES]

target_encoder = LabelEncoder()
y = target_encoder.fit_transform(df[TARGET])   # low/normal/high/heavy -> 0/1/2/3
print("Classes:", list(target_encoder.classes_))

# ---------- Train/test split ----------
# stratify=y keeps the same class proportions in both train and test sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ---------- Train and compare 3 models ----------
models = {
    "RandomForest": RandomForestClassifier(n_estimators=200, max_depth=10, random_state=42),
    "XGBoost": XGBClassifier(n_estimators=200, max_depth=5, learning_rate=0.1, eval_metric='mlogloss', random_state=42),
    "LightGBM": LGBMClassifier(n_estimators=200, max_depth=5, learning_rate=0.1, random_state=42, verbose=-1),
}


results = {}
trained = {}
metrics_results = {}

for name, model in models.items():
    # Train the model
    model.fit(X_train, y_train)

    # Predict traffic classes
    preds = model.predict(X_test)

    # Get class probabilities for ROC-AUC
    probabilities = model.predict_proba(X_test)

    # Calculate five metrics
    accuracy = accuracy_score(y_test, preds)
    precision = precision_score(
        y_test, preds, average="weighted", zero_division=0
    )
    recall = recall_score(
        y_test, preds, average="weighted", zero_division=0
    )
    f1 = f1_score(
        y_test, preds, average="weighted", zero_division=0
    )
    roc_auc = roc_auc_score(
        y_test, probabilities, multi_class="ovr", average="weighted"
    )

    # Store results
    metrics_results[name] = {
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1-Score": f1,
        "ROC-AUC": roc_auc
    }

    results[name] = f1
    trained[name] = model

    print(f"\n{'=' * 40}")
    print(f"Model: {name}")
    print(f"Accuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1-Score:  {f1:.4f}")
    print(f"ROC-AUC:   {roc_auc:.4f}")

    print("\nClassification Report:")
    print(classification_report(
        y_test,
        preds,
        labels=range(len(target_encoder.classes_)),
        target_names=target_encoder.classes_,
        zero_division=0
    ))

# Compare all models in one table
metrics_df = pd.DataFrame(metrics_results).T
print("\nFINAL MODEL COMPARISON")
print(metrics_df.round(4))

# Save the comparison results
metrics_df.to_csv("model_metrics.csv")

# Select the best model based on weighted F1-score
best_name = max(results, key=results.get)
best_model = trained[best_name]

print(f"\nBest model based on F1-score: {best_name}")

# Save the model and encoders
joblib.dump(best_model, "best_model.pkl")
joblib.dump(target_encoder, "target_encoder.pkl")
joblib.dump(day_encoder, "day_encoder.pkl")
joblib.dump(FEATURES, "feature_list.pkl")

print("Saved model files and model_metrics.csv")

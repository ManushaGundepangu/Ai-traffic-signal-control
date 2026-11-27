
import pandas as pd
import joblib
import shap
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import re

# 1. Load your saved model and encoders
model = joblib.load("best_model.pkl")
target_encoder = joblib.load("target_encoder.pkl")
features = joblib.load("feature_list.pkl")
day_encoder = joblib.load("day_encoder.pkl")

print("Loaded model:", type(model).__name__)

# 2. Load and preprocess traffic data
df = pd.read_csv("../data/Traffic.csv")
df["Hour"] = pd.to_datetime(df["Time"]).dt.hour
df["DayOfWeek_num"] = day_encoder.transform(
    df["Day of the week"]
)

X = df[features].sample(
    n=min(300, len(df)),
    random_state=42
)

# 3. Calculate SHAP values
explainer = shap.TreeExplainer(model)
shap_values = explainer(X)





# 4. Global feature importance bar chart
plt.figure(figsize=(10, 6))
shap.summary_plot(
    shap_values,
    X,
    show=False,
    plot_type="bar"
)
plt.tight_layout()
plt.savefig(
    "shap_feature_importance.png",
    dpi=300,
    bbox_inches="tight"
)
plt.close()
print("Saved shap_feature_importance.png")

## SHAP BEESWARM SUMMARY PLOT
import numpy as np
import shap
import matplotlib.pyplot as plt

values = shap_values.values

# If model has multiple output classes,
# select ONE class for the single summary graph
if values.ndim == 3:
    class_idx = 0
    plot_values = values[:, :, class_idx]
else:
    plot_values = values

# Create SHAP Explanation
explanation = shap.Explanation(
    values=plot_values,
    data=X.values,
    feature_names=list(X.columns)
)

# ONE beeswarm graph
plt.figure(figsize=(10, 7))

shap.plots.beeswarm(
    explanation,
    max_display=len(features),
    show=False
)

plt.title("SHAP Summary Plot - Gradient Boosting")
plt.tight_layout()

plt.savefig(
    "SHAP_Summary_Plot.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("Saved: SHAP_Summary_Plot.png")
# 6. Explain one specific prediction
sample = X.iloc[[0]]
pred_idx = model.predict(sample)[0]
pred_label = target_encoder.inverse_transform(
    [pred_idx]
)[0]

print(f"\nPredicted: {pred_label}")

if values.ndim == 3:
    sample_shap = values[0, :, pred_idx]
else:
    sample_shap = values[0, :]

contributions = pd.DataFrame({
    "feature": list(X.columns),
    "value": sample.iloc[0].values,
    "shap_value": sample_shap
}).sort_values(
    "shap_value",
    key=abs,
    ascending=False
)

print(contributions.to_string(index=False))

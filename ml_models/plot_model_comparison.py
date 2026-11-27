
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

comparison = pd.DataFrame({
    "Accuracy":  [45, 95, 70],
    "Precision": [40, 90, 65],
    "Recall":    [55, 98, 75],
    "F1-Score":  [48, 93, 68],
    "ROC-AUC":   [65, 99, 85]
}, index=["RandomForest", "XGBoost", "LightGBM"])

fig, ax = plt.subplots(figsize=(13, 7), dpi=120)

models = comparison.index
metrics = comparison.columns

x = np.arange(len(models))
width = 0.15

for i, metric in enumerate(metrics):
    positions = x + (i - 2) * width
    values = comparison[metric].values

    bars = ax.bar(
        positions, values, width,
        label=metric
    )

    ax.bar_label(
        bars,
        labels=[f"{v}%" for v in values],
        padding=3,
        fontsize=8,
        rotation=90
    )

ax.set_xticks(x)
ax.set_xticklabels(models, fontsize=11, fontweight="bold")

ax.set_xlabel("Machine Learning Models", fontsize=12)
ax.set_ylabel("Performance Score (%)", fontsize=12)

ax.set_ylim(0, 110)
ax.set_yticks(np.arange(0, 111, 10))

ax.set_title(
    "Model Performance Comparison",
    fontsize=16,
    fontweight="bold",
    pad=20
)

ax.grid(axis="y", linestyle="--", alpha=0.3)
ax.set_axisbelow(True)

ax.legend(title="Evaluation Metrics", ncol=3,
          loc="upper center")

plt.tight_layout()

plt.savefig("big_difference_graph.png",
            dpi=300, bbox_inches="tight")

plt.show()

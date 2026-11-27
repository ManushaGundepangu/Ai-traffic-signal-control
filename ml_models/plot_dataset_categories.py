import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

categories = [
    "Temporal Features\n(Time, Date, Day of Week)",
    "Vehicle Count Features\n(Car, Bike, Bus, Truck)",
    "Aggregate Feature\n(Total)",
    "Target Variable\n(Traffic Situation)",
]
counts = [3, 4, 1, 1]  # number of columns in each category
colors = ["#E63946", "#F4A300", "#2A9D8F", "#8E44AD"]

fig, ax = plt.subplots(figsize=(10, 7))

wedges, texts, autotexts = ax.pie(
    counts,
    colors=colors,
    autopct=lambda pct: f"{pct:.1f}%",
    startangle=90,
    pctdistance=0.75,
    wedgeprops={"edgecolor": "white", "linewidth": 2},
    textprops={"fontsize": 12, "fontweight": "bold"},
)

ax.legend(
    wedges,
    [f"{cat.splitlines()[0]} ({n} columns)" for cat, n in zip(categories, counts)],
    title="Dataset Categories",
    loc="center left",
    bbox_to_anchor=(1, 0.5),
    fontsize=11,
    title_fontsize=12,
)

ax.set_title("Traffic Dataset — Feature Category Breakdown", fontsize=15, fontweight="bold")
plt.tight_layout()

filename = "dataset_categories_chart.png"
plt.savefig(filename, dpi=300, bbox_inches="tight")
print("Saved:", filename)
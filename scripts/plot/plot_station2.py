
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

PROJECT_DIR = Path(__file__).resolve().parents[2]
FIGURES_DIR = PROJECT_DIR / "figures" / "station2"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

# Per-class TEST accuracy from completed evaluations
classes = [
    "advertisement",
    "budget",
    "email",
    "file-folder",
    "form",
    "handwritten",
    "invoice",
    "letter",
    "memo",
    "news-article",
    "presentation",
    "questionnaire",
    "resume",
    "scientific-publication",
    "scientific-report",
    "specification",
]

baseline = [
    78.00, 62.50, 88.50, 90.00,
    38.00, 90.00, 57.50, 73.00,
    72.50, 85.00, 69.00, 68.00,
    86.00, 74.87, 30.00, 79.50,
]

kd = [
    81.00, 76.50, 94.00, 91.00,
    56.00, 90.50, 75.00, 79.50,
    68.00, 89.50, 73.00, 58.50,
    87.50, 76.88, 45.00, 82.50,
]

# Figure 1: Per-class test accuracy
x = np.arange(len(classes))
width = 0.35

fig, ax = plt.subplots(figsize=(15, 6))

ax.bar(
    x - width / 2,
    baseline,
    width,
    label="Student Baseline",
)

ax.bar(
    x + width / 2,
    kd,
    width,
    label="Student + KD",
)

ax.set_ylabel("Test Accuracy (%)")
ax.set_xlabel("Document Category")
ax.set_title("Per-Class Test Accuracy — Station 2")

ax.set_xticks(x)
ax.set_xticklabels(classes, rotation=45, ha="right")
ax.set_ylim(0, 105)

ax.legend()
ax.grid(axis="y", alpha=0.25)

ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

fig.tight_layout()

fig.savefig(
    FIGURES_DIR / "per_class_accuracy.pdf",
    bbox_inches="tight",
)
fig.savefig(
    FIGURES_DIR / "per_class_accuracy.png",
    dpi=300,
    bbox_inches="tight",
)

plt.close(fig)

# Figure 2: Overall test accuracy
names = [
    "Teacher\nViT-B/16 + LoRA",
    "Student\nBaseline",
    "Student\nKnowledge Distillation",
]

accuracies = [70.77, 71.40, 76.52]

fig, ax = plt.subplots(figsize=(8, 4))

bars = ax.bar(names, accuracies)

for bar, value in zip(bars, accuracies):
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        value + 1,
        f"{value:.2f}%",
        ha="center",
    )

ax.set_ylabel("Test Accuracy (%)")
ax.set_title("Overall Test Accuracy")
ax.set_ylim(0, 90)
ax.grid(axis="y", alpha=0.25)

ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

fig.tight_layout()

fig.savefig(
    FIGURES_DIR / "overall_accuracy.pdf",
    bbox_inches="tight",
)
fig.savefig(
    FIGURES_DIR / "overall_accuracy.png",
    dpi=300,
    bbox_inches="tight",
)

plt.close(fig)

print("Figures saved to:", FIGURES_DIR)

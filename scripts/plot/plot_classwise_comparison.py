
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from scripts.data_pipeline.prepare_vit_dataset import test_dataset


ROOT = Path(__file__).resolve().parents[2]

OUTPUT_DIR = ROOT / "figures" / "station2"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CLASSES = list(test_dataset.classes)

FILES = {
    "Teacher (ViT-B/16 + LoRA)": (
        ROOT / "results/vit_lora_r8/test/confusion_matrix.csv"
    ),
    "Student Baseline": (
        ROOT / "results/student_baseline/test/confusion_matrix.csv"
    ),
    "Student KD": (
        ROOT / "results/student_kd/test/confusion_matrix.csv"
    ),
}


def load_confusion_matrix(name, path):
    if name.startswith("Teacher"):
        df = pd.read_csv(path, index_col=0)

        assert list(df.index) == CLASSES
        assert list(df.columns) == CLASSES

    else:
        df = pd.read_csv(path, header=None)

    matrix = df.to_numpy(dtype=np.int64)

    assert matrix.shape == (len(CLASSES), len(CLASSES))
    assert matrix.sum() == len(test_dataset)

    return matrix


def classwise_accuracy(matrix):
    class_totals = matrix.sum(axis=1)

    assert np.all(class_totals > 0)

    return (
        np.diag(matrix) / class_totals * 100
    )


accuracies = {}

for name, path in FILES.items():
    matrix = load_confusion_matrix(name, path)
    accuracies[name] = classwise_accuracy(matrix)

teacher = accuracies["Teacher (ViT-B/16 + LoRA)"]
baseline = accuracies["Student Baseline"]
kd = accuracies["Student KD"]

gain = kd - baseline

# Save complete numeric results
table = pd.DataFrame({
    "class": CLASSES,
    "teacher_accuracy": teacher,
    "baseline_accuracy": baseline,
    "kd_accuracy": kd,
    "kd_minus_baseline_pp": gain,
})

table.to_csv(
    OUTPUT_DIR / "classwise_comparison.csv",
    index=False,
    float_format="%.4f",
)


# --------------------------------------------------
# Figure 1: Three-model classwise comparison
# --------------------------------------------------

y = np.arange(len(CLASSES))
height = 0.25

fig, ax = plt.subplots(figsize=(11, 9))

ax.barh(
    y - height,
    teacher,
    height,
    label="Teacher (ViT-B/16 + LoRA)",
)

ax.barh(
    y,
    baseline,
    height,
    label="Student Baseline",
)

ax.barh(
    y + height,
    kd,
    height,
    label="Student KD",
)

ax.set_yticks(y)
ax.set_yticklabels(CLASSES)
ax.invert_yaxis()

ax.set_xlim(0, 100)
ax.set_xlabel("Test Accuracy (%)")
ax.set_title("Class-wise Test Accuracy Across Three Models")

ax.legend(loc="lower right")
ax.grid(axis="x", alpha=0.25)
ax.set_axisbelow(True)

fig.tight_layout()

fig.savefig(
    OUTPUT_DIR / "classwise_three_models.pdf",
    bbox_inches="tight",
)

fig.savefig(
    OUTPUT_DIR / "classwise_three_models.png",
    dpi=300,
    bbox_inches="tight",
)

plt.close(fig)


# --------------------------------------------------
# Figure 2: KD gain over baseline
# --------------------------------------------------

order = np.argsort(gain)
sorted_gain = gain[order]
sorted_classes = [CLASSES[i] for i in order]

fig, ax = plt.subplots(figsize=(10, 8))

colors = [
    "#2E8B57" if value >= 0 else "#C0392B"
    for value in sorted_gain
]

bars = ax.barh(
    sorted_classes,
    sorted_gain,
    color=colors,
)

ax.axvline(0, color="black", linewidth=1)

ax.set_xlabel("KD - Baseline (percentage points)")
ax.set_title("Effect of Knowledge Distillation by Class")
ax.grid(axis="x", alpha=0.25)
ax.set_axisbelow(True)

for bar, value in zip(bars, sorted_gain):
    ax.text(
        value + (0.5 if value >= 0 else -0.5),
        bar.get_y() + bar.get_height() / 2,
        f"{value:+.1f}",
        va="center",
        ha="left" if value >= 0 else "right",
        fontsize=8,
    )

ax.set_xlim(
    min(-12, float(sorted_gain.min()) - 3),
    max(20, float(sorted_gain.max()) + 3),
)

fig.tight_layout()

fig.savefig(
    OUTPUT_DIR / "classwise_kd_gain.pdf",
    bbox_inches="tight",
)

fig.savefig(
    OUTPUT_DIR / "classwise_kd_gain.png",
    dpi=300,
    bbox_inches="tight",
)

plt.close(fig)


# --------------------------------------------------
# Print scientific summary
# --------------------------------------------------

print("\nClass-wise comparison:")
print(table.to_string(index=False, float_format=lambda x: f"{x:.2f}"))

print("\nKD improved:", int(np.sum(gain > 0)), "classes")
print("KD declined:", int(np.sum(gain < 0)), "classes")
print("KD unchanged:", int(np.sum(gain == 0)), "classes")

print("\nLargest improvements:")
print(
    table.nlargest(
        5, "kd_minus_baseline_pp"
    )[["class", "kd_minus_baseline_pp"]].to_string(index=False)
)

print("\nLargest declines:")
print(
    table.nsmallest(
        5, "kd_minus_baseline_pp"
    )[["class", "kd_minus_baseline_pp"]].to_string(index=False)
)

print("\nSaved figures and CSV to:", OUTPUT_DIR)

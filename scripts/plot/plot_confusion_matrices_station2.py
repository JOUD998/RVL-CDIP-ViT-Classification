
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

ROOT = Path(__file__).resolve().parents[2]

OUTPUT_DIR = ROOT / "figures" / "station2"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CLASS_NAMES = [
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

MODELS = [
    {
        "name": "Teacher — ViT-B/16 + LoRA (r=8)",
        "folder": "vit_lora_r8",
        "filename": "confusion_matrix_teacher",
        "format": "labeled",
    },
    {
        "name": "Student — Baseline",
        "folder": "student_baseline",
        "filename": "confusion_matrix_baseline",
        "format": "numeric",
    },
    {
        "name": "Student — Knowledge Distillation",
        "folder": "student_kd",
        "filename": "confusion_matrix_kd",
        "format": "numeric",
    },
]


def load_confusion_matrix(model):
    input_path = (
        ROOT
        / "results"
        / model["folder"]
        / "test"
        / "confusion_matrix.csv"
    )

    if not input_path.exists():
        raise FileNotFoundError(
            f"Confusion matrix not found: {input_path}"
        )

    if model["format"] == "labeled":
        cm = pd.read_csv(input_path, index_col=0)

        cm.index = cm.index.map(str)
        cm.columns = cm.columns.map(str)

        if list(cm.index) != list(cm.columns):
            raise ValueError(
                "Teacher CSV row and column labels differ."
            )

        if list(cm.index) != CLASS_NAMES:
            raise ValueError(
                "Teacher class order does not match CLASS_NAMES."
            )

    else:
        cm = pd.read_csv(input_path, header=None)

        if cm.shape != (len(CLASS_NAMES), len(CLASS_NAMES)):
            raise ValueError(
                f"Expected a 16x16 matrix, got {cm.shape}"
            )

        cm.index = CLASS_NAMES
        cm.columns = CLASS_NAMES

    cm = cm.apply(pd.to_numeric)

    if cm.isna().any().any():
        raise ValueError("Confusion matrix contains NaN values.")

    if (cm.to_numpy() < 0).any():
        raise ValueError("Confusion matrix contains negative values.")

    return cm


def plot_confusion_matrix(model):
    cm = load_confusion_matrix(model)

    cm_percent = cm.div(
        cm.sum(axis=1),
        axis=0,
    ).fillna(0) * 100

    fig, ax = plt.subplots(figsize=(12, 10))

    sns.heatmap(
        cm_percent,
        cmap="Blues",
        vmin=0,
        vmax=100,
        annot=False,
        square=True,
        linewidths=0.2,
        cbar_kws={"label": "Percentage (%)"},
        ax=ax,
    )

    # Display per-class accuracy on the diagonal
    for i in range(len(cm)):
        value = cm_percent.iloc[i, i]

        ax.text(
            i + 0.5,
            i + 0.5,
            f"{value:.0f}%",
            ha="center",
            va="center",
            fontsize=9,
            fontweight="bold",
            color="white" if value >= 55 else "black",
        )

    ax.set_xlabel("Predicted class", fontsize=12)
    ax.set_ylabel("True class", fontsize=12)

    ax.set_title(
        model["name"] + " — Test Set",
        fontsize=14,
    )

    ax.tick_params(axis="x", labelrotation=55)
    ax.tick_params(axis="y", labelrotation=0)

    plt.setp(
        ax.get_xticklabels(),
        ha="right",
        rotation_mode="anchor",
    )

    fig.tight_layout()

    pdf_path = OUTPUT_DIR / (model["filename"] + ".pdf")
    png_path = OUTPUT_DIR / (model["filename"] + ".png")

    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(png_path, dpi=300, bbox_inches="tight")

    plt.close(fig)

    total = cm.to_numpy().sum()
    accuracy = cm.to_numpy().trace() / total * 100

    print(f"\nModel: {model['name']}")
    print(f"Classes: {len(cm)}")
    print(f"Test images: {total}")
    print(f"Test accuracy: {accuracy:.2f}%")
    print(f"Saved PDF: {pdf_path}")
    print(f"Saved PNG: {png_path}")


if __name__ == "__main__":
    for model in MODELS:
        plot_confusion_matrix(model)

    print("\nAll confusion matrices generated successfully.")

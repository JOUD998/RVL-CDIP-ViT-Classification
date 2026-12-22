
import json
import random
from pathlib import Path

import matplotlib.pyplot as plt
import timm
import torch
from PIL import Image
from torch.utils.data import DataLoader

from scripts.data_pipeline.prepare_vit_dataset import test_dataset


# --------------------------------------------------
# Configuration
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[2]

OUTPUT_DIR = ROOT / "figures" / "station2"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_NAME = "vit_tiny_patch16_224.augreg_in21k_ft_in1k"

NUM_CLASSES = 16
BATCH_SIZE = 8
SEED = 42

DEVICE = torch.device(
    "mps" if torch.backends.mps.is_available() else "cpu"
)

CLASSES = list(test_dataset.classes)

# Preserve test dataset order so predictions can be
# matched to their original labels and image paths.
loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
)


# --------------------------------------------------
# Load models
# --------------------------------------------------

def load_model(experiment):

    # Reconstruct the student architecture and load
    # the checkpoint for the requested experiment.
    checkpoint = ROOT / "checkpoints" / experiment / "best.pth"

    model = timm.create_model(
        MODEL_NAME,
        pretrained=False,
        num_classes=NUM_CLASSES,
    )

    state_dict = torch.load(
        checkpoint,
        map_location="cpu",
        weights_only=True,
    )

    model.load_state_dict(state_dict, strict=True)
    model = model.to(DEVICE)
    model.eval()

    return model


# --------------------------------------------------
# Generate predictions
# --------------------------------------------------

def get_predictions(model):
    predictions = []

    # Generate class predictions for the complete
    # test set without computing gradients.
    with torch.inference_mode():
        for images, _ in loader:
            images = images.to(DEVICE)

            logits = model(images)

            predictions.extend(
                logits.argmax(dim=1).cpu().tolist()
            )

    return predictions


print("Device:", DEVICE)
print("Test images:", len(test_dataset))

# Evaluate the baseline and KD students sequentially
# to reduce memory usage on the available hardware.
baseline_model = load_model("student_baseline")
baseline_predictions = get_predictions(baseline_model)

del baseline_model

if DEVICE.type == "mps":
    torch.mps.empty_cache()

kd_model = load_model("student_kd")
kd_predictions = get_predictions(kd_model)

del kd_model

if DEVICE.type == "mps":
    torch.mps.empty_cache()


# --------------------------------------------------
# Verify accuracy
# --------------------------------------------------

targets = list(test_dataset.targets)

assert len(targets) == len(baseline_predictions)
assert len(targets) == len(kd_predictions)

# Recalculate accuracy from the predictions to verify
# consistency with the previously reported test results.
baseline_accuracy = (
    sum(
        p == y
        for p, y in zip(baseline_predictions, targets)
    )
    / len(targets) * 100
)

kd_accuracy = (
    sum(
        p == y
        for p, y in zip(kd_predictions, targets)
    )
    / len(targets) * 100
)

print(f"Baseline test accuracy: {baseline_accuracy:.2f}%")
print(f"KD test accuracy: {kd_accuracy:.2f}%")

assert abs(baseline_accuracy - 71.40) < 0.01
assert abs(kd_accuracy - 76.52) < 0.01


# --------------------------------------------------
# Categorize predictions
# --------------------------------------------------

# Group test images according to whether distillation
# corrects an error, preserves an error, or introduces one.
categories = {
    "KD corrects baseline": [],
    "Both incorrect": [],
    "Baseline correct, KD incorrect": [],
}

for i, true_label in enumerate(targets):
    baseline_correct = baseline_predictions[i] == true_label
    kd_correct = kd_predictions[i] == true_label

    if not baseline_correct and kd_correct:
        categories["KD corrects baseline"].append(i)

    elif not baseline_correct and not kd_correct:
        categories["Both incorrect"].append(i)

    elif baseline_correct and not kd_correct:
        categories["Baseline correct, KD incorrect"].append(i)


# --------------------------------------------------
# Select six examples from six distinct classes
# --------------------------------------------------

# Use a fixed seed to make the example selection reproducible.
rng = random.Random(SEED)

# Shuffle deterministically within each category.
shuffled_categories = {
    category: rng.sample(indices, len(indices))
    for category, indices in categories.items()
}

category_names = list(categories.keys())

# Find two examples per category, with no repeated true class.
# Backtracking ensures we do not get stuck because of an early choice.

def choose_examples(category_index, selected, used_classes):
    if category_index == len(category_names):
        return selected

    category = category_names[category_index]
    candidates = shuffled_categories[category]

    available = [
        index
        for index in candidates
        if targets[index] not in used_classes
    ]

    # First choose one candidate, then another from a different class.
    for pos, first in enumerate(available):
        first_class = targets[first]

        for second in available[pos + 1:]:
            second_class = targets[second]

            if second_class == first_class:
                continue

            result = choose_examples(
                category_index + 1,
                selected + [
                    (category, first),
                    (category, second),
                ],
                used_classes | {
                    first_class,
                    second_class,
                },
            )

            if result is not None:
                return result

    return None


selected = choose_examples(
    category_index=0,
    selected=[],
    used_classes=set(),
)

if selected is None or len(selected) != 6:
    raise RuntimeError(
        "Could not select six examples from distinct classes."
    )

assert len({
    targets[index]
    for _, index in selected
}) == 6

# Print the number of eligible examples in each outcome
# category and the six selected prediction comparisons.
for category, indices in categories.items():
    print(f"{category}: {len(indices)} candidates")

print("\nSelected examples:")

for category, index in selected:
    print(
        f"{category} | "
        f"Index: {index} | "
        f"True: {CLASSES[targets[index]]} | "
        f"Baseline: {CLASSES[baseline_predictions[index]]} | "
        f"KD: {CLASSES[kd_predictions[index]]}"
    )


# --------------------------------------------------
# Plot examples
# --------------------------------------------------

# Arrange the six examples into three rows,
# with one row for each prediction outcome category.
fig, axes = plt.subplots(
    nrows=3,
    ncols=2,
    figsize=(10, 13),
)

metadata = []

for row, category in enumerate(category_names):
    examples = [
        index
        for selected_category, index in selected
        if selected_category == category
    ]

    for col, index in enumerate(examples):
        ax = axes[row, col]

        image_path, _ = test_dataset.samples[index]
        image_path = Path(image_path)

        # Display the original test image alongside
        # its ground-truth and both student predictions.
        with Image.open(image_path) as image:
            ax.imshow(image.convert("RGB"))

        true_name = CLASSES[targets[index]]
        baseline_name = CLASSES[baseline_predictions[index]]
        kd_name = CLASSES[kd_predictions[index]]

        ax.set_title(
            f"True: {true_name}\n"
            f"Baseline: {baseline_name}\n"
            f"KD: {kd_name}",
            fontsize=10,
            pad=10,
        )

        ax.axis("off")

        # Save the source image path and predictions
        # to make each plotted example traceable.
        try:
            relative_path = str(image_path.relative_to(ROOT))
        except ValueError:
            relative_path = str(image_path)

        metadata.append({
            "category": category,
            "test_index": index,
            "image_path": relative_path,
            "true_label": true_name,
            "baseline_prediction": baseline_name,
            "kd_prediction": kd_name,
        })

# Add one row label per outcome category.
row_labels = [
    "KD corrects baseline",
    "Both models incorrect",
    "Baseline correct, KD incorrect",
]

for row, label in enumerate(row_labels):
    axes[row, 0].text(
        -0.08,
        0.5,
        label,
        transform=axes[row, 0].transAxes,
        rotation=90,
        va="center",
        ha="right",
        fontsize=10,
        fontweight="bold",
    )

fig.suptitle(
    "Qualitative Comparison of Student Predictions",
    fontsize=15,
    y=0.995,
)

fig.tight_layout(
    rect=[0.06, 0.02, 1, 0.975],
    h_pad=2.5,
    w_pad=1.5,
)


# --------------------------------------------------
# Save outputs
# --------------------------------------------------

pdf_path = OUTPUT_DIR / "prediction_examples.pdf"
png_path = OUTPUT_DIR / "prediction_examples.png"
json_path = OUTPUT_DIR / "prediction_examples.json"

# Export the figure as PDF for the report and PNG
# for viewing, while preserving the original layout.
fig.savefig(
    pdf_path,
    bbox_inches="tight",
)

fig.savefig(
    png_path,
    dpi=300,
    bbox_inches="tight",
)

plt.close(fig)

# Store the exact selection method and image metadata
# so the qualitative examples can be reproduced.
with open(json_path, "w", encoding="utf-8") as file:
    json.dump(
        {
            "selection_method": (
                "Deterministic random sampling with seed 42, "
                "two examples per outcome category and "
                "six distinct ground-truth classes."
            ),
            "seed": SEED,
            "examples": metadata,
        },
        file,
        indent=2,
    )

print("\nSaved:")
print(pdf_path)
print(png_path)
print(json_path)

print("\nDONE: Six examples from six distinct classes.")


import csv
import json
from pathlib import Path

import torch
import torch.nn as nn
import timm

from torch.utils.data import DataLoader
from sklearn.metrics import confusion_matrix

from scripts.data_pipeline.prepare_vit_dataset import test_dataset


# --------------------------------------------------
# Configuration
# --------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parents[2]

MODEL_NAME = "vit_tiny_patch16_224.augreg_in21k_ft_in1k"

NUM_CLASSES = 16
BATCH_SIZE = 8

device = torch.device(
    "mps" if torch.backends.mps.is_available() else "cpu"
)

print("Device:", device)

# Evaluate both students on the same test images
# without shuffling to ensure a consistent comparison.
test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
)

print("Test images:", len(test_dataset))


# --------------------------------------------------
# Evaluation
# --------------------------------------------------

def evaluate_model(experiment_name):

    print(f"\nEvaluating: {experiment_name}")

    # Locate the best checkpoint selected during training
    # and create a separate results directory per experiment.
    checkpoint_path = (
        PROJECT_DIR
        / "checkpoints"
        / experiment_name
        / "best.pth"
    )

    output_dir = (
        PROJECT_DIR
        / "results"
        / experiment_name
        / "test"
    )

    output_dir.mkdir(parents=True, exist_ok=True)

    # Reconstruct the ViT-Tiny architecture and restore
    # the trained weights for the selected experiment.
    model = timm.create_model(
        MODEL_NAME,
        pretrained=False,
        num_classes=NUM_CLASSES,
    )

    state_dict = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )

    model.load_state_dict(state_dict, strict=True)

    model = model.to(device)
    model.eval()

    # Use cross-entropy for evaluation of both students,
    # including the student trained with KD.
    criterion = nn.CrossEntropyLoss()

    total_loss = 0.0
    correct = 0
    total = 0

    # Store predictions and ground-truth labels
    # for confusion matrix and class-wise analysis.
    all_labels = []
    all_predictions = []

    # Disable gradient tracking during test evaluation.
    with torch.inference_mode():

        for images, labels in test_loader:

            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)

            loss = criterion(outputs, labels)

            # Weight batch loss by its sample count
            # to obtain the mean loss over all test images.
            total_loss += loss.item() * images.size(0)

            predictions = outputs.argmax(dim=1)

            correct += (predictions == labels).sum().item()
            total += labels.size(0)

            all_labels.extend(labels.cpu().tolist())
            all_predictions.extend(predictions.cpu().tolist())

    accuracy = 100 * correct / total
    average_loss = total_loss / total

    # Rows represent true classes and columns represent
    # predicted classes in the confusion matrix.
    cm = confusion_matrix(
        all_labels,
        all_predictions,
        labels=list(range(NUM_CLASSES)),
    )

    per_class_accuracy = {}

    # Calculate class-wise accuracy from the diagonal
    # and the total number of samples in each row.
    for index, class_name in enumerate(test_dataset.classes):

        class_total = cm[index].sum()

        class_correct = cm[index, index]

        class_accuracy = (
            100 * class_correct / class_total
            if class_total > 0 else 0
        )

        per_class_accuracy[class_name] = round(
            float(class_accuracy), 2
        )

    # Collect overall and class-specific evaluation metrics.
    results = {
        "model": MODEL_NAME,
        "experiment": experiment_name,
        "test_images": total,
        "correct_predictions": correct,
        "test_accuracy_percent": round(accuracy, 2),
        "test_loss": round(average_loss, 4),
        "per_class_accuracy": per_class_accuracy,
    }

    # Save machine-readable results and the confusion matrix
    # for subsequent plots and comparisons.
    with open(output_dir / "results.json", "w") as f:
        json.dump(results, f, indent=4)

    with open(output_dir / "confusion_matrix.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerows(cm.tolist())

    print(f"Test Accuracy: {accuracy:.2f}%")
    print(f"Test Loss: {average_loss:.4f}")

    for class_name, value in per_class_accuracy.items():
        print(f"{class_name}: {value:.2f}%")

    print("Results saved to:", output_dir)


# --------------------------------------------------
# Run both evaluations
# --------------------------------------------------

# Apply the same evaluation procedure to the baseline
# and knowledge-distilled student checkpoints.
evaluate_model("student_baseline")
evaluate_model("student_kd")


import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import timm

from torch.utils.data import DataLoader, Dataset

from scripts.data_pipeline.prepare_vit_dataset import (
    train_dataset,
    validation_dataset,
)


# --------------------------------------------------
# Configuration
# --------------------------------------------------

SEED = 42

MODEL_NAME = "vit_tiny_patch16_224.augreg_in21k_ft_in1k"

NUM_CLASSES = 16
NUM_EPOCHS = 3
BATCH_SIZE = 8
LEARNING_RATE = 0.0001

# Distillation temperature softens class probabilities.
# Alpha controls the contribution of teacher supervision.
TEMPERATURE = 4.0
ALPHA = 0.5

PROJECT_DIR = Path(__file__).resolve().parents[2]

CACHE_PATH = (
    PROJECT_DIR / "results" / "teacher_logits" / "train_logits.pth"
)

CHECKPOINT_DIR = PROJECT_DIR / "checkpoints" / "student_kd"
RESULTS_DIR = PROJECT_DIR / "results" / "student_kd"

CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# Reproducibility
# --------------------------------------------------

# Set random seeds to make the experiment reproducible.
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)


# --------------------------------------------------
# Device
# --------------------------------------------------

device = torch.device(
    "mps" if torch.backends.mps.is_available() else "cpu"
)

print("Device:", device, flush=True)


# --------------------------------------------------
# Load and verify teacher logits
# --------------------------------------------------

# Load the teacher predictions generated in advance.
# Offline caching avoids running the large teacher
# during every student training iteration.
cache = torch.load(
    CACHE_PATH,
    map_location="cpu",
    weights_only=True,
)

teacher_logits = cache["logits"]

# Verify the number of predictions, class ordering,
# and numerical validity of the cached teacher outputs.
assert teacher_logits.shape == (len(train_dataset), NUM_CLASSES)
assert cache["classes"] == train_dataset.classes
assert torch.isfinite(teacher_logits).all()

# Ensure every cached prediction corresponds to the
# correct training image and ground-truth label.
for index, (path, label) in enumerate(train_dataset.samples):
    cached_path, cached_label = cache["samples"][index]

    assert str(path) == cached_path
    assert label == cached_label
    assert label == int(cache["labels"][index])

print("Teacher logits verified!", flush=True)


# --------------------------------------------------
# Dataset with teacher logits
# --------------------------------------------------

# Extend the training dataset to return the cached
# teacher logits alongside each image and label.
class DistillationDataset(Dataset):

    def __init__(self, dataset, logits):
        self.dataset = dataset
        self.logits = logits

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        image, label = self.dataset[index]

        return image, label, self.logits[index]


kd_train_dataset = DistillationDataset(
    train_dataset,
    teacher_logits,
)

# Shuffle complete image-label-logit samples together
# to preserve their correspondence during training.
train_loader = DataLoader(
    kd_train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0,
)

validation_loader = DataLoader(
    validation_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
)

print("Training images:", len(kd_train_dataset))
print("Validation images:", len(validation_dataset))


# --------------------------------------------------
# Student model
# --------------------------------------------------

# Initialize the same pretrained ViT-Tiny architecture
# used in the baseline experiment for a fair comparison.
student = timm.create_model(
    MODEL_NAME,
    pretrained=True,
    num_classes=NUM_CLASSES,
)

student = student.to(device)

# All student parameters remain trainable.
total_params = sum(p.numel() for p in student.parameters())

print("Student parameters:", total_params, flush=True)


# --------------------------------------------------
# Loss and optimizer
# --------------------------------------------------

# Cross-entropy provides supervision from true labels.
ce_loss = nn.CrossEntropyLoss()

optimizer = torch.optim.Adam(
    student.parameters(),
    lr=LEARNING_RATE,
)


# Combine hard-label supervision with soft teacher targets.
def distillation_loss(student_outputs, labels, teacher_outputs):

    # Standard classification loss using ground-truth labels.
    hard_loss = ce_loss(student_outputs, labels)

    # Match temperature-scaled teacher and student
    # distributions using KL divergence.
    # Multiplication by T^2 compensates for gradient
    # scaling introduced by temperature softening.
    soft_loss = F.kl_div(
        F.log_softmax(student_outputs / TEMPERATURE, dim=1),
        F.softmax(teacher_outputs / TEMPERATURE, dim=1),
        reduction="batchmean",
    ) * (TEMPERATURE ** 2)

    # Weighted combination of hard and soft losses:
    # L = (1 - alpha) * CE + alpha * KD
    total_loss = (
        (1 - ALPHA) * hard_loss
        + ALPHA * soft_loss
    )

    return total_loss, hard_loss, soft_loss


# --------------------------------------------------
# Training
# --------------------------------------------------

best_val_accuracy = -1.0
history = []

for epoch in range(NUM_EPOCHS):

    student.train()

    # Track the combined loss and its two components.
    running_loss = 0.0
    running_ce = 0.0
    running_kd = 0.0

    for batch_idx, (images, labels, batch_teacher_logits) in enumerate(
        train_loader
    ):

        images = images.to(device)
        labels = labels.to(device)
        batch_teacher_logits = batch_teacher_logits.to(device)

        optimizer.zero_grad(set_to_none=True)

        outputs = student(images)

        # Calculate the total distillation objective
        # and retain individual losses for monitoring.
        loss, hard_loss, soft_loss = distillation_loss(
            outputs,
            labels,
            batch_teacher_logits,
        )

        # Update the student using both supervision signals.
        loss.backward()
        optimizer.step()

        batch_size = images.size(0)

        running_loss += loss.item() * batch_size
        running_ce += hard_loss.item() * batch_size
        running_kd += soft_loss.item() * batch_size

        if (batch_idx + 1) % 200 == 0:
            print(
                f"Epoch {epoch + 1}/{NUM_EPOCHS} | "
                f"Batch {batch_idx + 1}/{len(train_loader)} | "
                f"Loss: {loss.item():.4f}",
                flush=True,
            )

    # Compute average training losses over all samples.
    train_loss = running_loss / len(kd_train_dataset)
    train_ce = running_ce / len(kd_train_dataset)
    train_kd = running_kd / len(kd_train_dataset)

    # --------------------------------------------------
    # Validation
    # --------------------------------------------------

    # Evaluate classification performance using only
    # ground-truth labels, without teacher supervision.
    student.eval()

    val_loss = 0.0
    correct = 0
    total = 0

    with torch.inference_mode():

        for images, labels in validation_loader:

            images = images.to(device)
            labels = labels.to(device)

            outputs = student(images)

            loss = ce_loss(outputs, labels)

            val_loss += loss.item() * images.size(0)

            predictions = outputs.argmax(dim=1)

            correct += (predictions == labels).sum().item()
            total += labels.size(0)

    val_loss /= total
    val_accuracy = 100 * correct / total

    print(
        f"\nEpoch {epoch + 1}/{NUM_EPOCHS}\n"
        f"Train Loss: {train_loss:.4f}\n"
        f"Train CE Loss: {train_ce:.4f}\n"
        f"Train KD Loss: {train_kd:.4f}\n"
        f"Validation Loss: {val_loss:.4f}\n"
        f"Validation Accuracy: {val_accuracy:.2f}%\n",
        flush=True,
    )

    # --------------------------------------------------
    # Save best checkpoint
    # --------------------------------------------------

    # Select the best student checkpoint based on
    # validation accuracy rather than training loss.
    if val_accuracy > best_val_accuracy:

        best_val_accuracy = val_accuracy

        torch.save(
            student.state_dict(),
            CHECKPOINT_DIR / "best.pth",
        )

        print("New best KD model saved!", flush=True)

    # --------------------------------------------------
    # Save history
    # --------------------------------------------------

    # Save the combined loss, individual loss components,
    # and validation metrics for each training epoch.
    history.append({
        "epoch": epoch + 1,
        "train_loss": round(train_loss, 4),
        "train_ce_loss": round(train_ce, 4),
        "train_kd_loss": round(train_kd, 4),
        "validation_loss": round(val_loss, 4),
        "validation_accuracy_percent": round(val_accuracy, 2),
    })

    with open(RESULTS_DIR / "training_history.json", "w") as f:
        json.dump(
            {
                "model": MODEL_NAME,
                "experiment": "knowledge_distillation",
                "seed": SEED,
                "epochs": NUM_EPOCHS,
                "batch_size": BATCH_SIZE,
                "learning_rate": LEARNING_RATE,
                "temperature": TEMPERATURE,
                "alpha": ALPHA,
                "total_parameters": total_params,
                "history": history,
            },
            f,
            indent=4,
        )


print("\nKnowledge Distillation training finished!")
print(f"Best Validation Accuracy: {best_val_accuracy:.2f}%")

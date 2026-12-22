
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import timm

from scripts.data_pipeline.prepare_vit_dataset import (
    train_dataset,
    validation_dataset,
)
from torch.utils.data import DataLoader


# --------------------------------------------------
# Configuration
# --------------------------------------------------

SEED = 42

MODEL_NAME = "vit_tiny_patch16_224.augreg_in21k_ft_in1k"

NUM_CLASSES = 16
NUM_EPOCHS = 3
BATCH_SIZE = 8
LEARNING_RATE = 0.0001

PROJECT_DIR = Path(__file__).resolve().parents[2]

CHECKPOINT_DIR = PROJECT_DIR / "checkpoints" / "student_baseline"
RESULTS_DIR = PROJECT_DIR / "results" / "student_baseline"

CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# Reproducibility
# --------------------------------------------------

# Set random seeds for reproducible initialization
# and training behavior across repeated executions.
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
# Dataset
# --------------------------------------------------

# Verify that both dataset splits share the same
# class ordering and contain exactly 16 categories.
assert train_dataset.classes == validation_dataset.classes
assert len(train_dataset.classes) == NUM_CLASSES

# Shuffle training batches, but keep validation
# data in a fixed order for consistent evaluation.
train_loader = DataLoader(
    train_dataset,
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

print("Training images:", len(train_dataset))
print("Validation images:", len(validation_dataset))


# --------------------------------------------------
# Model
# --------------------------------------------------

# Load the pretrained ViT-Tiny backbone and replace
# its classification head with a 16-class output layer.
model = timm.create_model(
    MODEL_NAME,
    pretrained=True,
    num_classes=NUM_CLASSES,
)

model = model.to(device)

# Count total and trainable parameters to verify
# that the entire student model is fine-tuned.
total_params = sum(
    p.numel() for p in model.parameters()
)

trainable_params = sum(
    p.numel()
    for p in model.parameters()
    if p.requires_grad
)

print("Total parameters:", total_params)
print("Trainable parameters:", trainable_params)


# --------------------------------------------------
# Loss and optimizer
# --------------------------------------------------

# Train the baseline using ground-truth labels only,
# without teacher predictions or distillation loss.
criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE,
)


# --------------------------------------------------
# Training
# --------------------------------------------------

best_val_accuracy = -1.0
history = []

for epoch in range(NUM_EPOCHS):

    model.train()

    running_loss = 0.0

    for batch_idx, (images, labels) in enumerate(train_loader):

        images = images.to(device)
        labels = labels.to(device)

        # Clear previous gradients before each update.
        optimizer.zero_grad(set_to_none=True)

        outputs = model(images)

        # Compute cross-entropy loss and update
        # all trainable student parameters.
        loss = criterion(outputs, labels)

        loss.backward()

        optimizer.step()

        running_loss += loss.item() * images.size(0)

        if (batch_idx + 1) % 200 == 0:
            print(
                f"Epoch {epoch + 1}/{NUM_EPOCHS} | "
                f"Batch {batch_idx + 1}/{len(train_loader)} | "
                f"Loss: {loss.item():.4f}",
                flush=True,
            )

    # Calculate average training loss per image.
    train_loss = running_loss / len(train_dataset)

    # --------------------------------------------------
    # Validation
    # --------------------------------------------------

    # Evaluate on unseen validation images without
    # gradient tracking or parameter updates.
    model.eval()

    val_loss = 0.0
    correct = 0
    total = 0

    with torch.inference_mode():

        for images, labels in validation_loader:

            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)

            loss = criterion(outputs, labels)

            val_loss += loss.item() * images.size(0)

            predictions = outputs.argmax(dim=1)

            correct += (predictions == labels).sum().item()
            total += labels.size(0)

    val_loss /= total
    val_accuracy = 100 * correct / total

    print(
        f"\nEpoch {epoch + 1}/{NUM_EPOCHS}\n"
        f"Train Loss: {train_loss:.4f}\n"
        f"Validation Loss: {val_loss:.4f}\n"
        f"Validation Accuracy: {val_accuracy:.2f}%\n",
        flush=True,
    )

    # --------------------------------------------------
    # Save best checkpoint
    # --------------------------------------------------

    # Save weights only when validation accuracy improves,
    # ensuring the best observed model is retained.
    if val_accuracy > best_val_accuracy:

        best_val_accuracy = val_accuracy

        torch.save(
            model.state_dict(),
            CHECKPOINT_DIR / "best.pth",
        )

        print("New best Student model saved!", flush=True)

    # --------------------------------------------------
    # Save training history
    # --------------------------------------------------

    # Record training and validation metrics after
    # each epoch for later analysis and plotting.
    history.append({
        "epoch": epoch + 1,
        "train_loss": round(train_loss, 4),
        "validation_loss": round(val_loss, 4),
        "validation_accuracy_percent": round(
            val_accuracy, 2
        ),
    })

    with open(
        RESULTS_DIR / "training_history.json",
        "w",
    ) as f:

        json.dump(
            {
                "model": MODEL_NAME,
                "experiment": "baseline",
                "pretrained": True,
                "seed": SEED,
                "epochs": NUM_EPOCHS,
                "batch_size": BATCH_SIZE,
                "learning_rate": LEARNING_RATE,
                "total_parameters": total_params,
                "trainable_parameters": trainable_params,
                "history": history,
            },
            f,
            indent=4,
        )


print("Baseline training finished!", flush=True)
print(f"Best Validation Accuracy: {best_val_accuracy:.2f}%")


import json
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torchvision.models import vit_b_16

from scripts.data_pipeline.prepare_vit_dataset import train_dataset
from scripts.lora.lora_attention import LoRAMultiheadAttention


# --------------------------------------------------
# Configuration
# --------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parents[2]

TEACHER_CHECKPOINT = (
    PROJECT_DIR / "checkpoints" / "vit_lora_r8" / "best.pth"
)

OUTPUT_DIR = PROJECT_DIR / "results" / "teacher_logits"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

BATCH_SIZE = 4
NUM_CLASSES = 16

device = torch.device(
    "mps" if torch.backends.mps.is_available() else "cpu"
)

print("Device:", device, flush=True)


# --------------------------------------------------
# Dataset with stable image indices
# --------------------------------------------------

# Return the original dataset index alongside each image
# to preserve the exact image-to-logit correspondence.
class IndexedDataset(Dataset):

    def __init__(self, dataset):
        self.dataset = dataset

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        image, label = self.dataset[index]
        return image, label, index


indexed_dataset = IndexedDataset(train_dataset)

# Disable shuffling to keep the dataset traversal deterministic.
loader = DataLoader(
    indexed_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
)

print("Training images:", len(indexed_dataset), flush=True)


# --------------------------------------------------
# Load Teacher
# --------------------------------------------------

# Reconstruct the ViT-B/16 teacher architecture used
# in Station 1, including LoRA in its attention layers.
teacher = vit_b_16(weights=None)

for layer in teacher.encoder.layers:
    layer.self_attention = LoRAMultiheadAttention(
        layer.self_attention,
        rank=8,
        alpha=16,
    )

teacher.heads.head = nn.Linear(768, NUM_CLASSES)

# Restore the trained teacher weights.
state_dict = torch.load(
    TEACHER_CHECKPOINT,
    map_location="cpu",
    weights_only=True,
)

teacher.load_state_dict(state_dict, strict=True)

# Freeze the teacher and enable evaluation mode.
# Only its predictions are needed for distillation.
teacher = teacher.to(device)
teacher.eval()

for parameter in teacher.parameters():
    parameter.requires_grad = False

print("Teacher loaded successfully!", flush=True)


# --------------------------------------------------
# Compute logits
# --------------------------------------------------

# Allocate CPU tensors to store the teacher's raw
# class scores and ground-truth labels for every image.
all_logits = torch.empty(
    (len(indexed_dataset), NUM_CLASSES),
    dtype=torch.float32,
)

all_labels = torch.empty(
    len(indexed_dataset),
    dtype=torch.long,
)

# Generate teacher predictions without gradient tracking.
with torch.inference_mode():

    for batch_idx, (images, labels, indices) in enumerate(loader):

        images = images.to(device)

        # Store raw logits rather than probabilities.
        # Temperature scaling is applied during KD training.
        outputs = teacher(images)

        # Use dataset indices to preserve the correct alignment
        # between each training image, label, and teacher output.
        all_logits[indices] = outputs.cpu()
        all_labels[indices] = labels

        if (batch_idx + 1) % 200 == 0:
            print(
                f"Processed "
                f"{batch_idx + 1}/{len(loader)} batches",
                flush=True,
            )


# --------------------------------------------------
# Save logits and metadata
# --------------------------------------------------

# Cache logits, labels, class names, and sample paths.
# These fields allow the KD training script to verify
# that cached predictions match the training dataset.
torch.save(
    {
        "logits": all_logits,
        "labels": all_labels,
        "classes": train_dataset.classes,
        "samples": [
            (str(path), int(label))
            for path, label in train_dataset.samples
        ],
    },
    OUTPUT_DIR / "train_logits.pth",
)

# Save a readable summary of the teacher configuration
# and the dataset used to generate the cached logits.
metadata = {
    "teacher": "ViT-B/16 + LoRA Rank 8",
    "num_images": len(indexed_dataset),
    "num_classes": NUM_CLASSES,
    "batch_size": BATCH_SIZE,
    "checkpoint": str(TEACHER_CHECKPOINT),
}

with open(OUTPUT_DIR / "metadata.json", "w") as f:
    json.dump(metadata, f, indent=4)

print("\nTeacher logits saved successfully!", flush=True)
print("Shape:", all_logits.shape)
print("Output:", OUTPUT_DIR / "train_logits.pth")

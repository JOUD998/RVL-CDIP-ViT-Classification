
from pathlib import Path

import torch

from scripts.data_pipeline.prepare_vit_dataset import train_dataset


# --------------------------------------------------
# Configuration
# --------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parents[2]

CACHE_PATH = (
    PROJECT_DIR
    / "results"
    / "teacher_logits"
    / "train_logits.pth"
)


# --------------------------------------------------
# Load cached teacher predictions
# --------------------------------------------------

# Load the previously generated teacher logits and
# their associated dataset information from disk.
cache = torch.load(
    CACHE_PATH,
    map_location="cpu",
    weights_only=True,
)

cached_logits = cache["logits"]
cached_labels = cache["labels"]
cached_samples = cache["samples"]
cached_classes = cache["classes"]

print("Checking teacher logits cache...")


# --------------------------------------------------
# Verify cache integrity
# --------------------------------------------------

# 1. Dataset size
# Verify that every training image has exactly one
# cached logit vector containing 16 class scores.
assert len(train_dataset) == len(cached_samples)
assert cached_logits.shape == (len(train_dataset), 16)
assert cached_labels.shape == (len(train_dataset),)

# 2. Class ordering
# Ensure the cached class indices match the current
# dataset, preventing incorrect class interpretation.
assert train_dataset.classes == cached_classes

# 3. Image paths and labels
# Check each sample individually to guarantee that
# teacher predictions correspond to the correct images.
for index, (path, label) in enumerate(train_dataset.samples):

    cached_path, cached_label = cached_samples[index]

    assert str(path) == cached_path, (
        f"Image mismatch at index {index}"
    )

    assert label == cached_label, (
        f"Label mismatch at index {index}"
    )

    assert label == int(cached_labels[index]), (
        f"Cached label mismatch at index {index}"
    )

# 4. Check for invalid logits
# Reject cached predictions containing NaN or infinity,
# which could cause invalid losses during KD training.
assert torch.isfinite(cached_logits).all(), (
    "Teacher logits contain NaN or Inf!"
)


# --------------------------------------------------
# Verification summary
# --------------------------------------------------

print("All 16,000 samples verified successfully!")
print("Logits shape:", cached_logits.shape)
print("Class ordering: MATCH")
print("Image paths: MATCH")
print("Labels: MATCH")
print("Logits: VALID")
print("Teacher logits cache is ready for KD!")

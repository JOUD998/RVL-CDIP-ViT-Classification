
import torch
import torch.nn as nn
import timm


# --------------------------------------------------
# Device configuration
# --------------------------------------------------

device = torch.device(
    "mps" if torch.backends.mps.is_available() else "cpu"
)

print("Device:", device)


# --------------------------------------------------
# Initialize Student Model
# --------------------------------------------------

# Create a ViT-Tiny model with a classification head
# for the 16 RVL-CDIP document categories.
model = timm.create_model(
    "vit_tiny_patch16_224",
    pretrained=False,
    num_classes=16
)

model = model.to(device)


# --------------------------------------------------
# Model parameter count
# --------------------------------------------------

# Count all parameters and those requiring gradients.
# This verifies the size of the student architecture.
total_params = sum(p.numel() for p in model.parameters())

trainable_params = sum(
    p.numel() for p in model.parameters()
    if p.requires_grad
)

print("Total parameters:", total_params)
print("Trainable parameters:", trainable_params)


# --------------------------------------------------
# Test forward pass
# --------------------------------------------------

# Generate a synthetic batch containing one RGB image.
images = torch.randn(1, 3, 224, 224).to(device)

model.eval()

# Verify that the model produces 16 classification scores
# without computing gradients or updating its parameters.
with torch.no_grad():
    outputs = model(images)

print("Input shape:", images.shape)
print("Output shape:", outputs.shape)

assert outputs.shape == (1, 16)

print("Student forward pass successful!")

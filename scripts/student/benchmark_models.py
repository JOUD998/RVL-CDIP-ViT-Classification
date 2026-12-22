
import csv
import time
from pathlib import Path

import torch
import torch.nn as nn
import timm
from torchvision.models import vit_b_16

from scripts.lora.lora_attention import LoRAMultiheadAttention


# --------------------------------------------------
# Configuration
# --------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parents[2]
RESULTS_DIR = PROJECT_DIR / "results" / "benchmark"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device(
    "mps" if torch.backends.mps.is_available() else "cpu"
)

NUM_CLASSES = 16
INPUT_SHAPE = (1, 3, 224, 224)
WARMUP_RUNS = 20
MEASURED_RUNS = 100

print("Device:", DEVICE, flush=True)


# --------------------------------------------------
# Device synchronization
# --------------------------------------------------

# Ensure asynchronous GPU operations finish before
# measuring inference time.
def synchronize():
    if DEVICE.type == "mps":
        torch.mps.synchronize()
    elif DEVICE.type == "cuda":
        torch.cuda.synchronize()


# --------------------------------------------------
# Model architectures
# --------------------------------------------------

# Reconstruct the ViT-B/16 teacher with the same
# LoRA configuration used during Station 1.
def build_teacher():
    model = vit_b_16(weights=None)

    for layer in model.encoder.layers:
        layer.self_attention = LoRAMultiheadAttention(
            layer.self_attention,
            rank=8,
            alpha=16,
        )

    model.heads.head = nn.Linear(768, NUM_CLASSES)
    return model


# Reconstruct the ViT-Tiny architecture shared by
# the baseline and knowledge-distilled students.
def build_student():
    return timm.create_model(
        "vit_tiny_patch16_224.augreg_in21k_ft_in1k",
        pretrained=False,
        num_classes=NUM_CLASSES,
    )


# --------------------------------------------------
# Experiments
# --------------------------------------------------

# Each experiment specifies its name, architecture
# builder, and trained model checkpoint.
EXPERIMENTS = [
    (
        "teacher_lora_r8",
        build_teacher,
        PROJECT_DIR / "checkpoints" / "vit_lora_r8" / "best.pth",
    ),
    (
        "student_baseline",
        build_student,
        PROJECT_DIR / "checkpoints" / "student_baseline" / "best.pth",
    ),
    (
        "student_kd",
        build_student,
        PROJECT_DIR / "checkpoints" / "student_kd" / "best.pth",
    ),
]


# --------------------------------------------------
# Model benchmarking
# --------------------------------------------------

def benchmark(name, builder, checkpoint_path):
    print(f"\nBenchmarking: {name}", flush=True)

    # Rebuild the model and restore its trained weights.
    model = builder()

    state_dict = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )

    model.load_state_dict(state_dict, strict=True)

    # Count all model parameters, including frozen ones.
    total_params = sum(
        p.numel() for p in model.parameters()
    )

    # Measure the checkpoint file size in MiB.
    checkpoint_mb = (
        checkpoint_path.stat().st_size / (1024 ** 2)
    )

    model = model.to(DEVICE)
    model.eval()

    # Use a synthetic image with batch size 1 to
    # measure single-image inference latency.
    sample = torch.randn(*INPUT_SHAPE, device=DEVICE)

    with torch.inference_mode():

        # Warm up the model before collecting timings.
        for _ in range(WARMUP_RUNS):
            model(sample)

        synchronize()

        timings = []

        # Synchronize before and after each forward pass
        # to include the actual device execution time.
        for _ in range(MEASURED_RUNS):
            synchronize()
            start = time.perf_counter()

            model(sample)

            synchronize()
            elapsed_ms = (
                time.perf_counter() - start
            ) * 1000

            timings.append(elapsed_ms)

    # Calculate the median latency from 100 measurements.
    timings.sort()
    median_ms = (
        (timings[49] + timings[50]) / 2
    )

    # Store model size and inference latency metrics.
    result = {
        "model": name,
        "parameters": total_params,
        "checkpoint_mib": round(checkpoint_mb, 2),
        "median_latency_ms": round(median_ms, 2),
        "mean_latency_ms": round(
            sum(timings) / len(timings), 2
        ),
    }

    print("Parameters:", total_params)
    print("Checkpoint size (MiB):", result["checkpoint_mib"])
    print("Median latency (ms):", result["median_latency_ms"])
    print("Mean latency (ms):", result["mean_latency_ms"])

    # Release model resources before benchmarking
    # the next configuration.
    del model, sample, state_dict

    if DEVICE.type == "mps":
        torch.mps.empty_cache()

    return result


# --------------------------------------------------
# Run benchmarks
# --------------------------------------------------

results = []

for name, builder, checkpoint in EXPERIMENTS:
    results.append(
        benchmark(name, builder, checkpoint)
    )


# --------------------------------------------------
# Compression comparison
# --------------------------------------------------

teacher = results[0]
baseline = results[1]
kd = results[2]

print("\n--- Compression Results ---")

# Compare teacher and distilled student parameter counts.
print(
    "Parameter compression:",
    round(
        teacher["parameters"] / kd["parameters"], 2
    ),
    "x",
)

# Compare the sizes of their saved checkpoints.
print(
    "Checkpoint compression:",
    round(
        teacher["checkpoint_mib"] / kd["checkpoint_mib"], 2
    ),
    "x",
)

# Calculate inference speedup using median latency.
print(
    "Inference speedup:",
    round(
        teacher["median_latency_ms"] / kd["median_latency_ms"], 2
    ),
    "x",
)


# --------------------------------------------------
# Save benchmark results
# --------------------------------------------------

output_path = RESULTS_DIR / "benchmark_results.csv"

with open(output_path, "w", newline="") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=results[0].keys(),
    )
    writer.writeheader()
    writer.writerows(results)

print("\nResults saved to:", output_path)

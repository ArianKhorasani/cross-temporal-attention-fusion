from kemocon_split import loso_split
import torch
from torch.utils.data import DataLoader
import numpy as np

def verify_loso_pipeline(csv_path="/home/ariankhorasani.usf/MHyEEG/datasets/preprocessed_KEmoCondata/kemocon_segments.csv", batch_size=16):
    # Get the first LOSO split
    for pid, train_ds, val_ds in loso_split(csv_path):
        print(f"Verifying LOSO Fold with held-out participant: {pid}")
        break

    print(f"Train set: {len(train_ds)} samples")
    print(f"Val set: {len(val_ds)} samples")

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    # Peek at one batch
    x_batch, y_batch = next(iter(train_loader))
    print(f"Feature batch shape: {x_batch.shape}")  # (B, D)
    print(f"Label batch shape: {y_batch.shape}")    # (B, 2)

    # Value range checks
    print(f"Feature value stats: mean={x_batch.mean().item():.3f}, std={x_batch.std().item():.3f}")
    print(f"Min value: {x_batch.min().item():.3f}, Max value: {x_batch.max().item():.3f}")

    # NaN check
    if torch.isnan(x_batch).any():
        print("❌ Found NaNs in feature batch!")
    else:
        print("✅ No NaNs in feature batch.")

    # Label distribution
    print("Sample arousal/valence labels in batch:")
    print(y_batch[:8])  # First 8 examples

    return x_batch, y_batch

if __name__ == "__main__":
    verify_loso_pipeline()

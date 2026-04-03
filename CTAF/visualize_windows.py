import matplotlib.pyplot as plt
from kemocon_split import loso_split
from torch.utils.data import DataLoader
import torch
import numpy as np

def visualize_sample_windows(csv_path="/datasets/preprocessed_KEmoCondata/kemocon_segments.csv", modality="all", num_windows=4):
    # Get one fold
    for pid, train_ds, _ in loso_split(csv_path, modality=modality):
        print(f"Visualizing samples from training set, excluding participant {pid}")
        break

    loader = DataLoader(train_ds, batch_size=num_windows, shuffle=True)
    X, Y = next(iter(loader))  

    feature_names = train_ds.feature_cols
    num_feats = len(feature_names)

    for i in range(num_windows):
        x = X[i].numpy()
        y = Y[i].numpy()

        plt.figure(figsize=(12, 3))
        plt.bar(np.arange(num_feats), x)
        plt.xticks(np.arange(num_feats), feature_names, rotation=90)
        plt.title(f"Sample {i+1} | Arousal: {int(y[0])}, Valence: {int(y[1])}")
        plt.tight_layout()
        plt.savefig("visual.png")

if __name__ == "__main__":
    visualize_sample_windows(modality="all", num_windows=4)



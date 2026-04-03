import pandas as pd
from typing import Tuple, Generator
from kemocon_dataset import KEmoConDataset

def loso_split(
    csv_file: str,
    modality: str = "all",
    normalize: bool = True,
    label_mode: str = "binary",
    dropna: bool = True,
) -> Generator[Tuple[str, KEmoConDataset, KEmoConDataset], None, None]:
    df = pd.read_csv(csv_file)
    participants = sorted(df["participant"].astype(str).unique())

    for pid in participants:
        val_df = df[df["participant"].astype(str) == pid]
        train_df = df[df["participant"].astype(str) != pid]

        # Select features
        all_cols = df.columns.tolist()
        eeg_cols = [c for c in all_cols if "eeg_" in c]
        physio_cols = [c for c in all_cols if any(k in c for k in ["bvp", "eda", "temp", "hr"]) and "eeg_" not in c]
        if modality == "eeg":
            feature_cols = eeg_cols
        elif modality == "physio":
            feature_cols = physio_cols
        else:
            feature_cols = eeg_cols + physio_cols

        # Compute normalization stats from clean training data
        train_df_clean = train_df.dropna(subset=feature_cols) if dropna else train_df.copy()
        X = train_df_clean[feature_cols].values
        mean = X.mean(axis=0)
        std = X.std(axis=0) + 1e-6
        stats = (mean, std)

        # Write temp files
        train_path = "kemocon_train.csv"
        val_path = "kemocon_val.csv"
        train_df.to_csv(train_path, index=False)
        val_df.to_csv(val_path, index=False)

        # Create datasets
        train_ds = KEmoConDataset(train_path, modality, normalize, label_mode, dropna, stats)
        val_ds = KEmoConDataset(val_path, modality, normalize, label_mode, dropna, stats)

        yield pid, train_ds, val_ds

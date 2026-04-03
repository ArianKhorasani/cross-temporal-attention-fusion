import pandas as pd 
import numpy as np 
import torch 
from torch.utils.data import Dataset, DataLoader 
from typing import List, Optional, Tuple 

class KEmoConDataset(Dataset):
    def __init__(
        self,
        csv_file: str,
        modality: str = "all",  
        normalize: bool = True,
        label_mode: str = "regression", 
        dropna: bool = True,
        stats: Optional[Tuple[np.ndarray, np.ndarray]] = None, 
    ):
        self.df = pd.read_csv(csv_file)
        self.modality = modality
        self.label_mode = label_mode

        self.df = self.df[pd.to_numeric(self.df["arousal"], errors="coerce").notnull()]
        self.df = self.df[pd.to_numeric(self.df["valence"], errors="coerce").notnull()]
        self.df["arousal"] = self.df["arousal"].astype(np.float32)
        self.df["valence"] = self.df["valence"].astype(np.float32)

        all_cols = self.df.columns.tolist()
        eeg_cols = [c for c in all_cols if "eeg_" in c]
        physio_cols = [c for c in all_cols if any(k in c for k in ["bvp", "eda", "temp", "hr"]) and "eeg_" not in c]
        self.feature_cols = eeg_cols + physio_cols
        if modality == "eeg":
            self.feature_cols = eeg_cols
        elif modality == "physio":
            self.feature_cols = physio_cols

        if dropna:
            self.df = self.df.dropna(subset=self.feature_cols)

        self.X = self.df[self.feature_cols].values.astype(np.float32)

        if normalize:
            if stats is None:
                self.mean = self.X.mean(axis=0)
                self.std = self.X.std(axis=0) + 1e-6
            else:
                self.mean, self.std = stats
            self.X = (self.X - self.mean) / self.std
        else:
            self.mean, self.std = None, None

        self.y = self.df[["arousal", "valence"]].values.astype(np.float32)
        if label_mode == "binary":
            self.y = (self.y >= 3).astype(np.float32)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        x = torch.tensor(self.X[idx])
        y = torch.tensor(self.y[idx])
        return x, y

    def get_normalization_stats(self):
        return self.mean, self.std

train_ds = KEmoConDataset("/datasets/preprocessed_KEmoCondata/kemocon_segments.csv", modality = "all", label_mode = "binary")
train_loader = DataLoader(train_ds, batch_size = 32, shuffle = True)


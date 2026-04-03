import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, f1_score
import pandas as pd
import torch.optim as optim
import csv
import os
import time
from ctaf_module import CTAFModel
from kemocon_split import loso_split

class ClassifierHead(nn.Module):
    def __init__(self, input_dim: int = 64, num_classes: int = 1):
        super().__init__()
        self.linear = nn.Sequential(
            nn.Linear(input_dim, 32),
            nn.ReLU(),
            nn.Linear(32, num_classes)
        )

    def forward(self, x):
        return self.linear(x)

def train_classifier(heldout_pid: str = "1", epochs: int = 50, batch_size: int = 32, lr: float = 1e-3):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seq_len = 6
    eeg_dim = 18
    physio_dim = 24
    embed_dim = 64

    # Load LOSO split
    for pid, train_ds, val_ds in loso_split(
        "/datasets/preprocessed_KEmoCondata/kemocon_segments.csv",
        modality="all",
        normalize=True):
        if pid == heldout_pid:
            train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
            val_loader = DataLoader(val_ds, batch_size=batch_size)
            break

    encoder = CTAFModel(eeg_dim=eeg_dim, physio_dim=physio_dim, embed_dim=embed_dim, seq_len=seq_len).to(device)
    ckpt = torch.load("ctaf_pretrained.pt", map_location=device)
    encoder.eeg_encoder.load_state_dict(ckpt["eeg_encoder"])
    encoder.physio_encoder.load_state_dict(ckpt["physio_encoder"])
    encoder.cross_attention.load_state_dict(ckpt["cross_attention"])
    encoder.train() 

    classifier = ClassifierHead(input_dim=embed_dim, num_classes=1).to(device)

    criterion = nn.BCEWithLogitsLoss()

    optimizer = optim.Adam(list(encoder.parameters()) + list(classifier.parameters()), lr=lr)

    print(f"Fine-tuning CTAF and classifier for held-out participant {heldout_pid}")
    for epoch in range(1, epochs + 1):
        encoder.train()
        classifier.train()

        start_time = time.time()
        total_loss = 0.0
        train_preds, train_targets = [], []

        for x, y in train_loader:
            x = x.to(device).float()
            y_bin = y[:, 1].float().to(device) 

            eeg_feats = x[:, :eeg_dim].reshape(-1, seq_len, eeg_dim // seq_len)
            physio_feats = x[:, eeg_dim:].reshape(-1, seq_len, physio_dim // seq_len)

            z1, z2, fused = encoder(eeg_feats, physio_feats, return_all=True)

            logits = classifier(fused).squeeze()
            loss = criterion(logits, y_bin)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            preds = (torch.sigmoid(logits) > 0.5).float()
            train_preds.append(preds.cpu())
            train_targets.append(y_bin.cpu())

        train_loss = total_loss / len(train_loader)
        train_preds_np = torch.cat(train_preds).squeeze().numpy()
        train_targets_np = torch.cat(train_targets).squeeze().numpy()
        train_acc = accuracy_score(train_targets_np, train_preds_np)
        train_f1 = f1_score(train_targets_np, train_preds_np)

        encoder.eval()
        classifier.eval()
        val_preds, val_targets = [], []
        with torch.no_grad():
            for x_val, y_val in val_loader:
                x_val = x_val.to(device).float()
                y_val_bin = y_val[:, 1].float().to(device)

                eeg_val = x_val[:, :eeg_dim].reshape(-1, seq_len, eeg_dim // seq_len)
                physio_val = x_val[:, eeg_dim:].reshape(-1, seq_len, physio_dim // seq_len)

                _, _, fused_val = encoder(eeg_val, physio_val, return_all=True)
                val_logit = classifier(fused_val).squeeze()

                val_preds.append((torch.sigmoid(val_logit) > 0.5).float().cpu())
                val_targets.append(y_val_bin.cpu())

        val_preds_np = torch.cat(val_preds).squeeze().numpy()
        val_targets_np = torch.cat(val_targets).squeeze().numpy()
        val_acc = accuracy_score(val_targets_np, val_preds_np)
        val_f1 = f1_score(val_targets_np, val_preds_np)

        elapsed = time.time() - start_time
        print(f"[Epoch {epoch}/{epochs}] TrainLoss = {train_loss:.4f}, Acc = {train_acc:.4f}, F1 = {train_f1:.4f} | "
              f"ValAcc = {val_acc:.4f}, ValF1 = {val_f1:.4f} | Time = {elapsed:.1f}s")

    torch.save({
        "eeg_encoder": encoder.eeg_encoder.state_dict(),
        "physio_encoder": encoder.physio_encoder.state_dict(),
        "cross_attention": encoder.cross_attention.state_dict(),
        "classifier": classifier.state_dict(),
    }, f"ctaf_finetuned_pid_{heldout_pid}.pt")

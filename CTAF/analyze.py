from ctaf_module import CTAFModel
from kemocon_split import loso_split
import seaborn as sns
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, ConcatDataset
from sklearn.metrics import accuracy_score, f1_score
import matplotlib.pyplot as plt
import numpy as np
from train_classifier import ClassifierHead
import os
from eval_generalization import evaluate_generalization


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def run_ablation_eval(seq_len=6, embed_dim=64, eeg_dim=18, physio_dim=24):
    ablation_modes = ["ctaf", "eeg", "physio"]
    results = {mode: [] for mode in ablation_modes}
    pretrained = torch.load("ctaf_pretrained.pt", map_location=device)

    pids = [str(pid) for pid in [1, 4, 5, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32]]
    for heldout_pid in pids:
        train_datasets, val_datasets = [], []
        test_ds = None

        for pid, train, val in loso_split(
            "/datasets/preprocessed_KEmoCondata/kemocon_segments.csv",
            modality="all", normalize=True
        ):
            if pid == heldout_pid:
                test_ds = val
            else:
                train_datasets.append(train)
                val_datasets.append(val)

        if test_ds is None or len(test_ds) == 0:
            continue

        train_ds = ConcatDataset(train_datasets)
        val_ds = ConcatDataset(val_datasets)
        test_loader = DataLoader(test_ds, batch_size=64)

        for mode in ablation_modes:
            print(f"[PID {heldout_pid}] Evaluating mode = {mode}")

            encoder = CTAFModel(eeg_dim=eeg_dim, physio_dim=physio_dim, embed_dim=embed_dim, seq_len=seq_len).to(device)
            encoder.eeg_encoder.load_state_dict(pretrained["eeg_encoder"])
            encoder.physio_encoder.load_state_dict(pretrained["physio_encoder"])
            encoder.eval()
            for p in encoder.parameters():
                p.requires_grad = False

            def extract_features(dataset):
                loader = DataLoader(dataset, batch_size=64)
                features, labels = [], []
                for x, y in loader:
                    x = x.to(device).float()
                    y = y[:, 1].long().to(device)
                    eeg = x[:, :eeg_dim].reshape(-1, seq_len, eeg_dim // seq_len)
                    physio = x[:, eeg_dim:].reshape(-1, seq_len, physio_dim // seq_len)

                    with torch.no_grad():
                        z1, z2, fused = encoder(eeg, physio, return_all=True)
                        if mode == "ctaf":
                            z = fused 
                        elif mode == "eeg":
                            z = z1 
                        elif mode == "physio":
                            z = z2 
                    features.append(z)
                    labels.append(y)
                return torch.cat(features), torch.cat(labels)

            z_train, y_train = extract_features(train_ds)
            z_val, y_val = extract_features(val_ds)
            z_test, y_test = extract_features(test_ds)

            classifier = ClassifierHead(input_dim=embed_dim, num_classes=1).to(device)
            optimizer = torch.optim.Adam(classifier.parameters(), lr=1e-3)
            criterion = nn.BCEWithLogitsLoss()

            best_val_acc = 0
            best_metrics = {}

            train_losses, val_losses, val_accs, val_f1s = [], [], [], []

            for epoch in range(20):
                classifier.train()
                train_logits = classifier(z_train).squeeze()
                train_loss = criterion(train_logits, y_train.float())
                optimizer.zero_grad()
                train_loss.backward()
                optimizer.step()

                classifier.eval()
                with torch.no_grad():
                    val_logits = classifier(z_val).squeeze()
                    val_loss = criterion(val_logits, y_val.float())
                    val_preds = (torch.sigmoid(val_logits) > 0.5).float()
                    val_acc = accuracy_score(y_val.cpu(), val_preds.cpu())
                    val_f1 = f1_score(y_val.cpu(), val_preds.cpu())

                train_losses.append(train_loss.item())
                val_losses.append(val_loss.item())
                val_accs.append(val_acc)
                val_f1s.append(val_f1)

                if val_acc > best_val_acc:
                    best_val_acc = val_acc
                    best_metrics = {
                        "train_loss": train_loss.item(),
                        "val_loss": val_loss.item(),
                        "val_acc": val_acc,
                        "val_f1": val_f1,
                        "state_dict": classifier.state_dict()
                    }

            os.makedirs(f"figures/loss_curves/{mode}", exist_ok=True)
            fig, axs = plt.subplots(1, 2, figsize=(10, 4))
            epochs = list(range(1, 21))
            axs[0].plot(epochs, train_losses, label='Train Loss')
            axs[0].plot(epochs, val_losses, label='Val Loss')
            axs[0].set_title(f"Loss - PID {heldout_pid} | {mode}")
            axs[0].set_xlabel("Epoch")
            axs[0].set_ylabel("Loss")
            axs[0].legend()

            axs[1].plot(epochs, val_accs, label='Val Acc')
            axs[1].plot(epochs, val_f1s, label='Val F1')
            axs[1].set_title(f"Val Metrics - PID {heldout_pid} | {mode}")
            axs[1].set_xlabel("Epoch")
            axs[1].set_ylabel("Score")
            axs[1].legend()

            plt.tight_layout()
            plt.savefig(f"figures/loss_curves/{mode}/pid_{heldout_pid}.png")
            plt.close()

            # Evaluate on test set
            classifier.load_state_dict(best_metrics["state_dict"])
            classifier.eval()
            with torch.no_grad():
                test_logits = classifier(z_test).squeeze()
                test_preds = (torch.sigmoid(test_logits) > 0.5).float()
                test_acc = accuracy_score(y_test.cpu(), test_preds.cpu())
                test_f1 = f1_score(y_test.cpu(), test_preds.cpu())

            results[mode].append({
                "pid": heldout_pid,
                "train_loss": best_metrics["train_loss"],
                "val_loss": best_metrics["val_loss"],
                "val_acc": best_metrics["val_acc"],
                "val_f1": best_metrics["val_f1"],
                "test_acc": test_acc,
                "test_f1": test_f1
            })

    return results

def summarize_and_plot(results):
    os.makedirs("figures", exist_ok=True)
    for mode, entries in results.items():
        print(f"Mode = {mode.upper()}")
        accs, f1s = [], []
        for r in entries:
            print(f"  PID {r['pid']:>2}: "
                  f"TrainLoss = {r['train_loss']:.4f}, "
                  f"ValLoss = {r['val_loss']:.4f}, "
                  f"ValAcc = {r['val_acc']:.4f}, "
                  f"ValF1 = {r['val_f1']:.4f}, "
                  f"TestAcc = {r['test_acc']:.4f}, "
                  f"TestF1 = {r['test_f1']:.4f}")
            accs.append(r["test_acc"])
            f1s.append(r["test_f1"])

        print(f"Avg Test Acc = {np.mean(accs):.4f}, Avg Test F1 = {np.mean(f1s):.4f}")

        plt.figure()
        plt.hist(accs, bins=10, alpha=0.7, label="Test Accuracy")
        plt.hist(f1s, bins=10, alpha=0.7, label="Test F1 Score")
        plt.title(f"Test Generalization - {mode.upper()}")
        plt.xlabel("Score")
        plt.ylabel("Participants")
        plt.legend()
        plt.savefig(f"figures/{mode}_test_distribution.png")
        plt.close()

if __name__ == "__main__":
    results = run_ablation_eval()
    summarize_and_plot(results)
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score
import numpy as np
import torch.optim as optim
from ctaf_module import CTAFModel
from train_classifier import ClassifierHead
from torch.utils.data import DataLoader, ConcatDataset
from kemocon_split import loso_split

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def evaluate_generalization(seq_len=6, embed_dim=64, eeg_dim=18, physio_dim=24):
    results = []

    pids = [str(pid) for pid in [1, 4, 5, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32]]
    for heldout_pid in pids:

    # for heldout_pid in map(str, range(1, 24)):
        print(f"\n Evaluating generalization with held-out participant {heldout_pid}")

        train_datasets, val_datasets = [], []
        test_ds = None

        for pid, train, val in loso_split(
            "/datasets/preprocessed_KEmoCondata/kemocon_segments.csv",
            modality="all", normalize=True):
            if pid == heldout_pid:
                test_ds = val
            else:
                train_datasets.append(train)
                val_datasets.append(val)

        if test_ds is None or len(test_ds) == 0:
            print(f"Skipping PID {heldout_pid} due to missing or empty test set.")
            continue

        train_ds = ConcatDataset(train_datasets)
        val_ds = ConcatDataset(val_datasets)

        batch_size = 64
        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_ds, batch_size=batch_size)
        test_loader = DataLoader(test_ds, batch_size=batch_size)

        encoder = CTAFModel(eeg_dim=eeg_dim, physio_dim=physio_dim, embed_dim=embed_dim, seq_len=seq_len).to(device)
        pretrained = torch.load("ctaf_pretrained.pt", map_location=device)
        encoder.eeg_encoder.load_state_dict(pretrained["eeg_encoder"])
        encoder.physio_encoder.load_state_dict(pretrained["physio_encoder"])
        encoder.eval()
        for p in encoder.parameters():
            p.requires_grad = False

        def extract_features(loader):
            feats, labels = [], []
            for x, y in loader:
                x = x.to(device).float()
                y_bin = y[:, 1].long().to(device)
                eeg = x[:, :eeg_dim].reshape(-1, seq_len, eeg_dim // seq_len)
                physio = x[:, eeg_dim:].reshape(-1, seq_len, physio_dim // seq_len)
                with torch.no_grad():
                    _, _, fused = encoder(eeg, physio, return_all=True)
                feats.append(fused)
                labels.append(y_bin)
            return torch.cat(feats), torch.cat(labels)

        z_train, y_train = extract_features(train_loader)
        z_val, y_val = extract_features(val_loader)
        z_test, y_test = extract_features(test_loader)

        classifier = ClassifierHead(input_dim=embed_dim, num_classes=1).to(device)
        criterion = nn.BCEWithLogitsLoss()
        optimizer = optim.Adam(classifier.parameters(), lr=1e-3)

        best_val_acc, best_weights = 0, None
        for _ in range(20):
            classifier.train()
            logits = classifier(z_train).squeeze()
            loss = criterion(logits, y_train.float())
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            classifier.eval()
            with torch.no_grad():
                val_logits = classifier(z_val).squeeze()
                val_preds = (torch.sigmoid(val_logits) > 0.5).float()
                val_acc = accuracy_score(y_val.cpu(), val_preds.cpu())
                if val_acc > best_val_acc:
                    best_val_acc = val_acc
                    best_weights = classifier.state_dict()

        classifier.load_state_dict(best_weights)
        classifier.eval()
        with torch.no_grad():
            test_logits = classifier(z_test).squeeze()
            test_preds = (torch.sigmoid(test_logits) > 0.5).float()
            acc = accuracy_score(y_test.cpu(), test_preds.cpu())
            f1 = f1_score(y_test.cpu(), test_preds.cpu())

        print(f"Held-out PID = {heldout_pid} | Test Accuracy = {acc:.4f} | F1 = {f1:.4f}")
        results.append((heldout_pid, acc, f1))

    avg_acc = np.mean([r[1] for r in results])
    avg_f1 = np.mean([r[2] for r in results])
    print(f"\nAverage Accuracy = {avg_acc:.4f} | Average F1 = {avg_f1:.4f}")


if __name__ == "__main__":
    evaluate_generalization()

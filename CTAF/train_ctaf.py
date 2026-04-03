import torch
from torch.utils.data import DataLoader
from ctaf_module import CTAFModel
from kemocon_split import loso_split
import time
import torch.nn.functional as F 

csv_file = "/datasets/preprocessed_KEmoCondata/kemocon_segments.csv"
batch_size = 32
epochs = 100
lr = 1e-3
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


pid, train_ds, _ = next(loso_split(csv_file, modality="all", normalize=True))
train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)


model = CTAFModel(eeg_dim=18, physio_dim=24, embed_dim=64, seq_len=6).to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=lr)

alpha = 1.0  

for epoch in range(epochs):
    model.train()
    total_loss = 0.0
    start = time.time()
    for features, _ in train_loader:
        features = features.to(device).float()
        eeg_feats = features[:, :18].reshape(-1, 6, 3)
        physio_feats = features[:, 18:].reshape(-1, 6, 4)

        z1, z2, fused = model(eeg_feats, physio_feats, return_all=True)

        contrastive_loss = model.compute_contrastive_loss(z1, z2)

        fusion_target = 0.5 * (z1 + z2)
        fusion_loss = F.mse_loss(fused, fusion_target)

        loss = contrastive_loss + alpha * fusion_loss

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item()

    avg_loss = total_loss / len(train_loader)
    print(f"[Epoch {epoch+1}/{epochs}] Loss = {avg_loss:.4f} | Time = {time.time() - start:.1f}s")

torch.save({
    "eeg_encoder": model.eeg_encoder.state_dict(),
    "physio_encoder": model.physio_encoder.state_dict(),
    "cross_attention": model.cross_attention.state_dict(),
}, "ctaf_pretrained.pt")
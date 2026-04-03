import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from kemocon_dataset import KEmoConDataset
from kemocon_split import loso_split

class ModalityEncoder(nn.Module):
    def __init__(self, input_dim, embed_dim=64, seq_len=6):
        super().__init__()
        self.seq_len = seq_len
        self.input_projection = nn.Linear(input_dim // seq_len, embed_dim)
        self.positional_encoding = nn.Parameter(torch.randn(1, seq_len, embed_dim))
        encoder_layer = nn.TransformerEncoderLayer(d_model=embed_dim, nhead=4, batch_first=True)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=2)

    def forward(self, x):
        x = self.input_projection(x) + self.positional_encoding
        x = self.transformer(x)
        return x  

class CrossModalAttention(nn.Module):
    def __init__(self, embed_dim, num_heads=4):
        super().__init__()
        self.attn = nn.MultiheadAttention(embed_dim, num_heads, batch_first=True)

    def forward(self, query_seq, key_value_seq):
        # query_seq: (B, T_q, D), key_value_seq: (B, T_kv, D)
        attended, _ = self.attn(query_seq, key_value_seq, key_value_seq)
        return attended  # (B, T_q, D)

class CTAFModel(nn.Module):
    def __init__(self, eeg_dim, physio_dim, embed_dim=64, seq_len=6):
        super().__init__()
        self.seq_len = seq_len
        self.eeg_encoder = ModalityEncoder(eeg_dim, embed_dim, seq_len)
        self.physio_encoder = ModalityEncoder(physio_dim, embed_dim, seq_len)
        self.cross_attention = CrossModalAttention(embed_dim, num_heads=4)
        self.projection = nn.Linear(embed_dim, embed_dim)
        self.temperature = nn.Parameter(torch.tensor(0.07))

    def forward(self, eeg_feats, physio_feats, return_all=False):
        eeg_seq = self.eeg_encoder(eeg_feats)        
        physio_seq = self.physio_encoder(physio_feats)

        eeg_attended = self.cross_attention(eeg_seq, physio_seq)  # (B, seq_len, D)

        z1 = eeg_seq.mean(dim=1)          
        z2 = physio_seq.mean(dim=1)     
        fused = eeg_attended.mean(dim=1)  

        fused = self.projection(fused)  

        if return_all:
            return z1, z2, fused
        return fused

    def compute_contrastive_loss(self, z1, z2):
        z1 = F.normalize(z1, dim=1)
        z2 = F.normalize(z2, dim=1)

        batch_size = z1.size(0)
        representations = torch.cat([z1, z2], dim=0)  
        similarity_matrix = torch.matmul(representations, representations.T) / self.temperature

        mask = torch.eye(2 * batch_size, device=z1.device).bool()
        similarity_matrix = similarity_matrix.masked_fill(mask, float('-inf'))

        targets = torch.arange(batch_size, device=z1.device)
        targets = torch.cat([targets + batch_size, targets], dim=0)

        return F.cross_entropy(similarity_matrix, targets)


if __name__ == "__main__":
    print("Transformer-based encoder output:")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    eeg_dim, physio_dim, seq_len = 30, 12, 6

    csv_path = "/datasets/preprocessed_KEmoCondata/kemocon_segments.csv"
    for heldout_pid, train_ds, val_ds in loso_split(csv_path):
        train_loader = DataLoader(train_ds, batch_size=16, shuffle=True)
        features, labels = next(iter(train_loader))

        features = features.to(torch.float32).to(device)

        eeg_feats = features[:, :eeg_dim].reshape(-1, seq_len, eeg_dim // seq_len)
        physio_feats = features[:, eeg_dim:].reshape(-1, seq_len, physio_dim // seq_len)

        model = CTAFModel(eeg_dim=eeg_dim, physio_dim=physio_dim, embed_dim=64, seq_len=seq_len).to(device)

        # Get all outputs for testing
        z1, z2, fused = model(eeg_feats, physio_feats, return_all=True)

        print("EEG embedding shape:", z1.shape)
        print("Physio embedding shape:", z2.shape)
        print("Fused embedding shape:", fused.shape)

        loss = model.compute_contrastive_loss(z1, z2)
        print("Contrastive loss:", loss.item())
        break












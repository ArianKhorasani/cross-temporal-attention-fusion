import torch 
import torch.nn as nn 
import torch.nn.functional as F 
from torch.utils.data import DataLoader 
from kemocon_dataset import KEmoConDataset 
from kemocon_split import loso_split 

class ModalityTransformerEncoder(nn.Module):
    def __init__(self, input_dim, seq_len, embed_dim=64, num_heads=4, num_layers=2, dropout=0.1):
        super().__init__()
        self.seq_len = seq_len
        self.input_dim = input_dim

        self.input_projection = nn.Linear(input_dim, embed_dim)
        self.positional_encoding = nn.Parameter(torch.randn(seq_len, embed_dim))

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim, nhead=num_heads, dropout=dropout, batch_first=True
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        self.output_projection = nn.Linear(embed_dim, embed_dim)

    def forward(self, x):
        x = self.input_projection(x) + self.positional_encoding  
        x = self.encoder(x)
        x = self.output_projection(x) 
        return x.mean(dim=1)



# Load data using your existing split
csv_file = "/datasets/preprocessed_KEmoCondata/kemocon_segments.csv"
heldout_pid = "1"

for pid, train_set, val_set in loso_split(
    csv_file,
    modality="all",
    normalize=True,
    label_mode="binary",
    dropna=True
):
    if pid == heldout_pid:
        break

train_loader = DataLoader(train_set, batch_size=16, shuffle=True)

features, labels = next(iter(train_loader)) 
features = features.float() 

B, input_dim = features.shape
seq_len = 6
assert input_dim % seq_len == 0, "Input dimension must be divisible by seq_len"
features_seq = features.view(B, seq_len, input_dim // seq_len)  # (B, seq_len, input_dim_per_step)

encoder = ModalityTransformerEncoder(
    input_dim=input_dim // seq_len,
    seq_len=seq_len,
    embed_dim=64,
    num_heads=4,
    num_layers=2
)

with torch.no_grad():
    encoded = encoder(features_seq)  

print("Transformer-based encoder output:")
print("Shape:", encoded.shape)
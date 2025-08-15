import torch
import torch.nn as nn
from .base import TSBackbone

class Patchify1D(nn.Module):
    def __init__(self, patch_len=16, stride=16):
        super().__init__()
        self.patch_len, self.stride = patch_len, stride

    def forward(self, x):  # x: [B,T,F]
        """
        Unfold along time -> [B, P, F, L], where:
          P = number of patches, L = patch_len
        Then permute to [B, F, P, L] so the last dim is the patch (L).
        """
        u = x.unfold(dimension=1, size=self.patch_len, step=self.stride)  # [B, P, F, L]
        return u.permute(0, 2, 1, 3).contiguous()  # [B, F, P, L]

class PatchTSTEncoder(TSBackbone):
    """
    Channel-Independent (CI) PatchTST-lite:
    - per-sensor patch tokens (Linear over patch length)
    - Transformer over patches (shared across sensors)
    - average sensors to get [B, P, D]
    """
    def __init__(self, d_model=128, nhead=4, num_layers=2, patch_len=16, stride=8, dropout=0.1):
        super().__init__(d_model)
        self.patch_len = patch_len
        self.patch = Patchify1D(patch_len, stride)
        self.token = nn.Linear(patch_len, d_model)   # apply on last dim (L)
        enc = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=4 * d_model,
            dropout=dropout,
            batch_first=True,
            norm_first=True,
        )
        self.enc = nn.TransformerEncoder(enc, num_layers=num_layers)

    def forward(self, x):                 # x: [B,T,F]
        # Patchify → [B, F, P, L]; tokenize → [B, F, P, D]
        u = self.patch(x)                 # [B, F, P, L]
        assert u.size(-1) == self.patch_len, f"Expected last dim==patch_len={self.patch_len}, got {u.size(-1)}"
        u = self.token(u)                 # [B, F, P, D]

        # Channel-independent transformer over patches
        B, F, P, D = u.shape
        u = u.view(B * F, P, D)           # treat sensors as batch
        h = self.enc(u)                   # [B*F, P, D]
        h = h.view(B, F, P, D).mean(dim=1)  # average sensors → [B, P, D]
        return h

# src/models/vae.py
from dataclasses import dataclass
from typing import Tuple, Optional
import torch
from torch import nn
from .positional_encoding import SinusoidalPositionalEncoding

@dataclass
class VAEConfig:
    input_dim: int
    latent_dim: int = 12
    d_model: int = 128
    nhead: int = 4
    num_layers: int = 3
    dropout: float = 0.1
    beta: float = 4.0
    recon_mode: str = "last"  # "last" or "mean"

class SequenceVAE(nn.Module):
    """
    If backbone is provided: x->[B,T,F] -> backbone -> [B,T',D]
    Else: fall back to internal Transformer encoder on raw features.
    """
    def __init__(self, cfg: VAEConfig, backbone: Optional[nn.Module] = None):
        super().__init__()
        self.cfg = cfg
        self.backbone = backbone

        if self.backbone is None:
            self.inp = nn.Linear(cfg.input_dim, cfg.d_model)
            self.pe = SinusoidalPositionalEncoding(cfg.d_model)
            enc_layer = nn.TransformerEncoderLayer(
                d_model=cfg.d_model, nhead=cfg.nhead,
                dim_feedforward=cfg.d_model * 4, dropout=cfg.dropout,
                batch_first=True, norm_first=True
            )
            self.encoder = nn.TransformerEncoder(enc_layer, num_layers=cfg.num_layers)

        self.mu = nn.Linear(cfg.d_model, cfg.latent_dim)
        self.logvar = nn.Linear(cfg.d_model, cfg.latent_dim)
        self.dec = nn.Sequential(
            nn.Linear(cfg.latent_dim, cfg.d_model),
            nn.GELU(),
            nn.Linear(cfg.d_model, cfg.input_dim),
        )

    def _pool(self, h: torch.Tensor) -> torch.Tensor:
        return h[:, -1, :] if self.cfg.recon_mode == "last" else h.mean(dim=1)

    @staticmethod
    def _reparam(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        std = (0.5 * logvar).exp()
        return mu + torch.randn_like(std) * std

    def encode(self, x):
        if self.backbone is None:
            h = self.encoder(self.pe(self.inp(x)))   # [B,T,D]
        else:
            h = self.backbone(x)                      # [B,T',D]
        pooled = self._pool(h)
        mu, logvar = self.mu(pooled), self.logvar(pooled)
        z = mu + torch.randn_like(mu) * (0.5 * logvar).exp()
        return z, mu, logvar

    def decode(self, z): 
        return self.dec(z)

    def forward(self, x) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        z, mu, logvar = self.encode(x)
        recon = self.decode(z)
        return recon, mu, logvar


def vae_loss(
    recon: torch.Tensor,
    target: torch.Tensor,
    mu: torch.Tensor,
    logvar: torch.Tensor,
    beta: float = 1.0,
    reduction: str = "mean",
):
    """
    Standard β-VAE loss for vector reconstruction.
      recon:  [B, F]  decoder output
      target: [B, F]  reconstruction target (here: last step features of window)
      mu, logvar:     latent moments
      beta:           weight for KL term
      reduction:      "mean" or "sum"
    Returns: (total_loss, recon_loss, kl)
    """
    if reduction not in ("mean", "sum"):
        raise ValueError("reduction must be 'mean' or 'sum'")

    # MSE reconstruction loss
    recon_loss = (recon - target).pow(2)
    recon_loss = recon_loss.mean() if reduction == "mean" else recon_loss.sum()

    # KL divergence per sample: -0.5 * sum(1 + logσ² - μ² - σ²)
    kl_per = -0.5 * (1 + logvar - mu.pow(2) - logvar.exp()).sum(dim=1)
    kl = kl_per.mean() if reduction == "mean" else kl_per.sum()

    total = recon_loss + beta * kl
    return total, recon_loss, kl

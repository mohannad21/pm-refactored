from __future__ import annotations
from dataclasses import dataclass
import copy
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import spectral_norm

# ============================================================
# Config
# ============================================================
@dataclass
class PsstConfig:
    input_dim: int
    d_model: int
    n_heads: int
    num_layers: int
    ff_dim: int
    dropout: float
    mask_ratio: float
    H: int
    gamma: float

# ============================================================
# Positional Encoding
# ============================================================
class SinusoidalPE(nn.Module):
    def __init__(self, d_model: int, max_len: int = 10000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2).float() *
                        (-torch.log(torch.tensor(10000.0)) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:x.size(1)].unsqueeze(0)

# ============================================================
# Encoder Block
# ============================================================
class EncoderBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, ff_dim: int, dropout: float):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.ln2 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            spectral_norm(nn.Linear(d_model, ff_dim)),
            nn.GELU(),
            nn.Dropout(dropout),
            spectral_norm(nn.Linear(ff_dim, d_model)),
        )
        self.do = nn.Dropout(dropout)

    def forward(self, x):
        h = self.ln1(x)
        h, _ = self.attn(h, h, h, need_weights=False)
        x = x + self.do(h)
        h = self.ln2(x)
        h = self.ff(h)
        x = x + self.do(h)
        return x

# ============================================================
# PSST Model
# ============================================================
class PSST(nn.Module):
    def __init__(self, cfg: PsstConfig, T: int):
        super().__init__()
        self.cfg = cfg
        self.T = int(T)
        F = cfg.input_dim

        # input projection
        self.inp = spectral_norm(nn.Linear(F, cfg.d_model))
        self.pe = SinusoidalPE(cfg.d_model)
        self.blocks = nn.ModuleList([
            EncoderBlock(cfg.d_model, cfg.n_heads, cfg.ff_dim, cfg.dropout)
            for _ in range(cfg.num_layers)
        ])
        self.ln = nn.LayerNorm(cfg.d_model)

        # pooling → latent
        self.to_latent = spectral_norm(nn.Linear(cfg.d_model, cfg.d_model))

        # transition h
        self.h1 = spectral_norm(nn.Linear(cfg.d_model, cfg.d_model))
        self.h2 = spectral_norm(nn.Linear(cfg.d_model, cfg.d_model))

        # decoder z → [T, F]
        self.dec1 = spectral_norm(nn.Linear(cfg.d_model, cfg.d_model))
        self.dec2 = spectral_norm(nn.Linear(cfg.d_model, self.T * F))

        self.do = nn.Dropout(cfg.dropout)
        self.act = nn.GELU()

    def encode_tokens(self, x: torch.Tensor) -> torch.Tensor:
        h = self.inp(x)
        h = self.pe(h)
        for blk in self.blocks:
            h = blk(h)
        return self.ln(h)

    def pool(self, h: torch.Tensor) -> torch.Tensor:
        z = h.mean(dim=1)
        return self.to_latent(self.act(z))

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.pool(self.encode_tokens(x))

    def transition(self, z: torch.Tensor) -> torch.Tensor:
        u = self.act(self.h1(z))
        u = self.do(u)
        u = self.h2(u)
        return z + u

    def decode_full(self, z: torch.Tensor, F: int) -> torch.Tensor:
        single = (z.dim() == 1)
        z_in = z.unsqueeze(0) if single else z
        h = self.act(self.dec1(z_in))
        y = self.dec2(h)
        if F != self.cfg.input_dim:
            raise ValueError(f"decode_full F={F} != cfg.input_dim={self.cfg.input_dim}")
        y = y.view(z_in.size(0), self.T, self.cfg.input_dim)
        return y[0] if single else y

    @staticmethod
    def make_mask(x: torch.Tensor, mask_ratio: float) -> torch.Tensor:
        B, T, F = x.shape
        num = int(round(T * F * mask_ratio))
        m = torch.zeros((B, T * F), dtype=torch.bool, device=x.device)
        if num > 0:
            for b in range(B):
                idx = torch.randperm(T * F, device=x.device)[:num]
                m[b, idx] = True
        return m.view(B, T, F)

    @staticmethod
    def masked_mse(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        if mask.sum() == 0:
            return pred.new_tensor(0.0)
        diff = (pred - target)[mask]
        return (diff * diff).mean()

# ============================================================
# EMA utilities
# ============================================================
@torch.no_grad()
def ema_update(student: nn.Module, teacher: nn.Module, decay: float):
    for p, t in zip(student.parameters(), teacher.parameters()):
        if p.requires_grad:
            t.lerp_(p, 1.0 - decay)

@torch.no_grad()
def clone_as_ema(m: nn.Module) -> nn.Module:
    ema = copy.deepcopy(m)
    for p in ema.parameters():
        p.requires_grad_(False)
    return ema

# ============================================================
# Latent Stats EMA
# ============================================================
class LatentEMA:
    def __init__(self, d, decay=0.999):
        self.decay = decay
        self.mu = torch.zeros(d)
        self.S = torch.eye(d)
        self.n = 1e-6

    @torch.no_grad()
    def update(self, z: torch.Tensor):
        b = z.shape[0]
        m_batch = z.mean(dim=0)
        s_batch = (z.T @ z) / b
        self.mu = self.decay * self.mu + (1 - self.decay) * m_batch
        self.S = self.decay * self.S + (1 - self.decay) * s_batch
        self.n += b

    @property
    def cov(self):
        cov = self.S - torch.ger(self.mu, self.mu)
        return cov + 1e-4 * torch.eye(len(self.mu), device=cov.device)

def mahalanobis(z, mu, cov_inv):
    diff = z - mu
    return (diff @ cov_inv * diff).sum(dim=-1)

# ============================================================
# Training Step
# ============================================================
def train_step(batch_windows, future_windows, model, model_ema, opt, stats_ema: LatentEMA, device):
    model.train()
    x = batch_windows.to(device)
    xfut = future_windows.to(device)  # shape: [B, H, T, F]

    # 1) Masked reconstruction
    mask = model.make_mask(x, model.cfg.mask_ratio)
    z = model.encode(x)
    y_hat = model.decode_full(z, x.shape[2])
    L_rec = model.masked_mse(y_hat, x, mask)

    # 2) Predictive alignment
    with torch.no_grad():
        z_tgt = torch.stack([model_ema.encode(xfut[:, s]) for s in range(model.cfg.H)], dim=1)
    z_roll, z_cur = [], z
    for _ in range(model.cfg.H):
        z_cur = model.transition(z_cur)
        z_roll.append(z_cur)
    z_roll = torch.stack(z_roll, dim=1)
    gammas = (model.cfg.gamma ** torch.arange(model.cfg.H, device=device)).view(1, -1, 1)
    L_pred = (F.mse_loss(z_roll, z_tgt, reduction='none') * gammas).mean()

    # 3) Bisimulation surrogate
    idx = torch.randperm(x.size(0), device=device)
    z_i, z_j = z, z[idx]
    with torch.no_grad():
        zi, zj = z_i.clone(), z_j.clone()
        yi, yj = [], []
        for _ in range(model.cfg.H):
            zi = model.transition(zi)
            zj = model.transition(zj)
            yi.append(model_ema.decode_full(zi, x.shape[2]))
            yj.append(model_ema.decode_full(zj, x.shape[2]))
        yi = torch.stack(yi, dim=1)
        yj = torch.stack(yj, dim=1)
        D_ij = F.mse_loss(yi, yj, reduction='none').mean(dim=(1,2,3))
    alpha = 1.0
    latent_dist = (z_i - z_j).pow(2).sum(dim=-1).sqrt()
    L_bisim = torch.relu(latent_dist - alpha * D_ij).mean()

    # 4) Stationary prior centering
    with torch.no_grad():
        stats_ema.update(z.detach())
        mu = stats_ema.mu.to(device)
        cov_inv = torch.linalg.inv(stats_ema.cov.to(device))
    L_prior = mahalanobis(z, mu, cov_inv).mean()

    # 5) Stability margin
    z_next = model.transition(z)
    dist_now = (z - mu).norm(dim=-1)
    dist_next = (z_next - mu).norm(dim=-1)
    m = 0.05 * dist_now.detach().std().clamp_min(1e-6)
    L_stab = torch.relu(dist_next - dist_now + m).mean()

    # Total loss
    loss = L_rec + 1.0*L_pred + 0.5*L_bisim + 0.1*L_prior + 0.2*L_stab

    # Optim step
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    ema_update(model, model_ema, decay=0.998)

    logs = dict(
        loss=float(loss.item()),
        L_rec=float(L_rec.item()),
        L_pred=float(L_pred.item()),
        L_bisim=float(L_bisim.item()),
        L_prior=float(L_prior.item()),
        L_stab=float(L_stab.item()),
    )
    return logs

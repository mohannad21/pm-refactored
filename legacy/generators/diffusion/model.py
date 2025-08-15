import torch
from torch import nn
import math

def sinusoidal_time_emb(timesteps: torch.Tensor, dim: int):
    # timesteps: [B] int64
    device = timesteps.device
    half = dim // 2
    freqs = torch.exp(-math.log(10000) * torch.arange(0, half, device=device).float() / half)
    args  = timesteps.float().unsqueeze(1) * freqs.unsqueeze(0)  # [B, half]
    emb = torch.cat([torch.sin(args), torch.cos(args)], dim=1)
    if dim % 2 == 1:
        emb = torch.nn.functional.pad(emb, (0,1))
    return emb  # [B, dim]

class ResBlock1D(nn.Module):
    def __init__(self, channels, cond_dim, time_dim, dilation=1, dropout=0.0):
        super().__init__()
        self.norm1 = nn.GroupNorm(8, channels)
        self.act   = nn.SiLU()
        self.conv1 = nn.Conv1d(channels, channels, kernel_size=3, padding=dilation, dilation=dilation)
        self.norm2 = nn.GroupNorm(8, channels)
        self.drop  = nn.Dropout(dropout)
        self.conv2 = nn.Conv1d(channels, channels, kernel_size=3, padding=1, dilation=1)
        # FiLM-like scale/shift from time & cond embeddings
        self.to_time = nn.Linear(time_dim, channels*2)
        self.to_cond = nn.Linear(cond_dim, channels*2)

    def forward(self, x, t_emb, c_emb):
        # x: [B, C, H], t_emb/c_emb: [B, D]
        scale_t, shift_t = self.to_time(t_emb).chunk(2, dim=1)  # [B, C], [B, C]
        scale_c, shift_c = self.to_cond(c_emb).chunk(2, dim=1)
        h = self.norm1(x)
        h = h * (1 + scale_t.unsqueeze(-1)) + shift_t.unsqueeze(-1)
        h = h * (1 + scale_c.unsqueeze(-1)) + shift_c.unsqueeze(-1)
        h = self.act(h)
        h = self.conv1(h)
        h = self.norm2(h)
        h = self.act(h)
        h = self.drop(h)
        h = self.conv2(h)
        return x + h

class TemporalEpsNet(nn.Module):
    """
    Predicts epsilon for a FUTURE latent trajectory x0: [B, d, H]
    conditioned on current latent z_cond: [B, d]
    """
    def __init__(self, latent_dim: int, horizon: int, channels: int = 256, num_blocks: int = 6, dropout: float = 0.1):
        super().__init__()
        self.latent_dim = latent_dim
        self.horizon    = horizon
        self.in_proj  = nn.Conv1d(latent_dim, channels, kernel_size=1)
        self.out_proj = nn.Conv1d(channels, latent_dim, kernel_size=1)
        time_dim = channels
        cond_dim = channels
        self.time_mlp = nn.Sequential(
            nn.Linear(channels, channels*4), nn.SiLU(), nn.Linear(channels*4, time_dim)
        )
        self.cond_mlp = nn.Sequential(
            nn.Linear(latent_dim, channels), nn.SiLU(), nn.Linear(channels, cond_dim)
        )
        # stack residual dilated blocks (cycle dilations 1,2,4,1,2,4,...)
        dilations = [2**(i % 3) for i in range(num_blocks)]
        self.blocks = nn.ModuleList([
            ResBlock1D(channels, cond_dim, time_dim, dilation=d, dropout=dropout) for d in dilations
        ])

    def forward(self, x_noisy, timesteps, z_cond):
        # x_noisy: [B, d, H], timesteps: [B], z_cond: [B, d]
        h = self.in_proj(x_noisy)
        t_emb = sinusoidal_time_emb(timesteps, h.size(1))
        t_emb = self.time_mlp(t_emb)
        c_emb = self.cond_mlp(z_cond)
        for blk in self.blocks:
            h = blk(h, t_emb, c_emb)
        eps = self.out_proj(h)
        return eps

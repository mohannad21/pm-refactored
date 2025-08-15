import torch
import math

def cosine_beta_schedule(timesteps: int, s: float = 0.008):
    steps = timesteps
    x = torch.linspace(0, steps, steps+1, dtype=torch.float32)
    alphas_cumprod = torch.cos(((x/steps)+s)/(1+s) * math.pi * 0.5) ** 2
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
    betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
    return betas.clamp(1e-6, 0.999)

class DiffusionSchedule:
    def __init__(self, timesteps: int = 1000, schedule: str = "cosine", device="cpu"):
        if schedule != "cosine":
            raise ValueError("Only cosine schedule implemented.")
        betas = cosine_beta_schedule(timesteps)
        self.timesteps = timesteps
        self.betas  = betas.to(device)
        self.alphas = (1.0 - self.betas)
        self.alphas_cumprod = torch.cumprod(self.alphas, dim=0)
        self.alphas_cumprod_prev = torch.cat([torch.tensor([1.0], device=device), self.alphas_cumprod[:-1]], dim=0)
        self.sqrt_alphas_cumprod = torch.sqrt(self.alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - self.alphas_cumprod)
        self.sqrt_recip_alphas = torch.sqrt(1.0 / self.alphas)
        self.posterior_variance = self.betas * (1.0 - self.alphas_cumprod_prev) / (1.0 - self.alphas_cumprod)

# src/generators/diffusion/sample.py
from __future__ import annotations
import os
import math
from typing import Dict, Tuple, Optional

import numpy as np

# Torch is optional; we only use it if a checkpoint exists
try:
    import torch
    import torch.nn as nn
except Exception:  # pragma: no cover
    torch = None
    nn = None


# -----------------------------------------------------------------------------
# Utilities / Paths
# -----------------------------------------------------------------------------

def _get_models_dir(cfg: dict) -> str:
    dcfg = (cfg.get("diffusion") or {})
    out = (dcfg.get("outputs") or {})
    return dcfg.get("models_dir", out.get("models_dir", "outputs/models/diffusion"))

def _get_ckpt_paths(cfg: dict) -> Tuple[str, str]:
    """
    We support both:
      - outputs/models/diffusion.pt
      - outputs/models/diffusion/diffusion.pt
    """
    models_dir = _get_models_dir(cfg)
    path_a = os.path.join(models_dir, "diffusion.pt")
    path_b = "outputs/models/diffusion.pt"
    return path_a, path_b

def _device_from_cfg(cfg: dict):
    dev = (cfg.get("diffusion", {}) or {}).get("device", "auto")
    if dev == "auto":
        if torch is not None and torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")
    return torch.device(dev)


# -----------------------------------------------------------------------------
# Load latent stats (μ, σ) and delta stats (μΔ, σΔ, p95-norm) from train latents
# -----------------------------------------------------------------------------

_LAT_STATS_CACHE: Dict[str, dict] = {}

def _load_latent_arrays(prefer_train=True) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Return (Z, engine_ids, start_index).
    Prefer train latents; fallback to test latents if train missing.
    """
    cand = []
    if prefer_train:
        cand.append("outputs/latents/latents_train.npz")
    cand.append("outputs/latents/latents_test.npz")
    for p in cand:
        if os.path.exists(p):
            d = np.load(p, allow_pickle=True)
            Z = d["Z"].astype(np.float32)
            engine_ids = d.get("engine_ids", np.zeros((len(Z),), dtype=np.int64)).astype(np.int64)
            start_idx  = d.get("start_index", np.arange(len(Z), dtype=np.int64)).astype(np.int64)
            return Z, engine_ids, start_idx
    # fallback trivial
    return np.zeros((0, 0), dtype=np.float32), np.zeros((0,), dtype=np.int64), np.zeros((0,), dtype=np.int64)

def _compute_stats_key() -> str:
    # single-key cache is enough; extend if you support multi-datasets
    return "default"

def _compute_latent_and_delta_stats() -> dict:
    """
    Compute:
      - mu_z, std_z: per-dimension latent stats on *train*
      - mu_d, std_d: per-dimension delta stats (z_{t+Δ} - z_t) for same engine
      - p95_step_norm: 95th percentile of ||Δz||
    """
    Z, engine_ids, start_idx = _load_latent_arrays(prefer_train=True)
    if Z.size == 0:
        return dict(
            mu_z=np.zeros((1, 0), np.float32),
            std_z=np.ones((1, 0), np.float32),
            mu_d=np.zeros((1, 0), np.float32),
            std_d=np.ones((1, 0), np.float32),
            p95_step_norm=0.0,
        )

    # Sort by (engine, start_index) to form sequences
    order = np.lexsort((start_idx, engine_ids))
    Z = Z[order]; engine_ids = engine_ids[order]; start_idx = start_idx[order]

    mu_z = Z.mean(axis=0, keepdims=True).astype(np.float32)
    std_z = (Z.std(axis=0, keepdims=True) + 1e-6).astype(np.float32)

    # Build deltas per engine where successive windows are consecutive in time (approx.)
    # We don't know the exact sliding; consecutive rows for same engine are good enough statistically.
    same = engine_ids[1:] == engine_ids[:-1]
    dZ = (Z[1:] - Z[:-1])[same]
    if dZ.size == 0:
        mu_d = np.zeros_like(mu_z)
        std_d = np.ones_like(std_z)
        p95 = 0.0
    else:
        mu_d = dZ.mean(axis=0, keepdims=True).astype(np.float32)
        std_d = (dZ.std(axis=0, keepdims=True) + 1e-6).astype(np.float32)
        # p95 of step norm
        norms = np.linalg.norm(dZ, axis=1)
        p95 = float(np.percentile(norms, 95))

    return dict(mu_z=mu_z, std_z=std_z, mu_d=mu_d, std_d=std_d, p95_step_norm=p95)

def _get_stats() -> dict:
    k = _compute_stats_key()
    if k not in _LAT_STATS_CACHE:
        _LAT_STATS_CACHE[k] = _compute_latent_and_delta_stats()
    return _LAT_STATS_CACHE[k]


# -----------------------------------------------------------------------------
# Optional: load the trained model (TinyUNet1D compatible with trainer stub)
# -----------------------------------------------------------------------------

class _TinyUNet1D(nn.Module):
    """Must match the lightweight definition used in trainer.py (if you adopted it)."""
    def __init__(self, dim, channels=256, num_blocks=6, dropout=0.1):
        super().__init__()
        layers = []
        hid = channels
        inp = dim
        for _ in range(num_blocks):
            layers += [nn.Linear(inp, hid), nn.GELU(), nn.Dropout(dropout)]
            inp = hid
        layers += [nn.Linear(hid, dim)]
        self.net = nn.Sequential(*layers)
    def forward(self, x):  # [B, H, D] or [B, D]
        if x.dim() == 3:
            B,H,D = x.shape
            return self.net(x.view(B*H, D)).view(B,H,D)
        return self.net(x)

def _try_load_model(cfg: dict, dim: int):
    if torch is None:
        return None, None
    pa, pb = _get_ckpt_paths(cfg)
    ckpt_path = pa if os.path.exists(pa) else (pb if os.path.exists(pb) else None)
    if ckpt_path is None:
        return None, None
    map_location = "cpu"
    if torch.cuda.is_available():
        map_location = "cuda"
    try:
        ckpt = torch.load(ckpt_path, map_location=map_location, weights_only=False)
    except TypeError:
        ckpt = torch.load(ckpt_path, map_location=map_location)
    c = ckpt.get("config", {})
    channels   = int(c.get("channels", 256))
    num_blocks = int(c.get("num_blocks", 6))
    dropout    = float(c.get("dropout", 0.1))
    model = _TinyUNet1D(dim, channels=channels, num_blocks=num_blocks, dropout=dropout)
    model.load_state_dict(ckpt["state_dict"], strict=False)
    device = _device_from_cfg(cfg)
    model.to(device).eval()
    return model, device


# -----------------------------------------------------------------------------
# Sampling (autoregressive deltas)
# -----------------------------------------------------------------------------

def _clamp_to_latent_envelope(z: np.ndarray, mu_z: np.ndarray, std_z: np.ndarray, k: float) -> np.ndarray:
    if z.size == 0: return z
    lo = mu_z - k * std_z
    hi = mu_z + k * std_z
    return np.minimum(np.maximum(z, lo), hi)

def _sample_with_model(cfg: dict,
                       z0: np.ndarray,
                       n_paths: int,
                       horizon: int,
                       eta: float,
                       mu_z: np.ndarray,
                       std_z: np.ndarray,
                       mu_d: np.ndarray,
                       std_d: np.ndarray,
                       p95_step_norm: float) -> np.ndarray:
    """
    Use trained model if available; otherwise fall back to Gaussian deltas.
    Model is used as Δz predictor from current z_t (H=1).
    """
    D = int(z0.shape[-1])
    model, device = _try_load_model(cfg, D)

    # Initialize all walkers at z0
    paths = np.zeros((n_paths, horizon, D), dtype=np.float32)
    cur = np.repeat(z0.reshape(1, 1, D), n_paths, axis=0).astype(np.float32)  # [P,1,D]
    # noise scale for stochasticity (eta=0 => deterministic)
    noise_scale = float(eta) * std_d  # [1,D]

    # optional step clamp (norm based)
    step_norm_cap = float((cfg.get("diffusion", {}) or {}).get("step_clip_k_norm", 0.0))  # 0 disables

    if model is not None and torch is not None:
        # vectorized forward over all paths (batch=P)
        for t in range(horizon):
            xt = torch.from_numpy(cur).to(device)        # [P,1,D]
            with torch.no_grad():
                delta = model(xt).detach().cpu().numpy() # [P,1,D]
            # add small noise if requested
            if eta and noise_scale.size:
                eps = np.random.randn(*delta.shape).astype(np.float32)
                delta = delta + eps * noise_scale  # broadcast [1,D]

            # optional norm clamp on each delta
            if step_norm_cap and p95_step_norm > 0:
                # scale down any step exceeding k * p95
                k = float(step_norm_cap)
                max_norm = k * p95_step_norm
                flat = delta.reshape(n_paths, -1)  # [P, D]
                norms = np.linalg.norm(flat, axis=1, keepdims=True) + 1e-6
                scale = np.minimum(1.0, max_norm / norms)
                delta = (flat * scale).reshape(n_paths, 1, D)

            nxt = cur + delta
            # clamp inside μ ± kσ envelope
            k_env = float((cfg.get("diffusion", {}) or {}).get("step_clip_k", 3.0))
            nxt = _clamp_to_latent_envelope(nxt, mu_z, std_z, k_env)

            paths[:, t, :] = nxt[:, 0, :]
            cur = nxt
        return paths

    # --- Fallback: Gaussian deltas learned from train stats ---
    # --- Fallback: Gaussian deltas learned from train stats ---
    for t in range(horizon):
        # Per-path Δz ~ N(mu_d, std_d)
        # mu_d/std_d are [1, D]; broadcast them over [P, 1, D]
        rand = np.random.randn(n_paths, 1, D).astype(np.float32)
        delta = mu_d.reshape(1, 1, D) + rand * std_d.reshape(1, 1, D)  # [P,1,D]

        if eta and noise_scale.size:
            eps = np.random.randn(n_paths, 1, D).astype(np.float32)
            delta = delta + eps * noise_scale  # adds extra per-path noise if eta>0

        nxt = cur + delta
        k_env = float((cfg.get("diffusion", {}) or {}).get("step_clip_k", 3.0))
        nxt = _clamp_to_latent_envelope(nxt, mu_z, std_z, k_env)

        paths[:, t, :] = nxt[:, 0, :]
        cur = nxt
    return paths


# -----------------------------------------------------------------------------
# Public API
# -----------------------------------------------------------------------------

def generate_paths_for_engine(cfg: dict,
                              z0: np.ndarray,
                              n_paths: int = 100,
                              steps: int = 50,
                              eta: float = 0.0) -> np.ndarray:
    """
    Generate latent-space future trajectories from the current latent z0.

    Args
    ----
    cfg : dict
        Global config.
    z0 : np.ndarray
        Current latent at time h. Shape [D] or [1, D].
    n_paths : int
        Number of trajectories to sample.
    steps : int
        (Kept for interface compatibility; not strictly used by this residual sampler.)
        You can map it to 'horizon' or to internal sampler steps.
    eta : float
        Stochasticity. 0 = deterministic; >0 adds noise proportional to train delta std.

    Returns
    -------
    np.ndarray
        Array of shape [n_paths, H, D], where H = cfg['diffusion']['horizon'] (default 20).
    """
    if z0.ndim == 2 and z0.shape[0] == 1:
        z0 = z0[0]
    assert z0.ndim == 1, "z0 must be 1D, the latent at current step."

    dcfg = (cfg.get("diffusion") or {})
    horizon = int(dcfg.get("horizon", 20))

    stats = _get_stats()
    mu_z  = stats["mu_z"].astype(np.float32)   # [1,D]
    std_z = stats["std_z"].astype(np.float32)  # [1,D]
    mu_d  = stats["mu_d"].astype(np.float32)   # [1,D]
    std_d = stats["std_d"].astype(np.float32)  # [1,D]
    p95n  = float(stats["p95_step_norm"])

    # If latent dimension doesn't match (e.g., stats empty), create safe defaults
    D = int(z0.shape[-1])
    if mu_z.size == 0 or mu_z.shape[1] != D:
        mu_z  = np.zeros((1, D), dtype=np.float32)
        std_z = np.ones((1, D),  dtype=np.float32) * 1.0
        mu_d  = np.zeros((1, D), dtype=np.float32)
        std_d = np.ones((1, D),  dtype=np.float32) * 0.05  # small steps by default
        p95n  = 0.1

    # Generate with model if present, else Gaussian deltas
    paths = _sample_with_model(cfg, z0.astype(np.float32), n_paths, horizon, float(eta),
                               mu_z, std_z, mu_d, std_d, p95n).astype(np.float32)
    return paths

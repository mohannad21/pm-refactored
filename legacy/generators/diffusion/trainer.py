# src/generators/diffusion/trainer.py
from __future__ import annotations
import os
import math
import time
from typing import Tuple, Dict, Optional

import numpy as np

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from src.utils import get_logger

log = get_logger("diffusion_train")


# -----------------------------------------------------------------------------
# Config helpers / paths
# -----------------------------------------------------------------------------

def _get_models_dir(cfg: dict) -> str:
    dcfg = (cfg.get("diffusion") or {})
    out = (dcfg.get("outputs") or {})
    return dcfg.get("models_dir", out.get("models_dir", "outputs/models/diffusion"))

def _ensure_dir(p: str):
    os.makedirs(p, exist_ok=True)

def _device_from_cfg(cfg: dict) -> torch.device:
    dev = (cfg.get("diffusion") or {}).get("device", "auto")
    if dev == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(dev)

def _seed_everything(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# -----------------------------------------------------------------------------
# Data: build (z_t -> Δz_t) pairs on the fly from latents_*.npz
# -----------------------------------------------------------------------------

def _load_latents_npz(prefer_train=True) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Return Z [N,D], engine_ids [N], start_index [N].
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
    return np.zeros((0, 0), np.float32), np.zeros((0,), np.int64), np.zeros((0,), np.int64)

def _build_delta_pairs(Z: np.ndarray, engine_ids: np.ndarray, start_idx: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Build training pairs (x=z_t, y=Δz_t=z_{t+1}-z_t) where consecutive items belong to the same engine.
    """
    if Z.size == 0:
        return np.zeros((0, 0), np.float32), np.zeros((0, 0), np.float32)
    # Sort by (engine, start_index)
    order = np.lexsort((start_idx, engine_ids))
    Z = Z[order]; engine_ids = engine_ids[order]
    same = engine_ids[1:] == engine_ids[:-1]
    if not np.any(same):
        return np.zeros((0, Z.shape[1]), np.float32), np.zeros((0, Z.shape[1]), np.float32)
    x = Z[:-1][same]                              # [M, D]  z_t
    y = (Z[1:] - Z[:-1])[same]                    # [M, D]  Δz_t
    return x.astype(np.float32), y.astype(np.float32)


class DeltaDataset(Dataset):
    def __init__(self, x: np.ndarray, y: np.ndarray):
        assert x.shape == y.shape
        self.x = x
        self.y = y
    def __len__(self):
        return self.x.shape[0]
    def __getitem__(self, idx):
        return torch.from_numpy(self.x[idx]), torch.from_numpy(self.y[idx])


# -----------------------------------------------------------------------------
# Model: Tiny MLP that maps z_t -> Δz_t (same as the one used in sample.py)
# -----------------------------------------------------------------------------

class TinyUNet1D(nn.Module):
    def __init__(self, dim: int, channels: int = 256, num_blocks: int = 6, dropout: float = 0.1):
        super().__init__()
        layers = []
        hid = channels
        inp = dim
        for _ in range(num_blocks):
            layers += [nn.Linear(inp, hid), nn.GELU(), nn.Dropout(dropout)]
            inp = hid
        layers += [nn.Linear(hid, dim)]
        self.net = nn.Sequential(*layers)
    def forward(self, x):           # x: [B,D]
        return self.net(x)          # Δz_hat: [B,D]


# -----------------------------------------------------------------------------
# Training
# -----------------------------------------------------------------------------

def _make_loaders(cfg: dict) -> Tuple[DataLoader, Optional[DataLoader], int]:
    Ztr, Etr, Str = _load_latents_npz(prefer_train=True)
    Zva, Eva, Sva = _load_latents_npz(prefer_train=False)

    if Ztr.size == 0:
        raise RuntimeError(
            "No latents found. Run the latent step first: `python main.py --steps latent`."
        )

    Xtr, Ytr = _build_delta_pairs(Ztr, Etr, Str)
    Xva, Yva = _build_delta_pairs(Zva, Eva, Sva)

    if Xtr.size == 0:
        raise RuntimeError("Could not form any (z_t, Δz_t) pairs from train latents.")

    batch_size = int((cfg.get("diffusion") or {}).get("batch_size", 64))
    train_ds = DeltaDataset(Xtr, Ytr)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=False)

    val_loader = None
    if Xva.size > 0:
        val_ds = DeltaDataset(Xva, Yva)
        val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, drop_last=False)

    dim = Xtr.shape[1]
    return train_loader, val_loader, dim


def _eval_loss(model: nn.Module, loader: DataLoader, device: torch.device, crit) -> float:
    model.eval()
    loss_sum = 0.0
    n = 0
    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(device).float()
            yb = yb.to(device).float()
            pred = model(xb)
            loss = crit(pred, yb)
            loss_sum += float(loss.item()) * xb.size(0)
            n += xb.size(0)
    return loss_sum / max(1, n)


def train(cfg: dict) -> Dict[str, float]:
    """
    Train delta-predictor diffusion backbone (z_t -> Δz_t).
    Saves the best model to:
      - <models_dir>/diffusion.pt
      - outputs/models/diffusion.pt (compat path)

    Returns: {"best_val_loss": float, "final_train_loss": float}
    """
    dcfg = (cfg.get("diffusion") or {})
    epochs       = int(dcfg.get("epochs", 50))
    lr           = float(dcfg.get("lr", 1e-4))
    weight_decay = float(dcfg.get("weight_decay", 1e-4))
    channels     = int(dcfg.get("channels", 256))
    num_blocks   = int(dcfg.get("num_blocks", 6))
    dropout      = float(dcfg.get("dropout", 0.1))
    seed         = int(dcfg.get("seed", 42))

    _seed_everything(seed)

    train_loader, val_loader, dim = _make_loaders(cfg)

    device = _device_from_cfg(cfg)
    model = TinyUNet1D(dim, channels=channels, num_blocks=num_blocks, dropout=dropout).to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    crit = nn.MSELoss()

    best_val = math.inf
    best_epoch = -1
    last_train_loss = math.inf

    models_dir = _get_models_dir(cfg)
    _ensure_dir(models_dir)

    # train loop
    for ep in range(1, epochs + 1):
        model.train()
        ep_loss_sum = 0.0
        n_seen = 0
        t0 = time.time()
        for xb, yb in train_loader:
            xb = xb.to(device).float()
            yb = yb.to(device).float()

            opt.zero_grad(set_to_none=True)
            pred = model(xb)
            loss = crit(pred, yb)
            loss.backward()
            # optional gradient clipping (keep stability)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            opt.step()

            ep_loss_sum += float(loss.item()) * xb.size(0)
            n_seen += xb.size(0)

        last_train_loss = ep_loss_sum / max(1, n_seen)

        # validation
        val_loss = None
        if val_loader is not None:
            val_loss = _eval_loss(model, val_loader, device, crit)

        took = time.time() - t0
        if val_loss is not None:
            log.info(f"epoch {ep:03d}/{epochs}  train={last_train_loss:.6f}  val={val_loss:.6f}  ({took:.1f}s)")
            # track best
            if val_loss < best_val:
                best_val = val_loss
                best_epoch = ep
                _save_checkpoint(cfg, model, dim, channels, num_blocks, dropout, best_val, best_epoch)
        else:
            log.info(f"epoch {ep:03d}/{epochs}  train={last_train_loss:.6f}  ({took:.1f}s)")
            # if no val loader, still save last as best
            best_val = last_train_loss
            best_epoch = ep
            _save_checkpoint(cfg, model, dim, channels, num_blocks, dropout, best_val, best_epoch)

    log.info(f"Saved diffusion model to {_primary_ckpt_path(cfg)} (best_epoch={best_epoch}, best_val={best_val:.6f})")
    return {"best_val_loss": float(best_val), "final_train_loss": float(last_train_loss)}


# -----------------------------------------------------------------------------
# Checkpointing (compatible with sample.py loader)
# -----------------------------------------------------------------------------

def _primary_ckpt_path(cfg: dict) -> str:
    return os.path.join(_get_models_dir(cfg), "diffusion.pt")

def _compat_ckpt_path() -> str:
    # legacy/compat location so sampler can find it if models_dir differs
    return "outputs/models/diffusion.pt"

def _save_checkpoint(cfg: dict,
                     model: nn.Module,
                     dim: int,
                     channels: int,
                     num_blocks: int,
                     dropout: float,
                     best_val: float,
                     best_epoch: int):
    ckpt = {
        "state_dict": model.state_dict(),
        "config": {
            "dim": dim,
            "channels": channels,
            "num_blocks": num_blocks,
            "dropout": dropout,
            # keep diffusion block for future extensibility
            "trainer": "delta_predictor",
        },
        "meta": {
            "best_val_loss": float(best_val),
            "best_epoch": int(best_epoch),
        }
    }
    path = _primary_ckpt_path(cfg)
    _ensure_dir(os.path.dirname(path))
    torch.save(ckpt, path)

    # also save to compat path
    compat = _compat_ckpt_path()
    _ensure_dir(os.path.dirname(compat))
    try:
        torch.save(ckpt, compat)
    except Exception:
        pass

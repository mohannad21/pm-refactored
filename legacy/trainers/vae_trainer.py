# src/trainers/vae_trainer.py
import os, json, math, argparse, random
import numpy as np
import torch
from torch import optim
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
from src.models.backbones.patchtst import PatchTSTEncoder

from src.utils import get_logger, clear_and_create_dir, read_yaml
from src.data_preprocessing.datasets import NPZWindowsDataset, make_holdout_indices
from src.models.vae import SequenceVAE, VAEConfig, vae_loss

log = get_logger("vae_train")

def seed_everything(seed: int):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


def evaluate(model, dl, device, beta: float):
    model.eval()
    tot, n = 0.0, 0
    with torch.no_grad():
        for xb, yb in dl:
            xb = xb.to(device); yb = yb.to(device)
            recon, mu, logvar = model(xb)
            loss, _, _ = vae_loss(recon, yb, mu, logvar, beta)
            bs = xb.size(0)
            tot += loss.item() * bs
            n += bs
    return (tot / max(1, n))


def train(cfg: dict):
    vae_cfg = (cfg.get("vae") or {})
    windows_root = vae_cfg.get("windows_root", "datasets/05_windows")
    train_npz = os.path.join(windows_root, "train", "windows_train.npz")
    test_npz  = os.path.join(windows_root, "test",  "windows_test.npz")

    out_models = vae_cfg.get("outputs", {}).get("models_dir", "outputs/models")
    out_plots  = "outputs/training_plots"
    os.makedirs(out_models, exist_ok=True); os.makedirs(out_plots, exist_ok=True)

    # --- device selection (auto) ---
    device_str = str((vae_cfg.get("device", "auto") or "auto")).lower()
    if device_str in ("auto", ""):
        if torch.cuda.is_available():
            device = torch.device("cuda")
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            device = torch.device("mps")
        else:
            device = torch.device("cpu")
    else:
        try:
            device = torch.device(device_str)
        except Exception:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log.info(f"Using device: {device}")

    # --- hyperparams ---
    seed = int(vae_cfg.get("seed", 42))
    seed_everything(seed)
    bsz = int(vae_cfg.get("batch_size", 256))
    pin_memory = (device.type == "cuda")   # avoid warning on CPU
    normal_only = bool(vae_cfg.get("normal_only", True))
    label_keep = [0] if normal_only else None
    val_source = str(vae_cfg.get("val_source", "test")).lower()   # "test" or "holdout"
    val_fraction = float(vae_cfg.get("val_fraction", 0.1))

    # --- datasets ---
    ds_full = NPZWindowsDataset(train_npz, label_keep=label_keep)
    N, T, F = ds_full.X.shape
    if F == 0 or N == 0:
        log.warning(f"Empty dataset in {train_npz}; nothing to train.")
        return

    # choose validation set
    ds_val = None
    if val_source == "test":
        # use windows_test if available; also filter to normal-only if requested
        try:
            ds_val_try = NPZWindowsDataset(test_npz, label_keep=label_keep)
            if len(ds_val_try) > 0:
                ds_val = ds_val_try
                log.info(f"Validation from TEST: N={len(ds_val)}")
        except Exception:
            pass

    if ds_val is None:
        # internal holdout split from train
        tr_idx, va_idx = make_holdout_indices(len(ds_full), val_fraction=val_fraction, seed=seed)
        from torch.utils.data import Subset
        ds_train = Subset(ds_full, tr_idx)
        ds_val   = Subset(ds_full, va_idx)
        log.info(f"Validation from HOLDOUT: train={len(ds_train)}, val={len(ds_val)}")
    else:
        ds_train = ds_full
        log.info(f"Training set: N={len(ds_train)}")

    dl_tr = DataLoader(ds_train, batch_size=bsz, shuffle=True, num_workers=0, pin_memory=pin_memory)
    dl_va = DataLoader(ds_val,   batch_size=bsz, shuffle=False, num_workers=0, pin_memory=pin_memory)

    # === Build the exact model/backbone config FROM YAML (with sane fallbacks) ===
    # defaults come from dataclass so they stay in one place
    _defaults = VAEConfig(input_dim=F)
    cfg_model = VAEConfig(
        input_dim=F,
        latent_dim=int(vae_cfg.get("latent_dim", _defaults.latent_dim)),
        d_model=int(vae_cfg.get("d_model", _defaults.d_model)),
        nhead=int(vae_cfg.get("nhead", _defaults.nhead)),
        num_layers=int(vae_cfg.get("num_layers", _defaults.num_layers)),
        dropout=float(vae_cfg.get("dropout", _defaults.dropout)),
        beta=float(vae_cfg.get("beta", _defaults.beta)),
        recon_mode=str(vae_cfg.get("recon_mode", _defaults.recon_mode)),
    )

    # backbone knobs (not in VAEConfig)
    patch_len    = int(vae_cfg.get("patch_len", 16))
    patch_stride = int(vae_cfg.get("patch_stride", 8))

    # ---- LOG EVERYTHING WE'LL USE (before training) ----
    used = {
        "data": {
            "train_windows": int(len(ds_train) if hasattr(ds_train, "__len__") else N),
            "val_windows": int(len(ds_val) if hasattr(ds_val, "__len__") else 0),
            "window_length_T": int(T),
            "num_features_F": int(F),
            "label_filtered_to_normal_only": bool(normal_only),
        },
        "device": str(device),
        "training": {
            "batch_size": bsz,
            "epochs": int(vae_cfg.get("epochs", 30)),
            "lr": float(vae_cfg.get("lr", 1e-3)),
            "weight_decay": float(vae_cfg.get("weight_decay", 1e-4)),
            "early_stopping_patience": int(vae_cfg.get("early_stopping_patience", 7)),
            "val_source": val_source,
            "val_fraction": val_fraction,
            "seed": seed,
        },
        "vae_model": {
            "input_dim": cfg_model.input_dim,
            "latent_dim": cfg_model.latent_dim,
            "d_model": cfg_model.d_model,
            "nhead": cfg_model.nhead,
            "num_layers": cfg_model.num_layers,
            "dropout": cfg_model.dropout,
            "beta": cfg_model.beta,
            "recon_mode": cfg_model.recon_mode,
        },
        "backbone": {
            "type": "patchtst",
            "d_model": cfg_model.d_model,
            "nhead": cfg_model.nhead,
            "num_layers": cfg_model.num_layers,
            "patch_len": patch_len,
            "stride": patch_stride,
            "dropout": cfg_model.dropout,
        },
        "outputs": {
            "models_dir": out_models,
            "plots_dir": out_plots,
        },
    }
    log.info("Using configuration:\n" + json.dumps(used, indent=2))

    # --- backbone & model ---
    bb = PatchTSTEncoder(
        d_model=cfg_model.d_model,
        nhead=cfg_model.nhead,
        num_layers=cfg_model.num_layers,
        patch_len=patch_len,
        stride=patch_stride,
        dropout=cfg_model.dropout,
    )

    model = SequenceVAE(cfg_model, backbone=bb).to(device)

    epochs = int(vae_cfg.get("epochs", 30))
    lr = float(vae_cfg.get("lr", 1e-3))
    wd = float(vae_cfg.get("weight_decay", 1e-4))
    opt = optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)

    beta = cfg_model.beta
    best_val = float("inf")
    train_curve, val_curve = [], []
    patience = int(vae_cfg.get("early_stopping_patience", 7))
    bad = 0

    ckpt_path = os.path.join(out_models, "vae_best.pt")

    for ep in range(1, epochs + 1):
        # --- train ---
        model.train()
        tot, n = 0.0, 0
        for xb, yb in dl_tr:
            xb = xb.to(device); yb = yb.to(device)
            opt.zero_grad()
            recon, mu, logvar = model(xb)
            loss, _, _ = vae_loss(recon, yb, mu, logvar, beta)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            bs = xb.size(0)
            tot += loss.item() * bs
            n += bs
        tr_loss = tot / max(1, n)
        train_curve.append(tr_loss)

        # --- validate ---
        va_loss = evaluate(model, dl_va, device, beta)
        val_curve.append(va_loss)

        log.info(f"epoch {ep:03d}/{epochs}  train={tr_loss:.6f}  val={va_loss:.6f}")

        # checkpoint on best val (include backbone metadata + used cfg)
        if va_loss < best_val:
            best_val = va_loss
            bad = 0
            ckpt_blob = {
                "state_dict": model.state_dict(),
                "config": vars(model.cfg),  # save exactly what we trained with
                "backbone": {"type": "patchtst", "kwargs": {
                    "d_model": cfg_model.d_model,
                    "nhead": cfg_model.nhead,
                    "num_layers": cfg_model.num_layers,
                    "patch_len": patch_len,
                    "stride": patch_stride,
                    "dropout": cfg_model.dropout,
                }},
            }
            torch.save(ckpt_blob, ckpt_path)
            # meta
            try:
                with open(os.path.join(out_models, "vae_meta.json"), "w", encoding="utf-8") as f:
                    json.dump({"best_val": best_val, "features": ds_full.features, "seed": seed}, f, indent=2)
            except Exception:
                pass
        else:
            bad += 1
            if bad >= patience:
                log.info(f"Early stopping at epoch {ep} (no val improvement for {patience} epochs).")
                break

    # plots (optional)
    try:
        fig_path = os.path.join(out_plots, "vae_train_val_loss.png")
        plt.figure()
        plt.plot(train_curve, label="train")
        plt.plot(val_curve, label="val")
        plt.xlabel("epoch"); plt.ylabel("loss"); plt.title("VAE loss")
        plt.legend(); plt.tight_layout(); plt.savefig(fig_path, dpi=160)
    except Exception as e:
        log.warning(f"Could not save loss plot: {e}")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="projects/TURBOFAN/config.yaml")
    args = ap.parse_args()
    cfg = read_yaml(args.config)
    train(cfg)

if __name__ == "__main__":
    main()


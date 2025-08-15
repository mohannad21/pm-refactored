# src/trainers/psst_trainer.py
from __future__ import annotations
import os, math, json
from typing import Dict, Optional, Tuple, List
from torch.utils.data import Dataset, DataLoader, Subset
import numpy as np
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fnn
from torch.utils.data import Dataset, DataLoader
from torch.cuda.amp import GradScaler
from torch import amp
from src.utils import get_logger, read_yaml
from src.models.psst import PSST, PsstConfig, ema_update, clone_as_ema
from torch.utils.data import Subset

log = get_logger("psst_train")

# -------------------------
# Dataset that keeps indices to future windows
# -------------------------
class WindowsWithIndex(Dataset):
    def __init__(self, npz_path: str, normals_only: bool = True):
        d = np.load(npz_path, allow_pickle=True)
        self.X = d["X"].astype(np.float32)      # [N,T,F]
        self.labels = d.get("labels", None)
        self.engine = d.get("engine_ids", None)
        self.start  = d.get("start_index", None)
        if normals_only and self.labels is not None and self.labels.size == len(self.X):
            mask = (self.labels == 0)
        else:
            mask = np.ones((len(self.X),), dtype=bool)
        # apply mask
        self.X = self.X[mask]
        self.engine = (self.engine[mask] if self.engine is not None else None)
        self.start  = (self.start[mask] if self.start is not None else None)

        self.N, self.T, self.F = self.X.shape

        # build lookup for (engine, start) -> idx
        self._key_to_idx = {}
        if self.engine is not None and self.start is not None:
            for i in range(self.N):
                self._key_to_idx[(int(self.engine[i]), int(self.start[i]))] = i

    def __len__(self):
        return self.N

    def __getitem__(self, i):
        # return x and (engine,start) if known
        x = torch.from_numpy(self.X[i])  # [T,F]
        e = int(self.engine[i]) if self.engine is not None else -1
        s = int(self.start[i])  if self.start  is not None else -1
        return x, e, s

    def future_indices(self, e: int, s: int, sliding: int, H: int) -> List[int]:
        out = []
        if e < 0 or s < 0:
            return out
        for h in range(1, H + 1):
            key = (e, s + h * sliding)
            j = self._key_to_idx.get(key, None)
            out.append(-1 if j is None else j)
        return out


# -------------------------
# Small helpers
# -------------------------
def _read_defaults(cfg: dict, F: int, T: int) -> Tuple[PsstConfig, dict]:
    # Basic sanity on data dims coming from windowing
    if not isinstance(F, int) or not isinstance(T, int) or F <= 0 or T <= 0:
        raise ValueError(f"Invalid window dimensions from data: F={F}, T={T}")

    if not isinstance(cfg, dict):
        raise TypeError("cfg must be a dict loaded from YAML.")

    psst = cfg.get("psst", None)
    if not isinstance(psst, dict) or not psst:
        raise RuntimeError(
            "Missing or empty 'psst' section in the YAML. "
            "Ensure configs/turbofan.yaml contains a populated 'psst:' block."
        )

    def _req(keys, cast=float, name=None):
        """
        Read a required key (or alias list) from psst, cast it, else raise.
        Example: _req(['n_heads','heads'], int, 'n_heads/heads')
        """
        keys = [keys] if isinstance(keys, str) else list(keys)
        for k in keys:
            if k in psst and psst[k] is not None:
                try:
                    return cast(psst[k])
                except Exception as e:
                    raise ValueError(f"Invalid value for psst.{k}={psst[k]!r}: {e}") from e
        disp = name or keys[0]
        raise KeyError(f"Required key missing in YAML: psst.{disp}")

    # ---- model (all required) ----
    d_model    = _req("d_model", int)
    n_heads    = _req(["n_heads", "heads"], int, "n_heads/heads")
    num_layers = _req(["num_layers", "layers"], int, "num_layers/layers")
    ff_dim     = _req(["ff_dim", "ff"], int, "ff_dim/ff")
    dropout    = _req("dropout", float)
    mask_ratio = _req("mask_ratio", float)
    H          = _req("H", int)
    gamma      = _req("gamma", float)

    # ---- training (all required) ----
    epochs        = _req("epochs", int)
    batch         = _req("batch", int)
    lr            = _req("lr", float)
    weight_decay  = _req("weight_decay", float)
    ema_net       = _req("ema_net", float)
    ema_stats     = _req("ema_stats", float)
    stab_margin_k = _req("stab_margin_k", float)
    alpha_bisim   = _req("alpha_bisim", float)

    # ---- weights: support either flat keys (w_pred, ...) or a nested 'weights' block ----
    wblk = psst.get("weights", {}) if isinstance(psst.get("weights", {}), dict) else {}
    def _req_w(flat_key: str, nested_key: str):
        if flat_key in psst and psst[flat_key] is not None:
            return float(psst[flat_key])
        if nested_key in wblk and wblk[nested_key] is not None:
            return float(wblk[nested_key])
        raise KeyError(f"Required loss weight missing: psst.{flat_key} or psst.weights.{nested_key}")

    w_pred  = _req_w("w_pred",  "pred")
    w_bisim = _req_w("w_bisim", "bisim")
    w_prior = _req_w("w_prior", "prior")
    w_stab  = _req_w("w_stab",  "stab")

    # Final validation of sensible ranges
    if epochs <= 0:         raise ValueError("psst.epochs must be > 0")
    if batch <= 0:          raise ValueError("psst.batch must be > 0")
    if d_model <= 0:        raise ValueError("psst.d_model must be > 0")
    if n_heads <= 0:        raise ValueError("psst.n_heads/heads must be > 0")
    if num_layers <= 0:     raise ValueError("psst.num_layers/layers must be > 0")
    if ff_dim <= 0:         raise ValueError("psst.ff_dim/ff must be > 0")
    if not (0 <= dropout < 1):     raise ValueError("psst.dropout must be in [0,1)")
    if not (0 <= mask_ratio <= 1): raise ValueError("psst.mask_ratio must be in [0,1]")
    if H <= 0:              raise ValueError("psst.H must be > 0")

    c = PsstConfig(
        input_dim = F,
        d_model   = d_model,
        n_heads   = n_heads,
        num_layers= num_layers,
        ff_dim    = ff_dim,
        dropout   = dropout,
        mask_ratio= mask_ratio,
        H         = H,
        gamma     = gamma,
    )

    train = {
        "epochs":        epochs,
        "batch":         batch,
        "lr":            lr,
        "weight_decay":  weight_decay,
        "ema_net":       ema_net,
        "ema_stats":     ema_stats,
        "stab_margin_k": stab_margin_k,
        "alpha_bisim":   alpha_bisim,
        "weights": {
            "pred":  w_pred,
            "bisim": w_bisim,
            "prior": w_prior,
            "stab":  w_stab,
        },
    }

    return c, train

def _sliding_from_cfg(cfg: dict) -> int:
    return int(((cfg.get("windowing") or {}).get("sliding", None)) or ((cfg.get("windowing") or {}).get("future", 16)) or 32)


# -------------------------
# Training
# -------------------------
@torch.no_grad()
def _eval_epoch(model: PSST,
                enc_ema: nn.Module,
                dl: DataLoader,
                device: torch.device,
                Fdim: int,
                H: int,
                gamma: float,
                sliding: int,
                w: dict,
                mask_ratio: float) -> float:
    model.eval()
    tot, n = 0.0, 0
    for xb, eids, starts in dl:
        xb = xb.to(device).float()  # [B,T,F]
        B = xb.size(0)

        # same masking policy as train
        mask = PSST.make_mask(xb, mask_ratio)
        x_masked = xb.clone()
        x_masked[mask] = 0.0

        # forward
        z = model.encode(x_masked)
        y_hat = model.decode_full(z, Fdim)
        L_rec = PSST.masked_mse(y_hat, xb, mask)

        # predictive alignment to EMA latents (if future windows exist)
        L_pred = y_hat.new_tensor(0.0)
        # gather all needed futures once
        fut_idx = []
        for i in range(B):
            ei = int(eids[i].item()); si = int(starts[i].item())
            fut_idx.append([(ei, si + s * sliding) for s in range(1, H + 1)])
        flat_need = [pair for row in fut_idx for pair in row]

        # Build index->row lookup from the underlying dataset if available
        ds_under = getattr(dl.dataset, "dataset", dl.dataset)  # handles Subset
        id2idx = getattr(ds_under, "_key_to_idx", None)

        z_map = {}
        if id2idx:
            need_idx = sorted(set([id2idx.get(k, -1) for k in flat_need if id2idx.get(k, -1) >= 0]))
            if need_idx:
                X_need = torch.from_numpy(ds_under.X[need_idx]).to(device).float()
                z_need = enc_ema.encode(X_need)
                z_map = {need_idx[j]: z_need[j] for j in range(len(need_idx))}

        z_roll = z
        for s in range(1, H + 1):
            z_roll = model.transition(z_roll)
            # build targets
            tgt = []
            for i in range(B):
                pair = fut_idx[i][s - 1]
                j = id2idx.get(pair, -1) if id2idx else -1
                tgt.append(z_map[j] if j >= 0 else z_roll[i].detach())
            z_tgt = torch.stack(tgt, dim=0)
            L_pred = L_pred + (gamma ** (s - 1)) * Fnn.mse_loss(z_roll, z_tgt)

        # (lightweight) bisim/prior/stab can be included; here we mirror train:
        # Prior & stability use running mu/var from train; in eval we omit them
        # to keep evaluation deterministic/fast. If you prefer parity, pass mu_ema/var_ema.

        loss = L_rec + w["pred"] * L_pred
        tot += float(loss.item()) * B
        n += B
    return tot / max(1, n)



def train(cfg: dict) -> Dict[str, float]:
    """
    Train PSST with a held-out validation split.
    Logs train & val loss each epoch, checkpoints on best val, and early-stops.
    """
    # ---- paths & data ----
    vae_cfg = (cfg.get("vae") or {})
    windows_root = vae_cfg.get("windows_root", "datasets/05_windows")
    train_npz = os.path.join(windows_root, "train", "windows_train.npz")

    ds = WindowsWithIndex(train_npz, normals_only=True)
    if ds.N == 0 or ds.F == 0:
        log.warning("PSST: empty training set — did you run windows + have normal data?")
        return {"best_val_loss": float("inf"), "final_train_loss": float("inf")}

    Fdim, Tlen = ds.F, ds.T

    # ---- cfg & knobs ----
    c, train_cfg = _read_defaults(cfg, Fdim, Tlen)
    psst_yaml = (cfg.get("psst") or {})
    epochs_yaml = int(psst_yaml.get("epochs", train_cfg.get("epochs", 120)))
    train_cfg["epochs"] = epochs_yaml  # override whatever default might linger

    log.info(
        f"PSST resolved config → epochs={train_cfg['epochs']} "
        f"batch={train_cfg.get('batch')} lr={train_cfg.get('lr')} "
        f"H={c.H} T={Tlen} F={Fdim}"
    )
    H = int(c.H)
    gamma = float(c.gamma)
    sliding = _sliding_from_cfg(cfg)

    psst_cfg = (cfg.get("psst") or {})
    val_fraction = float(psst_cfg.get("val_fraction", 0.1))
    seed = int(psst_cfg.get("seed", 42))
    patience = int(psst_cfg.get("early_stopping_patience", 10))

    # ---- device ----
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ---- model + EMA ----
    model = PSST(c, Tlen).to(device)
    enc_ema = clone_as_ema(model)   # EMA copy (encoder/decoder live in one module)
    dec_ema = enc_ema               # alias for clarity (used in bisim)

    opt = torch.optim.AdamW(model.parameters(),
                            lr=train_cfg["lr"], weight_decay=train_cfg["weight_decay"])
    scaler = GradScaler(enabled=torch.cuda.is_available())

    # stats EMA (for prior/stability terms)
    mu_ema = torch.zeros(c.d_model, device=device)
    var_ema = torch.ones(c.d_model, device=device)
    ema_stats_decay = float(train_cfg["ema_stats"])

    # ---- split: train / val ----
    rng = np.random.default_rng(seed)
    idx = np.arange(ds.N)
    rng.shuffle(idx)
    v = max(1, int(round(len(idx) * val_fraction)))
    val_idx = idx[:v]
    tr_idx = idx[v:]

    from torch.utils.data import Subset
    ds_train = Subset(ds, tr_idx)
    ds_val   = Subset(ds, val_idx)

    pin = (device.type == "cuda")
    dl = DataLoader(ds_train, batch_size=train_cfg["batch"], shuffle=True,
                    drop_last=False, num_workers=0, pin_memory=pin)
    dl_val = DataLoader(ds_val, batch_size=train_cfg["batch"], shuffle=False,
                        drop_last=False, num_workers=0, pin_memory=pin)

    log.info(f"PSST: train windows={len(ds_train)}  val windows={len(ds_val)}  (T={Tlen}, F={Fdim})")

    # ---- bookkeeping ----
    w = train_cfg["weights"]
    best_val = float("inf")
    best_epoch = -1
    bad = 0
    last_train = float("inf")

    # ---- small eval (validation) routine ----
    @torch.no_grad()
    def _eval_epoch() -> float:
        model.eval()
        tot, n = 0.0, 0
        # access underlying WindowsWithIndex for index lookup
        base_ds = dl_val.dataset.dataset if isinstance(dl_val.dataset, Subset) else ds
        id2idx = getattr(base_ds, "_key_to_idx", {})

        for xb, eids, starts in dl_val:
            xb = xb.to(device).float()                      # [B,T,F]
            B = xb.size(0)

            # masking like train
            mask = PSST.make_mask(xb, c.mask_ratio)
            x_masked = xb.clone()
            x_masked[mask] = 0.0

            z = model.encode(x_masked)                      # [B,D]
            y_hat = model.decode_full(z, Fdim)              # [B,T,F]
            L_rec = PSST.masked_mse(y_hat, xb, mask)

            # predictive alignment to EMA latents (no grads)
            # collect all needed future indices once
            fut_pairs = [[(int(eids[i]), int(starts[i]) + s*sliding) for s in range(1, H+1)]
                         for i in range(B)]
            need_idx = sorted(set([id2idx.get(p, -1) for row in fut_pairs for p in row]))
            need_idx = [j for j in need_idx if j >= 0]

            z_map = {}
            if need_idx:
                X_need = torch.from_numpy(base_ds.X[need_idx]).to(device).float()
                z_need = enc_ema.encode(X_need)             # [K,D]
                z_map = {need_idx[k]: z_need[k] for k in range(len(need_idx))}

            L_pred = y_hat.new_tensor(0.0)
            z_roll = z
            for s in range(1, H+1):
                z_roll = model.transition(z_roll)
                # targets from z_map when available; else self-target
                tgt = []
                for i in range(B):
                    pair = (int(eids[i]), int(starts[i]) + s*sliding)
                    j = id2idx.get(pair, -1)
                    tgt.append(z_map[j] if j >= 0 else z_roll[i].detach())
                z_tgt = torch.stack(tgt, dim=0)
                L_pred = L_pred + (gamma ** (s-1)) * Fnn.mse_loss(z_roll, z_tgt)

            # Validation loss = recon + pred (omit bisim/prior/stab for speed/stability)
            loss = L_rec + w["pred"] * L_pred

            tot += float(loss.item()) * B
            n += B
        return tot / max(1, n)

    # ---- training loop ----
    EPOCHS = int(train_cfg["epochs"])

    for epoch in range(1, EPOCHS + 1):

        model.train()
        tot, n = 0.0, 0

        for xb, eids, starts in dl:
            xb = xb.to(device).float()                      # [B,T,F]
            B = xb.size(0)

            # --- masking ---
            with torch.no_grad():
                mask = PSST.make_mask(xb, c.mask_ratio)     # [B,T,F] (bool)
                x_masked = xb.clone()
                x_masked[mask] = 0.0

            with amp.autocast('cuda', enabled=torch.cuda.is_available()):
                # encode & masked reconstruction
                z = model.encode(x_masked)                  # [B,D]
                y_hat = model.decode_full(z, Fdim)          # [B,T,F]
                L_rec = PSST.masked_mse(y_hat, xb, mask)

                # predictive rollouts aligned to EMA-encoded futures
                # gather needed future indices once
                fut_idx = [ds.future_indices(int(eids[i].item()), int(starts[i].item()), sliding, H)
                           for i in range(B)]
                need = sorted(set([j for row in fut_idx for j in row if j >= 0]))

                z_map = {}
                if need:
                    X_need = torch.from_numpy(ds.X[need]).to(device).float()
                    z_need = enc_ema.encode(X_need)         # [K,D]
                    z_map = {need[k]: z_need[k] for k in range(len(need))}

                L_pred = y_hat.new_tensor(0.0)
                z_roll = z
                for s in range(1, H + 1):
                    z_roll = model.transition(z_roll)       # ẑ_{t+s}
                    tgt = []
                    for b in range(B):
                        j = fut_idx[b][s - 1] if s - 1 < len(fut_idx[b]) else -1
                        tgt.append(z_map[j] if j >= 0 else z_roll[b].detach())
                    z_tgt = torch.stack(tgt, dim=0)
                    L_pred = L_pred + (gamma ** (s - 1)) * Fnn.mse_loss(z_roll, z_tgt)

                # bisimulation surrogate (adjacent same-engine pairs)
                L_bisim = y_hat.new_tensor(0.0)
                cnt_b = 0
                for b in range(1, B):
                    if int(eids[b].item()) != int(eids[b-1].item()):
                        continue
                    zi = z[b-1]; zj = z[b]
                    zi_r, zj_r = zi, zj
                    mse_steps = []
                    for _ in range(H):
                        zi_r = model.transition(zi_r)
                        zj_r = model.transition(zj_r)
                        with torch.no_grad():
                            yi = dec_ema.decode_full(zi_r, Fdim)
                            zj_hat = dec_ema.decode_full(zj_r, Fdim)
                        mse_steps.append(Fnn.mse_loss(yi, zj_hat, reduction="mean"))
                    D_ij = torch.stack(mse_steps).mean()
                    pen = torch.relu(torch.linalg.norm(zi - zj, ord=2) -
                                     float(train_cfg["alpha_bisim"]) * D_ij)
                    L_bisim = L_bisim + pen
                    cnt_b += 1
                if cnt_b > 0:
                    L_bisim = L_bisim / cnt_b

                # prior & stability (use running μ/σ estimates)
                with torch.no_grad():
                    mu_ema.copy_(ema_stats_decay * mu_ema + (1.0 - ema_stats_decay) * z.mean(dim=0))
                    var_new = z.var(dim=0).clamp_min(1e-6)
                    var_ema.copy_(ema_stats_decay * var_ema + (1.0 - ema_stats_decay) * var_new)
                    std_mean = torch.sqrt(var_ema).mean()
                    margin = float(train_cfg["stab_margin_k"]) * float(std_mean.item())

                diff = z - mu_ema
                L_prior = (diff * diff / var_ema).mean()

                z_next = model.transition(z)
                d1 = torch.linalg.norm(z_next - mu_ema, dim=1)
                d0 = torch.linalg.norm(z - mu_ema, dim=1)
                L_stab = torch.relu(d1 - d0 + margin).mean()

                loss = (L_rec
                        + w["pred"]  * L_pred
                        + w["bisim"] * L_bisim
                        + w["prior"] * L_prior
                        + w["stab"]  * L_stab)

            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(opt)
            scaler.update()

            # EMA network update
            with torch.no_grad():
                ema_update(model, enc_ema, float(train_cfg["ema_net"]))

            tot += float(loss.item()) * B
            n += B

        last_train = tot / max(1, n)

        # ---- validation ----
        val_loss = _eval_epoch()

        # ---- log & checkpoint/early-stop ----
        if val_loss < best_val:
            best_val = val_loss
            best_epoch = epoch
            bad = 0
            _save_ckpt(cfg, model, enc_ema, mu_ema, var_ema, best_val, best_epoch)
        else:
            bad += 1

        log.info(
            f"epoch {epoch:03d}/{train_cfg['epochs']}  "
            f"train={last_train:.6f}  val={val_loss:.6f}  "
            f"(best_val={best_val:.6f} @ {best_epoch})"
        )

        if bad >= patience:
            log.info(f"Early stopping at epoch {epoch} (no val improvement for {patience} epochs).")
            break

    log.info(f"PSST training done. Best val={best_val:.6f} (epoch {best_epoch}).")
    return {"best_val_loss": float(best_val), "final_train_loss": float(last_train)}



# -------------------------
# Checkpointing
# -------------------------
def _models_dir(cfg: dict) -> str:
    # keep using existing dir — no new folders
    return ((cfg.get("vae") or {}).get("outputs") or {}).get("models_dir", "outputs/models")

def _save_ckpt(cfg: dict, model: PSST, ema: nn.Module, mu: torch.Tensor, var: torch.Tensor, best: float, epoch: int):
    md = _models_dir(cfg)
    os.makedirs(md, exist_ok=True)
    path = os.path.join(md, "psst_best.pt")
    blob = {
        "state_dict": model.state_dict(),
        "ema_state":  ema.state_dict(),
        "config": {
            "input_dim": model.cfg.input_dim,
            "d_model": model.cfg.d_model,
            "n_heads": model.cfg.n_heads,
            "num_layers": model.cfg.num_layers,
            "ff_dim": model.cfg.ff_dim,
            "dropout": model.cfg.dropout,
            "mask_ratio": model.cfg.mask_ratio,
            "H": model.cfg.H,
            "gamma": model.cfg.gamma,
            "T": model.T,
        },
        "stats": {
            "mu": mu.detach().cpu().numpy(),
            "var": var.detach().cpu().numpy(),
            "best": float(best),
            "best_epoch": int(epoch),
        }
    }
    torch.save(blob, path)

# src/latent/encode_psst.py
from __future__ import annotations
import os
import numpy as np
import pandas as pd
import torch
from joblib import dump as joblib_dump
from sklearn.decomposition import PCA

from src.utils import get_logger, read_yaml
from src.models.psst import PSST, PsstConfig

log = get_logger("psst_encode")

@torch.no_grad()
def _load_ckpt(cfg: dict, device: torch.device):
    md = ((cfg.get("vae") or {}).get("outputs") or {}).get("models_dir", "outputs/models")
    path = os.path.join(md, "psst_best.pt")
    if not os.path.exists(path):
        raise FileNotFoundError(f"PSST checkpoint not found: {path}. Run --steps train_psst first.")
    try:
        blob = torch.load(path, map_location=device, weights_only=False)
    except TypeError:  # older torch without this arg
        blob = torch.load(path, map_location=device)

    c = blob["config"]
    cfgm = PsstConfig(
        input_dim=int(c["input_dim"]),
        d_model=int(c["d_model"]),
        n_heads=int(c["n_heads"]),
        num_layers=int(c["num_layers"]),
        ff_dim=int(c["ff_dim"]),
        dropout=float(c["dropout"]),
        mask_ratio=float(c["mask_ratio"]),
        H=int(c["H"]),
        gamma=float(c["gamma"]),
    )
    T = int(c["T"])

    model = PSST(cfgm, T).to(device)
    model.load_state_dict(blob["state_dict"], strict=True)

    # prefer EMA encoder if present
    ema = PSST(cfgm, T).to(device)
    try:
        ema.load_state_dict(blob["ema_state"], strict=False)
        use = ema
        log.info(f"Loaded PSST checkpoint (EMA) from {path} | d_model={cfgm.d_model}, T={T}")
    except Exception:
        use = model
        log.info(f"Loaded PSST checkpoint (MODEL) from {path} | d_model={cfgm.d_model}, T={T}")

    mu = torch.from_numpy(blob["stats"]["mu"]).to(device).float()
    var = torch.from_numpy(blob["stats"]["var"]).to(device).float()
    return use.eval(), mu, var

def _load_npz(path: str) -> dict:
    d = np.load(path, allow_pickle=True)
    return {
        "X": d["X"].astype(np.float32),
        "labels": d.get("labels", np.array([], np.int64)),
        "engine_ids": d.get("engine_ids", np.array([], np.int64)),
        "start_index": d.get("start_index", np.array([], np.int64)),
        "engine_files": d.get("engine_files", np.array([], dtype=object)),
        "features": [str(x) for x in d.get("features", np.array([], dtype=object)).tolist()] if "features" in d else [],
    }

@torch.no_grad()
def _encode_all(model: PSST, X: np.ndarray, batch: int, device: torch.device) -> np.ndarray:
    if X.size == 0:
        return np.empty((0, model.cfg.d_model), np.float32)
    Z = []
    for i in range(0, X.shape[0], batch):
        xb = torch.from_numpy(X[i:i+batch]).to(device)  # [B,T,F]
        z = model.encode(xb)                            # [B,D]
        Z.append(z.detach().cpu().numpy())
    return np.concatenate(Z, axis=0).astype(np.float32)

def run(cfg: dict):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    vae_cfg = (cfg.get("vae") or {})
    windows_root = vae_cfg.get("windows_root", "datasets/05_windows")
    train_npz = os.path.join(windows_root, "train", "windows_train.npz")
    test_npz  = os.path.join(windows_root, "test",  "windows_test.npz")

    outs = (vae_cfg.get("outputs") or {})
    latents_dir = outs.get("latents_dir", "outputs/latents")
    dash_dir    = outs.get("dash_dir",    "outputs/dash_data")
    os.makedirs(latents_dir, exist_ok=True)
    os.makedirs(dash_dir, exist_ok=True)

    try:
        model, mu, var = _load_ckpt(cfg, device)
    except Exception as e:
        log.warning(f"Failed to load PSST checkpoint: {e}")
        return

    if not os.path.exists(train_npz):
        log.warning(f"Train windows not found: {train_npz}")
        return

    # load windows
    dtr = _load_npz(train_npz)
    dte = _load_npz(test_npz) if os.path.exists(test_npz) else {"X": np.empty((0,1,0), np.float32)}

    log.info(f"Windows (train): X={tuple(dtr['X'].shape)}, labels={dtr['labels'].shape}, engines={dtr['engine_ids'].shape}")
    log.info(f"Windows (test) : X={tuple(dte['X'].shape)}")

    if dtr["X"].size == 0:
        log.warning("PSST encode: empty train windows; abort.")
        return

    batch = int((cfg.get("psst") or {}).get("encode_batch", 512))
    log.info(f"Encoding latents on device={device} | batch={batch}")
    z_tr = _encode_all(model, dtr["X"], batch, device)
    z_te = _encode_all(model, dte["X"], batch, device) if dte["X"].size else np.empty((0, z_tr.shape[1]), np.float32)

    log.info(f"Latents (train): Z={z_tr.shape}")
    if z_te.size:
        log.info(f"Latents (test) : Z={z_te.shape}")

    # save latents (distinct filenames so VAE latents remain)
    tr_path = os.path.join(latents_dir, "latents_train_psst.npz")
    np.savez_compressed(tr_path,
        Z=z_tr, labels=dtr["labels"], engine_ids=dtr["engine_ids"], start_index=dtr["start_index"],
        features=np.array(dtr.get("features", []), dtype=object)
    )
    log.info(f"Wrote {tr_path}")

    te_path = None
    if dte["X"].size:
        te_path = os.path.join(latents_dir, "latents_test_psst.npz")
        np.savez_compressed(te_path,
            Z=z_te, labels=dte["labels"], engine_ids=dte["engine_ids"], start_index=dte["start_index"],
            features=np.array(dte.get("features", []), dtype=object)
        )
        log.info(f"Wrote {te_path}")

    # PCA on normal-only train (if available)
    labels_tr = dtr["labels"]
    if labels_tr.size and labels_tr.shape[0] == z_tr.shape[0] and (labels_tr == 0).any():
        z_for_pca = z_tr[labels_tr == 0]
        log.info(f"PCA fit on normal-only train: {z_for_pca.shape[0]} points")
    else:
        z_for_pca = z_tr
        log.info(f"PCA fit on ALL train latents: {z_for_pca.shape[0]} points")

    pca = PCA(n_components=2, random_state=0)
    pca.fit(z_for_pca)
    pca_path = os.path.join(latents_dir, "pca_psst.joblib")
    joblib_dump(pca, pca_path)
    try:
        evr = getattr(pca, "explained_variance_ratio_", None)
        if evr is not None:
            log.info(f"PCA explained variance ratio: [{evr[0]:.3f}, {evr[1]:.3f}]")
    except Exception:
        pass
    log.info(f"Wrote {pca_path}")

    # Dash background & focus (PSST-suffixed files)
    bg = pca.transform(z_tr[labels_tr == 0]) if (labels_tr.size and (labels_tr == 0).any()) else pca.transform(z_tr)
    bg_path = os.path.join(dash_dir, "emb_background_psst.parquet")
    pd.DataFrame({"x": bg[:,0], "y": bg[:,1]}).to_parquet(bg_path, index=False)
    log.info(f"Wrote {bg_path}  ({bg.shape[0]} points)")

    if dte["X"].size:
        emb_te = pca.transform(z_te)
        look_back = dtr["X"].shape[1] if dtr["X"].ndim == 3 else 1
        cycle_origin = (dte["start_index"].astype(np.int64) + look_back) if dte["start_index"].size else np.full((emb_te.shape[0],), -1, np.int64)
        engine_files = dte.get("engine_files", ["unknown.parquet"] * emb_te.shape[0])
        labels_te = dte.get("labels", np.full((emb_te.shape[0],), -1))
        focus = pd.DataFrame({
            "x": emb_te[:,0], "y": emb_te[:,1],
            "label": labels_te.tolist(),
            "cycle_origin": cycle_origin.tolist(),
            "engine_file": list(engine_files),
            "latent_index": list(range(len(emb_te))),
        })
        focus_path = os.path.join(dash_dir, "emb_focus_all_psst.parquet")
        focus.to_parquet(focus_path, index=False)
        log.info(f"Wrote {focus_path}  ({emb_te.shape[0]} points)")

    log.info("PSST encode finished successfully.")

def main():
    import argparse, sys
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="projects/TURBOFAN/config.yaml")
    args = ap.parse_args()
    cfg = read_yaml(args.config)
    run(cfg)

if __name__ == "__main__":
    main()


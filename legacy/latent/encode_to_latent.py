# src/latent/encode_to_latent.py
# src/latent/encode_to_latent.py
import os
import glob
import argparse
import numpy as np
import pandas as pd
import torch
from sklearn.decomposition import PCA
from joblib import dump as joblib_dump

from src.utils import get_logger, read_yaml, clear_and_create_dir
from src.models.vae import SequenceVAE, VAEConfig

log = get_logger("latent_encode")


def _device_from_cfg(vae_cfg: dict) -> torch.device:
    """Resolve device; support 'auto' and graceful fallback."""
    device_str = str((vae_cfg.get("device", "auto") or "auto")).lower()
    if device_str in ("auto", ""):
        if torch.cuda.is_available():
            return torch.device("cuda")
        # Apple M1/M2 (optional)
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    try:
        return torch.device(device_str)
    except Exception:
        log.warning(f"Unknown device '{device_str}', falling back to auto.")
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _load_npz(path: str) -> dict:
    """
    Load a windows or latents npz and return a dict with expected keys.
    """
    if not os.path.exists(path):
        log.warning(f"NPZ not found: {path}")
        return {
            "X": np.empty((0, 1, 0), np.float32),
            "labels": np.array([], dtype=np.int64),
            "engine_ids": np.array([], dtype=np.int64),
            "start_index": np.array([], dtype=np.int64),
            "features": [],
            "engine_files": [],
        }
    d = np.load(path, allow_pickle=True)
    return {
        "X": d["X"].astype(np.float32) if "X" in d else np.empty((0, 1, 0), np.float32),
        "labels": d.get("labels", np.array([], dtype=np.int64)),
        "engine_ids": d.get("engine_ids", np.array([], dtype=np.int64)),
        "start_index": d.get("start_index", np.array([], dtype=np.int64)),
        "features": [str(x) for x in d.get("features", np.array([], dtype=object)).tolist()]
        if "features" in d
        else [],
        "engine_files": [str(x) for x in d.get("engine_files", np.array([], dtype=object)).tolist()]
        if "engine_files" in d
        else [],
    }


def _map_engine_to_file(normalized_dir: str, split: str) -> dict[int, str]:
    """
    Map engine_id -> normalized parquet basename for the given split.
    Assumes one engine per file (as produced by the pipeline).
    """
    pattern = os.path.join(normalized_dir, f"engine_*_FD*_{split}.parquet")
    mapping: dict[int, str] = {}
    for fp in glob.glob(pattern):
        try:
            df = pd.read_parquet(fp, columns=["engine_id"])
            if df.empty:
                continue
            eid = int(df["engine_id"].iloc[0])
            mapping[eid] = os.path.basename(fp)
        except Exception as e:
            log.warning(f"Mapping skip {fp}: {e}")
    return mapping


@torch.no_grad()
def _encode_mu(model: SequenceVAE, X: np.ndarray, device: torch.device, batch_size: int = 512) -> np.ndarray:
    """
    Encode windows X -> Î¼ (latent mean). X: [N, T, F]
    """
    if X.size == 0:
        return np.empty((0, model.cfg.latent_dim), dtype=np.float32)
    zs = []
    for i in range(0, X.shape[0], batch_size):
        xb = torch.from_numpy(X[i:i + batch_size]).to(device)
        _, mu, _ = model.encode(xb)
        zs.append(mu.detach().cpu().numpy())
    return np.concatenate(zs, axis=0)


def run(cfg: dict):
    """
    Encode train/test windows to latent space with VAE, fit PCA on NORMAL-ONLY train latents,
    and write:
      - outputs/latents/latents_train.npz (Z + metadata)
      - outputs/latents/latents_test.npz  (Z + metadata)
      - outputs/latents/pca.joblib
      - outputs/dash_data/emb_background.parquet        (normal-only train projected to 2D)
      - outputs/dash_data/emb_focus_all.parquet         (test projected to 2D with metadata)
    """
    vae_cfg = (cfg.get("vae") or {})
    device = _device_from_cfg(vae_cfg)

    windows_root = vae_cfg.get("windows_root", "datasets/05_windows")
    train_npz = os.path.join(windows_root, "train", "windows_train.npz")
    test_npz = os.path.join(windows_root, "test", "windows_test.npz")

    outs = (vae_cfg.get("outputs") or {})
    models_dir = outs.get("models_dir", "outputs/models")
    latents_dir = outs.get("latents_dir", "outputs/latents")
    dash_dir = outs.get("dash_dir", "outputs/dash_data")
    os.makedirs(latents_dir, exist_ok=True)
    os.makedirs(dash_dir, exist_ok=True)

    # Load trained VAE (rebuild backbone if present)
    ckpt_path = os.path.join(models_dir, "vae_best.pt")
    if not os.path.exists(ckpt_path):
        log.warning(f"Checkpoint not found: {ckpt_path}. Run train_vae first.")
        return
    try:
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    except TypeError:
        ckpt = torch.load(ckpt_path, map_location=device)

    bb = None
    bb_meta = ckpt.get("backbone")
    if isinstance(bb_meta, dict) and bb_meta.get("type") == "patchtst":
        from src.models.backbones.patchtst import PatchTSTEncoder
        bb = PatchTSTEncoder(**bb_meta.get("kwargs", {}))

    model = SequenceVAE(VAEConfig(**ckpt["config"]), backbone=bb).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    # Load windows
    dtr = _load_npz(train_npz)
    dte = _load_npz(test_npz)

    if dtr["X"].size == 0:
        log.warning("Train windows are empty; aborting encode.")
        return

    batch_size = int(vae_cfg.get("encode_batch_size", 512))

    # Encode Î¼
    z_tr = _encode_mu(model, dtr["X"], device, batch_size=batch_size)
    z_te = _encode_mu(model, dte["X"], device, batch_size=batch_size) if dte["X"].size else np.empty(
        (0, model.cfg.latent_dim), np.float32
    )

    # Save raw latents (for forecasters, etc.)
    np.savez_compressed(
        os.path.join(latents_dir, "latents_train.npz"),
        Z=z_tr,
        labels=dtr["labels"],
        engine_ids=dtr["engine_ids"],
        start_index=dtr["start_index"],
        features=np.array(dtr["features"], dtype=object),
    )
    np.savez_compressed(
        os.path.join(latents_dir, "latents_test.npz"),
        Z=z_te,
        labels=dte["labels"],
        engine_ids=dte["engine_ids"],
        start_index=dte["start_index"],
        features=np.array(dte["features"], dtype=object),
    )

    # --- PCA fit on NORMAL-ONLY train latents (if labels exist) ---
    labels_tr = dtr["labels"]
    if labels_tr.size:
        mask_norm = (labels_tr == 0)
        if mask_norm.sum() > 0:
            z_tr_for_pca = z_tr[mask_norm]
            log.info(f"PCA fit on normal-only train: {int(mask_norm.sum())} / {len(z_tr)} points.")
        else:
            z_tr_for_pca = z_tr
            log.warning("No normal (label==0) points in train; PCA fit on all train latents.")
    else:
        z_tr_for_pca = z_tr
        log.warning("Train labels missing; PCA fit on all train latents.")

    pca = PCA(n_components=2, random_state=0)
    pca.fit(z_tr_for_pca)
    joblib_dump(pca, os.path.join(latents_dir, "pca.joblib"))

    # Background cloud = NORMAL-ONLY (if available), else all train
    if labels_tr.size and labels_tr.shape[0] == z_tr.shape[0] and (labels_tr == 0).any():
        emb_bg = pca.transform(z_tr[labels_tr == 0])
    else:
        emb_bg = pca.transform(z_tr)

    bg_df = pd.DataFrame({"x": emb_bg[:, 0], "y": emb_bg[:, 1]})
    bg_out = os.path.join(dash_dir, "emb_background.parquet")
    bg_df.to_parquet(bg_out, index=False)
    # Only sanity-check when we actually used normal-only points above
    if labels_tr.size and (labels_tr == 0).any():
        expected = int((labels_tr == 0).sum())
        if len(bg_df) != expected:
            log.warning(f"BG count {len(bg_df)} != normal-train count {expected}")
    log.info(f"Saved background embedding: {bg_out} ({len(bg_df)} points)")

    # Focus trajectories for test (if any)
    if z_te.size:
        emb_te = pca.transform(z_te)

        look_back = dtr["X"].shape[1] if dtr["X"].ndim == 3 else 1
        cycle_origin = (
            dte["start_index"].astype(np.int64) + look_back
            if dte["start_index"].size
            else np.full((emb_te.shape[0],), -1, dtype=np.int64)
        )

        # Prefer exact file names carried from windowing; fallback to old mapping if absent
        if dte.get("engine_files"):
            engine_files = dte["engine_files"]
        else:
            normalized_dir = cfg.get("paths", {}).get("normalized", "datasets/04_normalized")
            eid2file = _map_engine_to_file(normalized_dir, split="test")
            engine_files = [
                eid2file.get(int(eid), f"engine_{int(eid):04d}_unknown.parquet")
                for eid in (dte["engine_ids"].tolist() if dte["engine_ids"].size else [])
            ]
            if not engine_files:
                engine_files = ["unknown.parquet"] * emb_te.shape[0]

        labels_te = dte["labels"].tolist() if dte["labels"].size else [-1] * emb_te.shape[0]

        focus_df = pd.DataFrame(
            {
                "x": emb_te[:, 0],
                "y": emb_te[:, 1],
                "label": labels_te,
                "cycle_origin": cycle_origin.tolist(),
                "engine_file": engine_files,
                "latent_index": list(range(len(emb_te))),  # used later for rollouts
            }
        )
        focus_out = os.path.join(dash_dir, "emb_focus_all.parquet")
        focus_df.to_parquet(focus_out, index=False)
        log.info(f"Saved focus embedding: {focus_out} ({len(focus_df)} points)")
    else:
        log.info("No test windows found; skipping focus embedding.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="projects/TURBOFAN/config.yaml")
    # Kept for compatibility; main.py already cleans dirs before calling this step
    ap.add_argument("--clean-dash", action="store_true", help="(deprecated) was used to clear dash dir")
    args = ap.parse_args()
    cfg = read_yaml(args.config)

    run(cfg)


if __name__ == "__main__":
    main()


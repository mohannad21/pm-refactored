# src/visualization/panels/common.py
from __future__ import annotations
import os, json
import numpy as np
import pandas as pd

from src.visualization import shared
from src.utils import read_yaml

from functools import lru_cache
from src.generators.diffusion.sample import generate_paths_for_engine as _sample_paths_latent


# -------- Config loader --------
_CFG = None
def load_cfg():
    global _CFG
    if _CFG is None:
        try:
            _CFG = read_yaml("projects/TURBOFAN/config.yaml") or {}
        except Exception:
            _CFG = {}
    return _CFG

# Look-back (used by original panel shading)
def _read_lookback(default: int = 32) -> int:
    try:
        cfg = load_cfg()
        return int((cfg.get("windowing") or {}).get("look_back", default))
    except Exception:
        return default

LOOK_BACK = _read_lookback()

# -------- PCA + latents helpers --------
try:
    from joblib import load as joblib_load
except Exception:  # pragma: no cover
    joblib_load = None

_PCA = None
def _load_pca():
    global _PCA
    if _PCA is None and joblib_load is not None and os.path.exists("outputs/latents/pca.joblib"):
        _PCA = joblib_load("outputs/latents/pca.joblib")
    return _PCA

_LATENTS = None
def _load_latents():
    global _LATENTS
    path = "outputs/latents/latents_test.npz"
    if _LATENTS is None and os.path.exists(path):
        d = np.load(path, allow_pickle=True)
        _LATENTS = {
            "Z": d["Z"].astype(np.float32),
            "engine_ids": d.get("engine_ids", np.array([], dtype=np.int64)),
            "start_index": d.get("start_index", np.array([], dtype=np.int64)),
        }
    return _LATENTS

def engine_focus(engine_file: str) -> pd.DataFrame:
    df = shared.FOCUS_ALL[shared.FOCUS_ALL["engine_file"] == engine_file].copy()
    if df.empty:
        return df
    if "cycle_origin" in df.columns:
        df = df.sort_values("cycle_origin").reset_index(drop=True)
    return df

def _z_for_latent_index(idx: int):
    lat = _load_latents()
    if not lat:
        return None
    Z = lat["Z"]
    if idx < 0 or idx >= Z.shape[0]:
        return None
    return Z[idx]

def z_for_cycle(engine_file: str, cycle_val):
    f = engine_focus(engine_file)
    if f.empty:
        return None, None, None
    cycles = np.sort(f["cycle_origin"].to_numpy())
    m = shared.nearest_cycle_origin(cycles, cycle_val)
    if m is None:
        return None, None, None
    row = f[f["cycle_origin"] == m]
    if row.empty:
        return None, None, None
    li = int(row["latent_index"].iloc[0]) if "latent_index" in row.columns else None
    zc = _z_for_latent_index(li) if li is not None else None
    return zc, li, int(m)

def _build_sampler_cfg(cfg, v_horizon, eta, step_k, step_k_norm, q_paths):
    """Build a shallow override of the diffusion config for sampling."""
    diff = dict((cfg.get("diffusion") or {}))
    samp = dict((diff.get("sampling") or {}))

    if v_horizon is not None:
        diff["horizon"] = int(v_horizon)
    if step_k is not None:
        diff["step_clip_k"] = float(step_k)
    if step_k_norm is not None:
        diff["step_clip_k_norm"] = float(step_k_norm)
    if eta is not None:
        samp["eta"] = float(eta)
    if q_paths is not None:
        samp["n_paths"] = int(q_paths)

    diff["sampling"] = samp
    cfg2 = dict(cfg)
    cfg2["diffusion"] = diff
    # normalized knobs used
    q = int(samp.get("n_paths", 5))
    v = int(diff.get("horizon", 5))
    eta_used = float(samp.get("eta", 0.0))
    return cfg2, q, v, eta_used

@lru_cache(maxsize=16)
def get_paths_and_xy(engine_file: str,
                     h_cycle: int,
                     q_paths: int | None,
                     v_horizon: int | None,
                     eta: float | None,
                     step_k: float | None,
                     step_k_norm: float | None):
    """
    Sample latent futures ONCE for a given (engine, h, knobs) and return (paths, xy, q, v).
    Cached so the two right-hand panels reuse the same computation in a tick.
    """
    cfg = load_cfg()
    cfg2, q, v, eta_used = _build_sampler_cfg(cfg, v_horizon, eta, step_k, step_k_norm, q_paths)

    zc, _, _ = z_for_cycle(engine_file, h_cycle)
    if zc is None:
        return None, None, 0, 0

    paths = _sample_paths_latent(cfg2, zc, n_paths=q, steps=v, eta=eta_used)   # [q, v, D]
    xy = project_xy(paths)                                                     # [q, v, 2]
    return paths, xy, q, v


def project_xy(Z: np.ndarray) -> np.ndarray:
    pca = _load_pca()
    if pca is None or Z.size == 0:
        return np.zeros(Z.shape[:-1] + (2,), dtype=np.float32)
    flat = Z.reshape(-1, Z.shape[-1])
    xy = pca.transform(flat).astype(np.float32)
    return xy.reshape(Z.shape[:-1] + (2,))

# -------- Boundary (ring-first, JSON fallback) --------
BOUNDARY_JSON_PATH = os.path.join("outputs", "risk", "boundary_conformal.json")
RING = pd.read_parquet("outputs/dash_data/boundary_ring.parquet") \
       if os.path.exists("outputs/dash_data/boundary_ring.parquet") else pd.DataFrame()

def _estimate_center_radius_from_ring(ring_df: pd.DataFrame):
    if ring_df.empty or not {"x","y"}.issubset(ring_df.columns):
        return None
    x = ring_df["x"].to_numpy(dtype=float)
    y = ring_df["y"].to_numpy(dtype=float)
    cx, cy = float(np.mean(x)), float(np.mean(y))
    r = float(np.median(np.sqrt((x - cx)**2 + (y - cy)**2)))
    return {"center": [cx, cy], "radius": r}

_BOUNDARY_MODEL = None
def load_boundary_model():
    """Use the same source the UI shows: RING parquet if present; else JSON."""
    global _BOUNDARY_MODEL
    if _BOUNDARY_MODEL is not None:
        return _BOUNDARY_MODEL

    # 1) Prefer the visible ring
    m = _estimate_center_radius_from_ring(RING)
    if m is not None:
        _BOUNDARY_MODEL = m
        return _BOUNDARY_MODEL

    # 2) Fallback to JSON
    try:
        if os.path.exists(BOUNDARY_JSON_PATH):
            with open(BOUNDARY_JSON_PATH, "r", encoding="utf-8") as f:
                mj = json.load(f)
            _BOUNDARY_MODEL = {"center": [float(mj["center"][0]), float(mj["center"][1])],
                               "radius": float(mj["radius"])}
            return _BOUNDARY_MODEL
    except Exception:
        pass

    # 3) Nothing available
    _BOUNDARY_MODEL = None
    return _BOUNDARY_MODEL


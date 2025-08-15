import json, math, numpy as np, pandas as pd, os
from typing import Tuple, Dict

def conformal_idx(n_cal: int, alpha: float) -> int:
    # k-th order statistic (1-based)
    return int(math.ceil((n_cal + 1) * (1 - alpha)))

def fit_conformal_circle(xy: np.ndarray, alpha: float = 0.05, cal_fraction: float = 0.2, seed: int = 42) -> Dict:
    rng = np.random.default_rng(seed)
    n = xy.shape[0]
    idx = np.arange(n); rng.shuffle(idx)
    n_cal = max(1, int(round(n * cal_fraction)))
    cal_idx = idx[:n_cal]; tr_idx = idx[n_cal:]

    train = xy[tr_idx]
    cal = xy[cal_idx]
    c = train.mean(axis=0)                      # center
    d_cal = np.linalg.norm(cal - c, axis=1)     # distances on calibration
    k = conformal_idx(len(d_cal), alpha)
    r = float(np.partition(d_cal, k-1)[k-1])    # conformal radius

    return {"center": c.tolist(), "radius": r, "alpha": alpha,
            "n_train": int(train.shape[0]), "n_cal": int(cal.shape[0])}

def save_boundary(model: Dict, out_json: str):
    os.makedirs(os.path.dirname(out_json), exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(model, f, indent=2)

def ring_points(center: Tuple[float,float], radius: float, num: int = 360) -> np.ndarray:
    t = np.linspace(0, 2*np.pi, num, endpoint=False)
    cx, cy = center
    return np.column_stack([cx + radius*np.cos(t), cy + radius*np.sin(t)])

def run_build(emb_background_parquet: str, out_model_json: str, out_ring_parquet: str,
              alpha: float = 0.05, cal_fraction: float = 0.2, seed: int = 42):
    bg = pd.read_parquet(emb_background_parquet)
    xy = bg[["x","y"]].to_numpy()
    model = fit_conformal_circle(xy, alpha=alpha, cal_fraction=cal_fraction, seed=seed)
    save_boundary(model, out_model_json)

    # export a ring polygon for Dash
    rp = ring_points(model["center"], model["radius"], 720)
    ring_df = pd.DataFrame({"x": rp[:,0], "y": rp[:,1]})
    os.makedirs(os.path.dirname(out_ring_parquet), exist_ok=True)
    ring_df.to_parquet(out_ring_parquet, index=False)

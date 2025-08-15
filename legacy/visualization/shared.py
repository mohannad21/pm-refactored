# plotly_plots/shared.py
import os
import numpy as np
import pandas as pd
import os
import numpy as np
import pandas as pd
from functools import lru_cache

# ==== Paths (now default to outputs/dash_data) ====
BG_PATH        = os.environ.get("BG_PARQUET",    "outputs/dash_data/emb_background.parquet")
FOCUS_ALL_PATH = os.environ.get("FOCUS_PARQUET", "outputs/dash_data/emb_focus_all.parquet")
# TS_ALL is NOT needed anymore for this tab; we’ll read per-engine from NORMALIZED_DIR
TS_ALL_PATH    = os.environ.get("TS_ALL_PARQUET","")  # unused here

NORMALIZED_DIR = os.environ.get("NORMALIZED_DIR","datasets/04_normalized")
PROCESSED_DIR  = os.environ.get("PROCESSED_DIR","datasets/03_processed")

LABEL_MAP   = {0: "normal", 1: "warning", 2: "malfunction"}
POINT_COLOR = {0: "#2ca02c", 1: "#ff7f0e", 2: "#d62728"}
BAND_COLOR  = {0: "rgba(130, 220, 130, 0.18)",
               1: "rgba(255, 225, 90, 0.20)",
               2: "rgba(255, 120, 120, 0.18)"}

def _read_parquet_safe(path: str) -> pd.DataFrame:
    return pd.read_parquet(path) if path and os.path.exists(path) else pd.DataFrame()

# Preload small global datasets (from outputs/dash_data)
BG_DF     = _read_parquet_safe(BG_PATH)
FOCUS_ALL = _read_parquet_safe(FOCUS_ALL_PATH)

def engine_file_options():
    return sorted(FOCUS_ALL["engine_file"].unique().tolist()) if not FOCUS_ALL.empty else []

def list_normalized_files():
    if not os.path.isdir(NORMALIZED_DIR):
        return []
    files = [f for f in os.listdir(NORMALIZED_DIR) if f.endswith(".parquet")]
    files.sort()
    return files

@lru_cache(maxsize=256)
def read_normalized_engine(engine_file_basename: str) -> pd.DataFrame:
    """Load a single normalized engine by its basename (e.g., engine_0001_FD001_test.parquet)."""
    if not engine_file_basename:
        return pd.DataFrame()
    path = os.path.join(NORMALIZED_DIR, engine_file_basename)
    return _read_parquet_safe(path)

def build_label_bands(sub: pd.DataFrame):
    if sub.empty or "label" not in sub.columns:
        return []
    runs, last_label, start_cycle = [], None, None
    for _, row in sub.sort_values("cycle").iterrows():
        lab = int(row["label"]); cyc = float(row["cycle"])
        if last_label is None:
            last_label, start_cycle = lab, cyc
        elif lab != last_label:
            runs.append((start_cycle, cyc, last_label))
            last_label, start_cycle = lab, cyc
    if last_label is not None:
        runs.append((start_cycle, float(sub["cycle"].max()) + 1.0, last_label))
    return [
        dict(type="rect", xref="x", yref="paper",
             x0=x0, x1=x1, y0=0, y1=1,
             fillcolor=BAND_COLOR.get(lab, "rgba(150,150,150,0.15)"),
             line={"width": 0}, layer="below")
        for x0, x1, lab in runs
    ]

def nearest_cycle_origin(focus_cycles_sorted: np.ndarray, cycle_val):
    if focus_cycles_sorted.size == 0 or cycle_val is None:
        return None
    x = int(round(float(cycle_val)))
    i = np.searchsorted(focus_cycles_sorted, x)
    if i == 0:
        return int(focus_cycles_sorted[0])
    if i == focus_cycles_sorted.size:
        return int(focus_cycles_sorted[-1])
    left = focus_cycles_sorted[i - 1]
    right = focus_cycles_sorted[i]
    return int(left if abs(x - left) <= abs(right - x) else right)


# Simple decimator for long series (keeps at most ~max_points rows)
def thin_df(df: pd.DataFrame, max_points: int = 3000) -> pd.DataFrame:
    n = len(df)
    if n <= max_points or max_points <= 0:
        return df
    step = max(1, n // max_points)
    return df.iloc[::step].reset_index(drop=True)
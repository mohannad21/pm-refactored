# FILE: src/viz/shared.py
from __future__ import annotations
import os
import json
from pathlib import Path
from functools import lru_cache
from typing import Optional, Dict, Any, List

import numpy as np
import pandas as pd

from src.core.logging import get_logger
from src.core.config import ProjectCfg
from src.core.io import ArtifactStore

log = get_logger("viz.shared")

# These are set at runtime via init_context(...)
PROCESSED_DIR: str = ""
NORMALIZED_DIR: str = ""

LABEL_MAP   = {0: "normal", 1: "warning", 2: "malfunction"}
BAND_COLOR  = {
    0: "rgba(130, 220, 130, 0.28)",   # green
    1: "rgba(255, 225,  90, 0.30)",   # yellow
    2: "rgba(255, 120, 120, 0.28)",   # red
}

def init_context(*, config_dir: str, root: str = ".", malfunction: Optional[str] = None, run_id: Optional[str] = None) -> None:
    """
    Resolve run-aware directories for processed and normalized without hard-coding.
    Preference:
      - If run_id provided: use it for both stages.
      - Else: use latest from 'normalized' if available, fallback to 'processed'.
    """
    global PROCESSED_DIR, NORMALIZED_DIR

    cfg = ProjectCfg.from_dir(config_dir)
    mal = (malfunction or ((cfg.parsing or {}).get("malfunction") or "FD000")).upper()

    store = ArtifactStore(root, cfg.paths.model_dump())

    rid_norm = run_id or store.read_latest_pointer("normalized", mal)
    rid_proc = run_id or store.read_latest_pointer("processed", mal)

    chosen = rid_norm or rid_proc
    if not chosen:
        log.warning("No run id found for normalized/processed. The viz will show empty lists.")
        # still set base dirs to something predictable
        PROCESSED_DIR  = str(store.stage_base("processed", mal))
        NORMALIZED_DIR = str(store.stage_base("normalized", mal))
        return

    # Prefer a single run for both dirs to ensure filename matching
    p_candidate = store.stage_run_dir("processed",  mal, chosen)
    n_candidate = store.stage_run_dir("normalized", mal, chosen)

    # If one of them doesn’t exist, try the other known pointer
    if not p_candidate.exists() and rid_proc and rid_proc != chosen:
        alt = store.stage_run_dir("processed", mal, rid_proc)
        if alt.exists(): p_candidate = alt
    if not n_candidate.exists() and rid_norm and rid_norm != chosen:
        alt = store.stage_run_dir("normalized", mal, rid_norm)
        if alt.exists(): n_candidate = alt

    PROCESSED_DIR  = str(p_candidate)
    NORMALIZED_DIR = str(n_candidate)

    log.info(f"[viz] processed_dir={PROCESSED_DIR}")
    log.info(f"[viz] normalized_dir={NORMALIZED_DIR}")

def _read_parquet_safe(path: str) -> pd.DataFrame:
    return pd.read_parquet(path) if path and os.path.exists(path) else pd.DataFrame()

def thin_df(df: pd.DataFrame, max_points: int = 3000) -> pd.DataFrame:
    n = len(df)
    if n <= max_points or max_points <= 0:
        return df
    step = max(1, n // max_points)
    return df.iloc[::step].reset_index(drop=True)

def build_label_bands(sub: pd.DataFrame):
    """Return Plotly 'rect' shapes covering ranges of identical label values (0/1/2)."""
    if sub.empty or "label" not in sub.columns or "cycle" not in sub.columns:
        return []
    s = sub.sort_values("cycle").reset_index(drop=True).copy()

    # Coerce label to integers safely; drop rows with missing labels
    try:
        s["label"] = pd.to_numeric(s["label"], errors="coerce").astype("Int64")
    except Exception:
        return []

    s = s.dropna(subset=["label"])
    if s.empty:
        return []

    runs, last_label, start_cycle = [], None, None
    for _, row in s.iterrows():
        lab = int(row["label"])
        cyc = float(row["cycle"])
        if last_label is None:
            last_label, start_cycle = lab, cyc
        elif lab != last_label:
            runs.append((start_cycle, cyc, last_label))
            last_label, start_cycle = lab, cyc
    if last_label is not None:
        runs.append((start_cycle, float(s["cycle"].max()) + 1.0, last_label))

    return [
        dict(type="rect", xref="x", yref="paper",
             x0=x0, x1=x1, y0=0, y1=1,
             fillcolor=BAND_COLOR.get(lab, "rgba(150,150,150,0.15)"),
             line={"width": 0}, layer="below")
        for x0, x1, lab in runs
    ]

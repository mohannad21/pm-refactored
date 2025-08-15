import os
import glob
import re
from typing import Dict, List, Optional  # <-- added Optional

import joblib
import pandas as pd
from sklearn.preprocessing import StandardScaler

from src.utils import get_logger, clear_and_create_dir

logger = get_logger("Normalize")

IGNORE_COLUMNS = ['rul_at_last', 'label', 'engine_kind', 'engine_id', 'cycle', 'time_in_cycles']
FD_RE = re.compile(r"_((FD\d{3}))_(train|test)\.parquet$", flags=re.IGNORECASE)  # engine_XXXX_FD001_train.parquet


def _sensor_columns(df: pd.DataFrame) -> List[str]:
    return [c for c in df.columns if c not in IGNORE_COLUMNS]


def _extract_fd(path: str) -> str:
    m = FD_RE.search(os.path.basename(path))
    return m.group(1).upper() if m else "FDUNK"


def _fit_scalers_from_train(processed_dir: str) -> Dict[str, StandardScaler]:
    train_files = sorted(glob.glob(os.path.join(processed_dir, "engine_*_FD*_train.parquet")))
    if not train_files:
        logger.warning(f"No *train* parquet files in {processed_dir}")
        return {}

    by_fd: Dict[str, List[str]] = {}
    for f in train_files:
        fd = _extract_fd(f)
        by_fd.setdefault(fd, []).append(f)

    scalers: Dict[str, StandardScaler] = {}
    for fd, fpaths in by_fd.items():
        frames = []
        for fp in fpaths:
            df = pd.read_parquet(fp)
            sensors = _sensor_columns(df)
            if sensors:
                frames.append(df[sensors])
        if not frames:
            logger.warning(f"No sensor columns found in train for {fd}")
            continue
        X = pd.concat(frames, axis=0, ignore_index=True)
        scaler = StandardScaler().fit(X.values)  # fit on TRAIN only
        scalers[fd] = scaler
        logger.info(f"Fitted scaler for {fd} on {X.shape[0]} rows, {X.shape[1]} features.")
    return scalers


def _maybe_apply_moving_average(
    df: pd.DataFrame,
    sensors: List[str],
    smoothing_cfg: Optional[dict]
) -> None:
    """
    In-place moving average on sensor columns with safe alignment.

    Keeps length and index identical -> labels/cycle stay aligned.
    """
    if not smoothing_cfg:
        return

    enabled = bool(smoothing_cfg.get("enabled", False))
    method = str(smoothing_cfg.get("method", "moving_average")).lower()
    window = int(smoothing_cfg.get("window", 5))
    center = bool(smoothing_cfg.get("center", True))
    min_periods = int(smoothing_cfg.get("min_periods", 1))
    columns_cfg = smoothing_cfg.get("columns") or []  # optional

    if not enabled or method != "moving_average" or window <= 1:
        return

    # Choose which columns to smooth
    cols = [c for c in sensors if (not columns_cfg or c in columns_cfg)]
    if not cols:
        return

    # Rolling mean with center=True preserves alignment (no lag) and length
    df[cols] = df[cols].rolling(window=window, center=center, min_periods=min_periods).mean()

    logger.info(
        f"Applied moving average (window={window}, center={center}, min_periods={min_periods}) "
        f"to {len(cols)} column(s)."
    )


def normalize_all(processed_dir: str, normalized_dir: str, scalers_dir: str, config: Optional[dict] = None):
    """
    processed_dir: contains *_train.parquet and *_test.parquet
    normalized_dir: same filenames after scaling (and optional smoothing)
    scalers_dir: where scaler_FDxxx.joblib are saved
    config: optional project config dict to read smoothing parameters
    """

    smoothing_cfg = None
    if isinstance(config, dict):
        smoothing_cfg = (config.get("smoothing") or {}) or None

    scalers = _fit_scalers_from_train(processed_dir)
    if not scalers:
        logger.warning("No scalers fitted. Abort normalization.")
        return

    # save scalers
    for fd, sc in scalers.items():
        path = os.path.join(scalers_dir, f"scaler_{fd}.joblib")
        joblib.dump(sc, path)
        logger.info(f"Saved scaler: {path}")

    clear_and_create_dir(normalized_dir)

    # apply to ALL (train + test)
    files = sorted(glob.glob(os.path.join(processed_dir, "engine_*_FD*_*.parquet")))
    for fp in files:
        df = pd.read_parquet(fp)
        fd = _extract_fd(fp)
        scaler = scalers.get(fd)
        if scaler is None:
            logger.warning(f"No scaler for {fd}; skipping {fp}")
            continue

        sensors = _sensor_columns(df)
        if sensors:
            df[sensors] = scaler.transform(df[sensors].values)
            # Optional: moving average (after scaling) — does not touch labels/cycle
            _maybe_apply_moving_average(df, sensors, smoothing_cfg)

        out_path = os.path.join(normalized_dir, os.path.basename(fp))  # keep same basename
        df.to_parquet(out_path, index=False)
        logger.info(f"Wrote normalized: {out_path}")

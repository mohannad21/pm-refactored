# src/data_preprocessing/split_xy.py
import os
import glob
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
from src.utils import get_logger

logger = get_logger("windowing")

# Columns we don't feed to the model as features
IGNORE_COLUMNS = ['rul_at_last', 'label', 'engine_kind', 'engine_id', 'cycle', 'time_in_cycles']


def _sensor_columns(df: pd.DataFrame) -> List[str]:
    """Return all columns except ignored ones."""
    cols = [c for c in df.columns if c not in IGNORE_COLUMNS]
    logger.debug(f"_sensor_columns -> {len(cols)} columns selected")
    return cols


def _collect_files(normalized_dir: str, split: str) -> List[str]:
    """Collect normalized parquet files per split."""
    pattern = os.path.join(normalized_dir, f"engine_*_FD*_{split}.parquet")
    files = sorted(glob.glob(pattern))
    logger.debug(f"_collect_files(split={split}) found {len(files)} files with pattern {pattern}: {files}")
    return files


def _infer_columns_from_config(
    df: pd.DataFrame,
    feature_cfg: Optional[List[str]],
    target_cfg: Optional[List[str]],
) -> Tuple[List[str], List[str]]:
    """
    Determine feature and target columns:
      - If config lists are provided, use only those (if they exist in df)
      - Otherwise default to all non-ignored columns as features
      - Target defaults to same as features unless specified
    """
    ignore_cols = set(IGNORE_COLUMNS)
    logger.debug(f"_infer_columns_from_config: df columns = {list(df.columns)}")
    logger.debug(f"_infer_columns_from_config: ignore = {list(ignore_cols)}")

    # Features
    if feature_cfg:
        features = [c for c in feature_cfg if c in df.columns and c not in ignore_cols]
        missing = [c for c in feature_cfg if c not in df.columns]
        if missing:
            logger.warning(f"Configured feature columns not found in DataFrame: {missing}")
    else:
        features = [c for c in df.columns if c not in ignore_cols]

    # Targets
    if target_cfg:
        targets = [c for c in target_cfg if c in df.columns and c not in ignore_cols]
        missing_t = [c for c in target_cfg if c not in df.columns]
        if missing_t:
            logger.warning(f"Configured target columns not found in DataFrame: {missing_t}")
    else:
        targets = features.copy()  # default: predict all features

    logger.debug(f"Selected features ({len(features)}): {features}")
    logger.debug(f"Selected targets  ({len(targets)}): {targets}")
    return features, targets


def _build_windows(
    df: pd.DataFrame,
    feature_cols: List[str],
    target_cols: List[str],
    look_back: int,
    future: int,
    sliding: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Build sliding windows per engine without crossing engine boundaries.

    Returns:
      X: [N, look_back, F] float32
      y: [N, future,   T] float32
      labels: [N] int64 (label at prediction origin = the last timestep of look_back)
      engine_ids: [N] int64
      start_idx: [N] int64 (start row index within that engine's sorted timeline)
      engine_files: [N] object (per-window source file basename)
    """
    X_list, y_list, labels, engine_ids, starts, eng_files = [], [], [], [], [], []

    logger.debug(f"_build_windows: input df shape={df.shape}, look_back={look_back}, future={future}, sliding={sliding}")
    df = df.sort_values(["engine_id", "cycle"]).reset_index(drop=True)
    logger.debug(f"_build_windows: df sorted by ['engine_id', 'cycle']")

    total_engines = 0
    total_windows = 0

    has_engfile_col = "engine_file" in df.columns

    for engine_id, e in df.groupby("engine_id", sort=False):
        total_engines += 1
        e = e.reset_index(drop=True)
        n = len(e)
        last_start = n - (look_back + future)
        logger.debug(f"Engine {engine_id}: rows={n}, last_start={last_start}")

        if last_start < 0:
            logger.debug(f"Engine {engine_id}: skipped (not enough rows for one window)")
            continue

        has_label = "label" in e.columns
        ef_name = str(e["engine_file"].iloc[0]) if has_engfile_col and len(e) else "unknown.parquet"
        windows_this_engine = 0

        for start in range(0, last_start + 1, sliding):
            past = e.loc[start:start + look_back - 1, feature_cols].to_numpy(np.float32, copy=False)
            fut = e.loc[start + look_back:start + look_back + future - 1, target_cols].to_numpy(np.float32, copy=False)

            if past.shape != (look_back, len(feature_cols)) or fut.shape != (future, len(target_cols)):
                logger.warning(
                    f"Engine {engine_id}: unexpected shape at start={start} -> past {past.shape}, fut {fut.shape}"
                )

            X_list.append(past)
            y_list.append(fut)

            label_at_origin = int(e.loc[start + look_back - 1, "label"]) if has_label else -1
            labels.append(label_at_origin)
            engine_ids.append(int(engine_id))
            starts.append(int(start))
            eng_files.append(ef_name)

            windows_this_engine += 1
            total_windows += 1

        logger.debug(f"Engine {engine_id}: created {windows_this_engine} windows")

    if not X_list:
        logger.warning("_build_windows: no windows created — returning empty arrays")
        F = len(feature_cols)
        T = len(target_cols)
        return (
            np.empty((0, look_back, F), dtype=np.float32),
            np.empty((0, future, T), dtype=np.float32),
            np.empty((0,), dtype=np.int64),
            np.empty((0,), dtype=np.int64),
            np.empty((0,), dtype=np.int64),
            np.array([], dtype=object),
        )

    X = np.stack(X_list, axis=0)
    y = np.stack(y_list, axis=0)
    logger.debug(f"_build_windows: engines processed={total_engines}, total windows={total_windows}")
    logger.debug(f"_build_windows: X.shape={X.shape}, y.shape={y.shape}, labels={len(labels)}")
    return (
        X,
        y,
        np.asarray(labels, dtype=np.int64),
        np.asarray(engine_ids, dtype=np.int64),
        np.asarray(starts, dtype=np.int64),
        np.array(eng_files, dtype=object),
    )


def make_windows(normalized_dir: str, windows_root: str, cfg: Dict):
    """
    Reads normalized train/test parquet files and writes compressed .npz per split into
    separate directories:

      {windows_root}/train/windows_train.npz
      {windows_root}/test/windows_test.npz

    Config example:
      windowing:
        look_back: 64
        future: 16
        sliding: 16
        feature_columns: ["s_1", "s_2", "s_3", "s_7", "s_10"]
        target_columns: ["s_2", "s_7"]
    """
    win_cfg = (cfg or {}).get("windowing", {}) or {}
    look_back = int(win_cfg.get("look_back", 64))
    future = int(win_cfg.get("future", 16))
    sliding = int(win_cfg.get("sliding", future))
    feature_cfg = win_cfg.get("feature_columns", []) or []
    target_cfg = win_cfg.get("target_columns", []) or []

    out_train_dir = os.path.join(windows_root, "train")
    out_test_dir = os.path.join(windows_root, "test")
    os.makedirs(out_train_dir, exist_ok=True)
    os.makedirs(out_test_dir, exist_ok=True)

    logger.info(f"Windowing with look_back={look_back}, future={future}, sliding={sliding}")
    logger.debug(f"Configured feature_columns={feature_cfg or 'ALL - inferred'}")
    logger.debug(f"Configured target_columns={target_cfg or 'SAME AS FEATURES'}")
    logger.debug(f"normalized_dir={normalized_dir}, windows_root={windows_root}")

    for split in ("train", "test"):
        logger.info(f"Processing split: {split}")
        files = _collect_files(normalized_dir, split)

        out_dir = out_train_dir if split == "train" else out_test_dir
        out_path = os.path.join(out_dir, f"windows_{split}.npz")

        if not files:
            logger.warning(f"No normalized *{split}* files found in {normalized_dir}")
            logger.info(f"Writing empty artifact to {out_path} for split={split}")

            np.savez_compressed(
                out_path,
                X=np.empty((0, look_back, 0), np.float32),
                y=np.empty((0, future, 0), np.float32),
                labels=np.empty((0,), np.int64),
                engine_ids=np.empty((0,), np.int64),
                start_index=np.empty((0,), np.int64),
                engine_files=np.array([], dtype=object),
                features=np.array([], dtype=object),
                targets=np.array([], dtype=object),
            )
            continue

        logger.info(f"Reading first file for column inference: {files[0]}")
        try:
            df0 = pd.read_parquet(files[0])
        except Exception as ex:
            logger.exception(f"Failed to read {files[0]}: {ex}")
            raise

        feature_cols, target_cols = _infer_columns_from_config(df0, feature_cfg, target_cfg)

        if not feature_cols or not target_cols:
            logger.warning(f"No feature/target columns for {split} (features={feature_cols}, targets={target_cols}). Skipping.")
            continue

        logger.info(f"Reading and concatenating {len(files)} parquet files for {split}")
        frames = []
        for f in files:
            try:
                df = pd.read_parquet(f)
            except Exception as ex:
                logger.exception(f"Failed to read parquet {f}: {ex}")
                raise
            df = df.copy()
            df["engine_file"] = os.path.basename(f)  # tag source file
            frames.append(df)
        df = pd.concat(frames, axis=0, ignore_index=True)
        logger.debug(f"Concatenated DataFrame shape for {split}: {df.shape}")

        X, y, labels, engine_ids, starts, eng_files = _build_windows(
            df, feature_cols, target_cols, look_back, future, sliding
        )

        logger.info(f"Saving windows to {out_path}")
        np.savez_compressed(
            out_path,
            X=X,
            y=y,
            labels=labels,
            engine_ids=engine_ids,
            start_index=starts,
            engine_files=eng_files,                # save per-window file names
            features=np.array(feature_cols, dtype=object),
            targets=np.array(target_cols, dtype=object),
        )
        logger.info(
            f"Wrote {out_path} | X={X.shape}, y={y.shape}, labels={labels.shape}, engines={np.unique(engine_ids).size}, "
            f"features={len(feature_cols)}, targets={len(target_cols)}, files={len(np.unique(eng_files))}"
        )

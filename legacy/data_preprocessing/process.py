# src/data_preprocessing/split.py
import os
import re
import glob
import random
from typing import Dict, List, Any, Optional, Tuple

import pandas as pd

from src.utils import get_logger, clear_and_create_dir

logger = get_logger("split")

FD_RE = re.compile(r"_((FD\d{3}))\.parquet$", flags=re.IGNORECASE)  # captures FD001 etc.


def _group_by_fd(files: List[str]) -> Dict[str, List[str]]:
    by_fd: Dict[str, List[str]] = {}
    for f in files:
        m = FD_RE.search(os.path.basename(f))
        if not m:
            continue
        fd = m.group(1).upper()
        by_fd.setdefault(fd, []).append(f)
    return by_fd


def _read_phase_proportions(cfg: Dict[str, Any] | None) -> Tuple[float, float, float]:
    """
    Reads phase proportions from config. Supports:
      - cfg['parsing']['phases'] with keys:
          normal_phase_proportion / warning_phase_proportion / malfunction_phase_proportion
        or short keys: normal / warning / malfunction
      - cfg['phases'] (same key options)
      - top-level keys: normal_phase_proportion / warning_phase_proportion / malfunction_phase_proportion
    Falls back to 0.70 / 0.15 / 0.15 and renormalizes if they don't sum to 1.
    """
    default = (0.70, 0.15, 0.15)
    if not isinstance(cfg, dict):
        return default

    def _f(x):
        try:
            return float(x)
        except Exception:
            return None

    def _extract(d: Dict[str, Any] | None) -> Optional[Tuple[float, float, float]]:
        if not isinstance(d, dict):
            return None
        # Prefer the explicit *_phase_proportion keys, fallback to short names.
        n = _f(d.get("normal_phase_proportion", d.get("normal", d.get("n"))))
        w = _f(d.get("warning_phase_proportion", d.get("warning", d.get("w"))))
        m = _f(d.get("malfunction_phase_proportion", d.get("malfunction", d.get("m"))))

        if n is None and w is None and m is None:
            return None

        n = 0.0 if n is None else n
        w = 0.0 if w is None else w
        m = 0.0 if m is None else m
        s = n + w + m
        if s <= 0:
            return None
        return (n / s, w / s, m / s)

    # 1) parsing.phases
    val = _extract(cfg.get("parsing", {}).get("phases"))
    if val:
        return val

    # 2) top-level phases
    val = _extract(cfg.get("phases"))
    if val:
        return val

    # 3) top-level explicit keys
    val = _extract(cfg)
    if val:
        return val

    logger.warning("Invalid/missing phase proportions; using defaults 0.70/0.15/0.15.")
    return default

def _apply_labels_by_proportions(df: pd.DataFrame, normal_p: float, warning_p: float, malfunction_p: float) -> pd.DataFrame:
    """
    Assign label per engine timeline according to proportions.
    0=normal, 1=warning, 2=malfunction.
    """
    if "engine_id" not in df.columns or "cycle" not in df.columns:
        raise ValueError("DataFrame must contain 'engine_id' and 'cycle' columns.")
    out = df.sort_values(["engine_id", "cycle"]).copy()
    labels: list[int] = []
    for _, g in out.groupby("engine_id", sort=False):
        n = len(g)
        i0 = max(0, min(int(n * normal_p), n))
        i1 = max(i0, min(int(n * (normal_p + warning_p)), n))
        seg = ([0] * i0) + ([1] * (i1 - i0)) + ([2] * (n - i1))
        labels.extend(seg)
    out["label"] = labels
    return out


def split_train_test(
    parsed_dir: str,
    processed_dir: str,
    train_ratio: float = 0.8,
    seed: int = 42,
    config: Dict[str, Any] | None = None,
):
    """
    Step 2 (Processing):
      - Read per-engine parquet from `parsed_dir` (no labels yet).
      - Randomly split engines into train/test within each FD group.
      - Add labels to each engine's timeline according to configured phase proportions.
      - Write labeled engines into `processed_dir` with _train/_test suffixes.

    File naming expected in parsed_dir: engine_XXXX_FDyyy.parquet
    """
    rng = random.Random(seed)
    clear_and_create_dir(processed_dir)

    all_files = sorted(glob.glob(os.path.join(parsed_dir, "engine_*_FD*.parquet")))
    if not all_files:
        logger.warning(f"No parsed engine parquet files found in {parsed_dir}")
        return

    normal_p, warning_p, malfunction_p = _read_phase_proportions(config)
    by_fd = _group_by_fd(all_files)

    for fd, files in by_fd.items():
        n = len(files)
        k = max(1, int(round(n * train_ratio)))
        train_files = set(rng.sample(files, k))
        test_files = [f for f in files if f not in train_files]
        logger.info(f"{fd}: total={n} -> train={len(train_files)}, test={len(test_files)}")

        def _process_and_save(paths: List[str], split_suffix: str):
            for src in paths:
                df = pd.read_parquet(src)
                df = _apply_labels_by_proportions(df, normal_p, warning_p, malfunction_p)
                df["engine_kind"] = split_suffix  # informative
                base = os.path.basename(src).replace(".parquet", f"_{split_suffix}.parquet")
                out_path = os.path.join(processed_dir, base)
                df.to_parquet(out_path, index=False)
                logger.info(f"Wrote: {out_path}")

        _process_and_save(list(train_files), "train")
        _process_and_save(test_files, "test")

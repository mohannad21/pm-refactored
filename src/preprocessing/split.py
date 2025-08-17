# FILE: src/preprocessing/split.py
from __future__ import annotations
from pathlib import Path
import re
import numpy as np
import pandas as pd
from typing import Dict, Any, List, Tuple

from src.core.io import clear_dir
from src.core.stages import Stage
from src.core.logging import get_logger

log = get_logger("SplitStage")

def _ensure_dir(p: Path): p.mkdir(parents=True, exist_ok=True)

def _extract_mal_engine_from_parsed_name(name: str) -> tuple[str, str]:
    # 'engine_FD001_12.parquet' -> ('FD001', '12')
    stem = Path(name).stem
    m = re.match(r"engine_([A-Za-z0-9]+)_(.+)$", stem, re.IGNORECASE)
    if m:
        return m.group(1).upper(), m.group(2)
    return "FD000", stem.replace("engine_", "")

def _apply_phase_labels(
    df: pd.DataFrame,
    *,
    cycle_col: str,
    normal_p: float,
    warning_p: float,
    values: Dict[str, int],
    overwrite: bool = False,
) -> pd.DataFrame:
    """
    Assign labels by phases along the time axis:
      - first normal_p  -> 'normal'
      - next warning_p  -> 'warning'
      - remaining       -> 'malfunction'

    If a 'label' column already exists and overwrite=False, it is preserved.
    """
    if df.empty:
        return df
    if "label" in df.columns and not overwrite:
        return df

    n = int(len(df))
    # sanitize proportions
    q = max(0.0, min(1.0, float(normal_p)))
    v = max(0.0, float(warning_p))
    if q + v > 1.0:
        v = max(0.0, 1.0 - q)

    cut1 = int(np.floor(q * n))
    cut2 = int(np.floor((q + v) * n))

    normal_val = int(values.get("normal", 0))
    warn_val   = int(values.get("warning", 1))
    mal_val    = int(values.get("malfunction", 2))

    # ensure chronological order
    order = df.index
    if cycle_col in df.columns:
        order = df[cycle_col].sort_values(kind="mergesort").index

    lab = np.full(n, mal_val, dtype=np.int16)
    if cut1 > 0:
        lab[0:cut1] = normal_val
    if cut2 > cut1:
        lab[cut1:cut2] = warn_val

    out = df.copy()
    # assign respecting the sorted order
    out.loc[order, "label"] = lab
    out["label"] = out["label"].astype("int16")
    return out

class SplitStage(Stage):
    def run(self) -> None:
        cfg = self.cfg.raw
        parsing = cfg.get("parsing") or {}
        engine_col = parsing.get("engine_col", "engine_id")
        cycle_col  = parsing.get("cycle_col",  "cycle")
        split_cfg          = self.cfg.split or {}
        mode               = (split_cfg.get("mode") or "by_engine").lower()
        test_engine_ratio  = float(split_cfg.get("test_engine_ratio"))
        num_test_engines   = split_cfg.get("num_test_engines")
        train_trim_ratio   = float(split_cfg.get("train_trim_ratio"))
        min_train_cycles   = int(split_cfg.get("min_train_cycles"))
        reset_cycles       = (split_cfg.get("reset_cycles") or "per_file").lower()
        seed               = int(split_cfg.get("seed"))

        # --- phase labeling (read from config) ---
        phases_cfg         = (split_cfg.get("phases") or {})
        normal_p           = float(phases_cfg.get("normal_phase_proportion"))
        warning_p          = float(phases_cfg.get("warning_phase_proportion"))
        # malfunction_phase_proportion is implied by the remainder,
        # but we accept it in config for clarity; no need to use it for cuts.
        _ = phases_cfg.get("malfunction_phase_proportion", max(0.0, 1.0 - normal_p - warning_p))

        label_values       = (split_cfg.get("label_values") or {"normal": 0, "warning": 1, "malfunction": 2})
        overwrite_labels   = bool(split_cfg.get("overwrite_labels", False))

        mal = ((self.cfg.parsing or {}).get("malfunction") or "FD000").upper()

        parsed_run_dir = self.store.stage_dir("parsed", mal)  # input (same run)
        out_root       = self.store.stage_dir("processed", mal)
        if split_cfg.get("clear_output", False):
            log.info(f"Clearing processed dir (run): {out_root}")
            clear_dir(out_root)
        _ensure_dir(out_root)

        files = sorted(Path(parsed_run_dir).glob("*.parquet"))
        if not files:
            log.warning(f"No parsed engine parquet files found in {parsed_run_dir}")
            return

        # index files by engine
        eng_to_file: Dict[str, Tuple[Path, str]] = {}
        for fp in files:
            mal_name, eng = _extract_mal_engine_from_parsed_name(fp.name)
            eng_to_file[eng] = (fp, mal_name)

        engines: List[str] = sorted(eng_to_file.keys())
        if mode != "by_engine":
            log.warning("split.mode != 'by_engine' — falling back to current file with by_engine semantics.")

        # choose test engines (either by explicit count or ratio)
        rng = np.random.default_rng(seed)
        perm = engines.copy()
        rng.shuffle(perm)

        if num_test_engines is not None:
            k = int(num_test_engines)
        else:
            k = int(round(test_engine_ratio * len(perm)))

        # ensure both sides non-empty
        if k <= 0: k = 1 if len(perm) > 1 else 0
        if k >= len(perm): k = max(1, len(perm) - 1)

        test_engs  = set(perm[:k])
        train_engs = set(perm[k:])

        log.info(
            f"[split] engines={len(engines)}  test={len(test_engs)}  train={len(train_engs)}  "
            f"(test_ratio={len(test_engs)/max(1,len(engines)):.3f}, train_trim={train_trim_ratio})"
        )
        log.info(
            f"[labels] phases normal={normal_p:.3f}, warning={warning_p:.3f}, malfunction~={max(0.0,1.0-normal_p-warning_p):.3f} "
            f"(values={label_values}, overwrite={overwrite_labels})"
        )

        wrote_train = wrote_test = 0

        for eng in engines:
            fp, mal_name = eng_to_file[eng]
            df = pd.read_parquet(fp)
            if cycle_col in df.columns:
                df = df.sort_values([cycle_col], kind="mergesort").reset_index(drop=True)

            n = len(df)
            if n == 0:
                log.warning(f"[skip empty] {fp}")
                continue

            if eng in test_engs:
                # TEST = full run unchanged in content, optional cycle reset
                out_df = df.copy()
                if cycle_col in out_df.columns and reset_cycles in ("per_file", "per_split", "yes", "true"):
                    out_df[cycle_col] = np.arange(len(out_df), dtype=np.int64)

                # apply labels by phases
                out_df = _apply_phase_labels(
                    out_df,
                    cycle_col=cycle_col,
                    normal_p=normal_p,
                    warning_p=warning_p,
                    values=label_values,
                    overwrite=overwrite_labels,
                )

                out_path = Path(out_root) / \
                    (split_cfg.get("output", {}).get("filename_template") or "engine_{malfunction}_{engine_id}__{split}.parquet"
                     ).format(malfunction=mal_name, engine_id=eng, split="test")
                out_df.to_parquet(out_path, index=False)
                wrote_test += 1
                log.info(f"Wrote TEST (full): {out_path}  (rows={len(out_df)})")

            else:
                # TRAIN = first q% of the engine
                n_train = int(round(train_trim_ratio * n))
                n_train = max(min_train_cycles, min(n, n_train))
                n_train = max(1, n_train)  # at least one row

                out_df = df.iloc[:n_train].copy()
                if cycle_col in out_df.columns and reset_cycles in ("per_file", "per_split", "yes", "true"):
                    out_df[cycle_col] = np.arange(len(out_df), dtype=np.int64)

                # 👇 Force normal-only training labels (no phase labeling on TRAIN)
                normal_val = int(label_values.get("normal", 0))
                out_df["label"] = np.int16(normal_val)

                out_path = Path(out_root) / \
                    (split_cfg.get("output", {}).get("filename_template") or
                     "engine_{malfunction}_{engine_id}__{split}.parquet"
                     ).format(malfunction=mal_name, engine_id=eng, split="train")
                out_df.to_parquet(out_path, index=False)
                wrote_train += 1
                log.info(
                    f"Wrote TRAIN (first {train_trim_ratio:.2f}): {out_path}  "
                    f"(rows={len(out_df)}/{n}, labels=normal-only={normal_val})"
                )

        self.store.write_latest_pointer("processed", mal)
        (Path(out_root) / "DONE").touch()
        log.info(f"Split completed. train_files={wrote_train}  test_files={wrote_test}")

# FILE: src/preprocessing/normalize.py
from __future__ import annotations
from pathlib import Path
import re
import json
from typing import Dict, Any, List, Optional

import numpy as np
import pandas as pd

from src.core.io import clear_dir
from src.core.stages import Stage
from src.core.logging import get_logger

log = get_logger("NormalizeStage")


def _ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def _feature_cols(df: pd.DataFrame, engine_col: str, cycle_col: str) -> List[str]:
    """
    Return numeric feature columns, excluding id/cycle/label.
    """
    numeric = df.select_dtypes(include=[np.number]).columns.tolist()
    exclude = {engine_col, cycle_col, "label"}
    return [c for c in numeric if c not in exclude]


def _extract_mal_engine_split(name: str) -> tuple[str, str, str]:
    """
    engine_FD001_12__train.parquet  -> ('FD001','12','train')
    """
    stem = Path(name).stem
    m = re.match(r"engine_([A-Za-z0-9]+)_(.+)__([A-Za-z]+)$", stem, re.IGNORECASE)
    if m:
        return m.group(1).upper(), m.group(2), m.group(3).lower()
    return "FD000", stem.replace("engine_", ""), "train"


class NormalizeStage(Stage):
    def run(self) -> None:
        cfg = self.cfg.raw
        parsing = cfg.get("parsing") or {}
        norm_cfg = self.cfg.normalize or {}
        split_cfg = self.cfg.split or {}

        engine_col = parsing.get("engine_col", "engine_id")
        cycle_col = parsing.get("cycle_col", "cycle")
        method = (norm_cfg.get("method") or "zscore").lower()  # zscore|minmax
        per_engine = bool(norm_cfg.get("per_engine", True))

        # paths (run-aware)
        mal = ((self.cfg.parsing or {}).get("malfunction") or "FD000").upper()
        processed = Path(self.store.stage_dir("processed", mal))
        norm_root = Path(self.store.stage_dir("normalized", mal))
        stats_model = Path(self.store.model_group_dir("normalization", mal))  # models/normalization/<MAL>/<run>/
        stats_store = Path(self.store.stats_dir(mal))  # statistics/<MAL>/<run>/
        _ensure_dir(norm_root)
        _ensure_dir(stats_model)
        _ensure_dir(stats_store)

        # templates
        split_out = (split_cfg.get("output") or {})
        split_tpl = split_out.get("filename_template") or "engine_{malfunction}_{engine_id}__{split}.parquet"
        norm_out = (norm_cfg.get("output") or {})
        norm_tpl = norm_out.get("filename_template") or split_tpl

        if (self.cfg.normalize or {}).get("clear_output", False):
            log.info(f"Clearing normalized (run): {norm_root}")
            clear_dir(norm_root)
            log.info(f"Clearing scaler model (run): {stats_model}")
            clear_dir(stats_model)
            log.info(f"Clearing statistics (run): {stats_store}")
            clear_dir(stats_store)

        # discover processed train/test files (flat)
        train_glob = (
            split_tpl.replace("{malfunction}", "*")
            .replace("{engine_id}", "*")
            .replace("{split}", "train")
        )
        test_glob = (
            split_tpl.replace("{malfunction}", "*")
            .replace("{engine_id}", "*")
            .replace("{split}", "test")
        )
        train_files = sorted(processed.glob(train_glob))
        test_files = sorted(processed.glob(test_glob))

        if not train_files:
            log.warning(f"No train data found matching {train_glob} inside {processed}")
            return

        log.info(f"Computing normalization stats: method={method} per_engine={per_engine}")

        # Always compute GLOBAL stats from all train files (fallback if per-engine not available)
        stats: Dict[str, Any] = {"method": method, "per_engine": per_engine, "by_engine": {}, "global": {}}

        # Read/sort train files once so we can produce both per-engine and global stats
        train_dfs: List[tuple[Path, pd.DataFrame]] = []
        for fp in train_files:
            df = pd.read_parquet(fp)
            if cycle_col in df.columns:
                df = df.sort_values([cycle_col], kind="mergesort").reset_index(drop=True)
            train_dfs.append((fp, df))

        # Per-engine stats (if requested)
        if per_engine:
            for fp, df in train_dfs:
                if len(df) == 0:
                    continue
                eng_key = (
                    str(df[engine_col].iloc[0])
                    if engine_col in df.columns and len(df)
                    else Path(fp).stem
                )
                feats = _feature_cols(df, engine_col, cycle_col)
                if not feats:
                    continue
                if method == "zscore":
                    mean = df[feats].mean().to_dict()
                    std = df[feats].std(ddof=0).replace(0, 1.0).to_dict()
                    stats["by_engine"][eng_key] = {"mean": mean, "std": std}
                else:
                    vmin = df[feats].min().to_dict()
                    vmax = df[feats].max().to_dict()
                    for k in feats:
                        if vmax[k] == vmin[k]:
                            vmax[k] = vmin[k] + 1.0
                    stats["by_engine"][eng_key] = {"min": vmin, "max": vmax}

        # Global stats (always)
        if train_dfs:
            df_all = pd.concat([df for _, df in train_dfs], ignore_index=True)
            feats_all = _feature_cols(df_all, engine_col, cycle_col)
            if feats_all:
                if method == "zscore":
                    mean = df_all[feats_all].mean().to_dict()
                    std = df_all[feats_all].std(ddof=0).replace(0, 1.0).to_dict()
                    stats["global"] = {"mean": mean, "std": std}
                else:
                    vmin = df_all[feats_all].min().to_dict()
                    vmax = df_all[feats_all].max().to_dict()
                    for k in feats_all:
                        if vmax[k] == vmin[k]:
                            vmax[k] = vmin[k] + 1.0
                    stats["global"] = {"min": vmin, "max": vmax}
        else:
            log.warning("No train data found to compute normalization stats; global stats remain empty.")

        # write scaler stats to models AND to statistics
        stats_json = json.dumps(stats, indent=2)
        (stats_model / "stats.json").write_text(stats_json, encoding="utf-8")
        (stats_store / "stats.json").write_text(stats_json, encoding="utf-8")
        log.info(f"Saved normalization stats: {stats_model / 'stats.json'} and {stats_store / 'stats.json'}")

        def _apply(df: pd.DataFrame, eng: str) -> pd.DataFrame:
            feats = _feature_cols(df, engine_col, cycle_col)
            if not feats:
                return df

            # Choose per-engine stats if available (and configured), else fallback to global
            s: Optional[Dict[str, Any]] = None
            if per_engine:
                s = stats["by_engine"].get(eng)
                if s is None:
                    log.warning(f"[normalize] Missing per-engine stats for engine={eng}; falling back to GLOBAL.")
                    s = stats.get("global")
            else:
                s = stats.get("global")

            if not s:
                # absolute fallback: compute on-the-fly zscore to avoid crashing
                log.warning(f"[normalize] No usable stats (global/per-engine). Using on-the-fly zscore for engine={eng}.")
                dd = df.copy()
                mean = dd[feats].mean()
                std = dd[feats].std(ddof=0).replace(0, 1.0)
                dd[feats] = (dd[feats] - mean) / std
                return dd

            dd = df.copy()
            if "mean" in s and "std" in s:
                mean = pd.Series(s["mean"]).reindex(feats).fillna(0.0)
                std = pd.Series(s["std"]).reindex(feats).replace(0, 1.0).fillna(1.0)
                dd[feats] = (dd[feats] - mean) / std
            elif "min" in s and "max" in s:
                vmin = pd.Series(s["min"]).reindex(feats).fillna(0.0)
                vmax = pd.Series(s["max"]).reindex(feats).fillna(1.0)
                den = (vmax - vmin).replace(0, 1.0)
                dd[feats] = (dd[feats] - vmin) / den
            else:
                # unexpected shape; do on-the-fly
                log.warning(f"[normalize] Stats dict missing expected keys for engine={eng}; using on-the-fly zscore.")
                mean = dd[feats].mean()
                std = dd[feats].std(ddof=0).replace(0, 1.0)
                dd[feats] = (dd[feats] - mean) / std

            return dd

        # ----- apply to all train/test files and write -----
        for fp in train_files + test_files:
            log.info(f"Normalizing file: {fp}")
            df = pd.read_parquet(fp)
            if cycle_col in df.columns:
                df = df.sort_values([cycle_col], kind="mergesort").reset_index(drop=True)

            mal_name, eng_from_name, split = _extract_mal_engine_split(fp.name)
            eng_key = (
                str(df[engine_col].iloc[0])
                if engine_col in df.columns and len(df)
                else eng_from_name
            )

            df_norm = _apply(df, eng_key)
            out_fp = norm_root / (norm_tpl.format(malfunction=mal_name, engine_id=eng_from_name, split=split))
            df_norm.to_parquet(out_fp, index=False)
            log.info(f"Wrote normalized file: {out_fp}")

        # pointers + DONE markers
        self.store.write_latest_pointer("normalized", mal)
        # Convenience pointer inside scalers group path (same convention you already use)
        self.store.write_latest_pointer("scalers", f"normalization/{mal}")
        self.store.write_latest_pointer_stats(mal)
        (norm_root / "DONE").touch()
        log.info("Normalization completed.")

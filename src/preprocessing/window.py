from __future__ import annotations
from pathlib import Path
import re, json
import numpy as np
import pandas as pd

from src.core.io import clear_dir
from src.core.stages import Stage
from src.core.logging import get_logger
log = get_logger("WindowStage")

def _ensure_dir(p: Path): p.mkdir(parents=True, exist_ok=True)

def _extract_mal_engine_split(name: str) -> tuple[str, str, str]:
    # engine_FD001_12__train.parquet  -> ('FD001','12','train')
    stem = Path(name).stem
    m = re.match(r"engine_([A-Za-z0-9]+)_(.+)__([a-zA-Z]+)$", stem, re.IGNORECASE)
    if m:
        return m.group(1).upper(), m.group(2), m.group(3).lower()
    return "FD000", stem.replace("engine_", ""), "train"

class WindowStage(Stage):
    def run(self) -> None:
        cfg       = self.cfg.raw
        parsing   = cfg.get("parsing")   or {}
        win_cfg   = self.cfg.windowing   or {}

        engine_col = parsing.get("engine_col", "engine_id")
        cycle_col  = parsing.get("cycle_col",  "cycle")

        # legacy names
        L       = int(win_cfg.get("look_back", 100))
        stride  = int(win_cfg.get("slide", 1))
        horizon = int(win_cfg.get("future", 0))

        out_cfg   = (win_cfg.get("output") or {})
        fmt       = (out_cfg.get("format") or "npz").lower()  # npz|parquet
        fname_tpl = out_cfg.get("filename_template") or "engine_{malfunction}_{engine_id}__{split}.npz"

        mal       = ((self.cfg.parsing or {}).get("malfunction") or "FD000").upper()
        norm_root = Path(self.store.stage_dir("normalized", mal))
        win_root  = Path(self.store.stage_dir("windows", mal))
        stats_dir = Path(self.store.stats_dir(mal))
        _ensure_dir(win_root); _ensure_dir(stats_dir)

        if (self.cfg.windowing or {}).get("clear_output", False):
            log.info(f"Clearing windows dir (run): {win_root}")
            clear_dir(win_root)
            # keep statistics dir; it will be overwritten only for this run

        files = sorted(norm_root.glob("*.parquet"))
        meta = {"look_back": L, "slide": stride, "future": horizon, "format": fmt, "files": {}}

        for fp in files:
            log.info(f"Windowing from normalized file: {fp}")
            df = pd.read_parquet(fp)
            if cycle_col in df.columns:
                df = df.sort_values([cycle_col], kind="mergesort")

            mal_name, eng, split = _extract_mal_engine_split(fp.name)

            feats = df.select_dtypes(include=[np.number]).columns.tolist()
            feats = [c for c in feats if c not in {engine_col, cycle_col, "label"}]
            X = df[feats].to_numpy(dtype=float)

            n = len(df)
            max_start = n - L - (horizon if horizon > 0 else 0) + 1
            starts = range(0, max(0, max_start), stride)
            windows, targets = [], []
            for i in starts:
                j = i + L
                if j > n:
                    break
                windows.append(X[i:j])
                if horizon > 0:
                    t_idx = j + horizon - 1
                    if t_idx >= n:
                        break
                    targets.append(X[t_idx])

            Xw = np.array(windows, dtype=float)
            Yw = np.array(targets, dtype=float) if horizon > 0 else None

            out_path = win_root / fname_tpl.format(malfunction=mal_name, engine_id=eng, split=split)
            if fmt == "npz":
                if Yw is None:
                    np.savez_compressed(out_path, X=Xw, features=np.array(feats))
                else:
                    np.savez_compressed(out_path, X=Xw, y=Yw, features=np.array(feats))
            elif fmt == "parquet":
                W = Xw.reshape((Xw.shape[0], -1))
                cols = [f"{feat}_t{t}" for t in range(L) for feat in feats]
                dfw = pd.DataFrame(W, columns=cols)
                if Yw is not None:
                    for k, feat in enumerate(feats):
                        dfw[f"y_{feat}"] = Yw[:, k]
                dfw.to_parquet(out_path, index=False)
            else:
                raise RuntimeError(f"Unsupported window output format: {fmt}")

            log.info(f"Wrote windows: {out_path}  (windows={int(Xw.shape[0])}, look_back={L}, feats={len(feats)})")
            meta["files"][str(out_path.name)] = {
                "num_windows": int(Xw.shape[0]),
                "num_features": int(len(feats)),
                "split": split,
                "malfunction": mal_name,
                "engine_id": eng,
            }

        # write manifest inside windows run dir and duplicate to statistics
        manifest_path = win_root / "manifest.json"
        manifest_json = json.dumps(meta, indent=2)
        manifest_path.write_text(manifest_json, encoding="utf-8")
        (stats_dir / "manifest_windows.json").write_text(manifest_json, encoding="utf-8")

        self.store.write_latest_pointer("windows", mal)
        self.store.write_latest_pointer_stats(mal)
        (win_root / "DONE").touch()
        log.info(f"Windowing completed. Manifest: {manifest_path}")

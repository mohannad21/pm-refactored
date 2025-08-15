# src/data_preprocessing/parse.py
import os
import re
import pandas as pd
from typing import Dict, List, Any

from src.utils import get_logger

logger = get_logger("Parsing")

# CMAPSS column schema
COLS = (
    ["engine_id", "cycle"]
    + [f"st_{i}" for i in range(1, 4)]
    + [f"s_{i}" for i in range(1, 22)]
)

_TRAIN_FILE_RE = re.compile(r"^train_(FD\d{3})\.txt$", flags=re.IGNORECASE)


def _read_space_sep(path: str) -> pd.DataFrame:
    return pd.read_csv(path, sep=r"\s+", header=None, names=COLS)


def _save_per_engine(df: pd.DataFrame, out_dir: str, malfunction_type: str):
    """
    Save one parquet per engine. NO labels here.
    """
    os.makedirs(out_dir, exist_ok=True)
    engine_ids = sorted(df["engine_id"].unique())
    for idx, engine_id in enumerate(engine_ids, start=1):
        g = df[df["engine_id"] == engine_id].copy()
        g["engine_kind"] = "train engine"
        out_path = os.path.join(out_dir, f"engine_{idx:04d}_{malfunction_type}.parquet")
        g.to_parquet(out_path, index=False)
        logger.info(f"Saved: {out_path}")


def _discover_train_files(raw_dir: str) -> List[str]:
    files = []
    for fname in os.listdir(raw_dir):
        if _TRAIN_FILE_RE.match(fname):
            files.append(fname)
    files.sort()
    return files


# ---------------- selection helpers ----------------
def _normalize_parsing_cfg(parsing_cfg: Dict[str, Any]) -> Dict[str, Any]:
    """
    Accept multiple spellings:
      - keep_only / keep only
      - num_of_files / number / files_num / ...
    keep_only: "FD001" or ["FD001","FD003"], case-insensitive.
    """
    if parsing_cfg is None:
        parsing_cfg = {}

    norm: Dict[str, Any] = {}
    for k, v in parsing_cfg.items():
        key = k.strip().lower().replace(" ", "_")
        norm[key] = v

    keep_only = norm.get("keep_only") or norm.get("keep") or norm.get("keeponly")
    num_of_files = (
        norm.get("num_of_files")
        or norm.get("number_of_files")
        or norm.get("num_files")
        or norm.get("num_of")
        or norm.get("number")
        or norm.get("files_num")
    )
    return {"keep_only": keep_only, "num_of_files": num_of_files}


def _select_files(all_files: List[str], parsing_cfg_raw: Dict[str, Any]) -> List[str]:
    cfg = _normalize_parsing_cfg(parsing_cfg_raw or {})
    keep_only = cfg.get("keep_only")
    num_of_files = cfg.get("num_of_files", "all")

    # keep_only → list[str] or None
    if isinstance(keep_only, str) and keep_only.strip():
        tokens = [keep_only.strip().upper()]
    elif isinstance(keep_only, (list, tuple)):
        tokens = [str(x).strip().upper() for x in keep_only if str(x).strip()]
    else:
        tokens = None

    files = list(all_files)
    if tokens:
        files = [f for f in files if any(tok in f.upper() for tok in tokens)]

    # num_of_files → int or "all"
    if isinstance(num_of_files, str):
        val = num_of_files.strip().lower()
        if val == "all":
            num_of_files = "all"
        else:
            try:
                num_of_files = int(val)
            except ValueError:
                logger.warning(f"parsing.num_of_files='{num_of_files}' invalid; using 'all'.")
                num_of_files = "all"

    if isinstance(num_of_files, int):
        if num_of_files <= 0:
            logger.warning("parsing.num_of_files <= 0; nothing to parse.")
            return []
        files = files[: num_of_files]

    return files


# ---------------- public API ----------------
def parse_all(raw_dir: str, parsed_dir: str, config: Dict[str, Any]):
    """
    Step 1 (Parsing):
      - Read ONLY the requested training files (by malfunction) from raw_dir.
      - Convert each to per-engine parquet under parsed_dir.
      - DO NOT assign labels here (labels are added in the split step).
    """
    all_train = _discover_train_files(raw_dir)
    if not all_train:
        logger.warning(f"No CMAPSS training files found in {raw_dir}")
        return

    parsing_cfg = (config.get("parsing") or {}) if isinstance(config, dict) else {}
    selected = _select_files(all_train, parsing_cfg)
    if not selected:
        logger.warning("No files selected based on parsing.keep_only/num_of_files; doing nothing.")
        return

    logger.info(f"Selected training files ({len(selected)}): {selected}")
    os.makedirs(parsed_dir, exist_ok=True)

    for fname in selected:
        path = os.path.join(raw_dir, fname)
        m = _TRAIN_FILE_RE.match(fname)
        malfunction_type = m.group(1).upper() if m else "FDUNK"
        logger.info(f"Parsing {path} ({malfunction_type})")

        df = _read_space_sep(path)
        _save_per_engine(df, parsed_dir, malfunction_type)

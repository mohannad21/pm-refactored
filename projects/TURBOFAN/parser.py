# projects/TURBOFAN/parser.py

from __future__ import annotations
from pathlib import Path

def parse_all(raw_dir: str, parsed_dir: str, cfg: dict) -> None:
    """
    Read raw TURBOFAN data from raw_dir and write per-engine parquet files to parsed_dir.
    No labels here; downstream steps (split/normalize/window) handle that.

    Expected:
      - raw_dir: path from cfg.paths.raw
      - parsed_dir: path from cfg.paths.parsed
      - cfg['parsing']: optional project-specific options
    """
    Path(parsed_dir).mkdir(parents=True, exist_ok=True)
    # TODO: implement actual TURBOFAN parsing here
    # For now, do nothing so the pipeline skeleton runs.
    return

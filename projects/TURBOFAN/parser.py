# projects/TURBOFAN/parser.py
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import pandas as pd
from src.core.logging import get_logger

log = get_logger("Parser")


def _as_list(x) -> List[str]:
    if x is None:
        return []
    if isinstance(x, (list, tuple)):
        return list(x)
    return [str(x)]


def _read_one(
    path: Path,
    *,
    sep: Optional[str],
    header,  # int | None | "infer"
    names: Optional[List[str]],
    dtype: Optional[Dict[str, Any]],
    na_values: Optional[Iterable[Any]],
    comment: Optional[str],
    decimal: Optional[str],
    encoding: Optional[str],
    on_bad_lines: str = "error",
) -> pd.DataFrame:
    read_kwargs: Dict[str, Any] = dict(
        sep=sep,
        dtype=dtype,
        na_values=na_values,
        comment=comment,
        decimal=decimal,
        encoding=encoding,
        engine="python" if sep and str(sep).startswith("\\") else None,  # regex sep -> python
        on_bad_lines=on_bad_lines,
    )
    if header == "infer":
        read_kwargs["header"] = "infer"
    elif header is None:
        read_kwargs["header"] = None
        if names:
            read_kwargs["names"] = names

    log.info(f"Reading raw file: {path}")
    return pd.read_csv(path, **{k: v for k, v in read_kwargs.items() if v is not None})


def parse_all(raw_dir: str, parsed_dir: str, cfg: dict) -> None:
    """
    Config-driven parser.

    Required in cfg['parsing']:
      - files: list of sources (with 'patterns', 'sep', etc.) OR top-level 'patterns'
      - engine_col: name of engine id column
    Optional:
      - cycle_col
      - malfunction: e.g. "FD001" (filters raw inputs to that subset)
      - output:
          format: parquet|csv
          filename_template: "engine_{malfunction}_{engine_id}.parquet"
          directory_template: ""
    """
    parsed = cfg.get("parsing") or {}
    if not parsed:
        raise RuntimeError("parsing config is missing. Add 'parsing:' to processing.yaml.")

    wanted_mal: Optional[str] = (parsed.get("malfunction") or None)
    if wanted_mal:
        wanted_mal = wanted_mal.upper()

    engine_col = parsed.get("engine_col")
    if not engine_col:
        raise RuntimeError("parsing.engine_col is required (e.g., 'engine_id').")
    cycle_col = parsed.get("cycle_col")

    keep_cols = _as_list(parsed.get("keep_cols"))
    rename_map = parsed.get("rename") or {}

    sort_by = _as_list(parsed.get("sort_by"))
    if not sort_by:
        sort_by = [c for c in (engine_col, cycle_col) if c]

    out_cfg = parsed.get("output") or {}
    out_format = (out_cfg.get("format") or "parquet").lower()
    fname_tpl = out_cfg.get("filename_template") or "engine_{malfunction}_{engine_id}.parquet"
    dname_tpl = out_cfg.get("directory_template") or ""

    raw_root = Path(raw_dir)
    out_root = Path(parsed_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    # ---- discover and read all matching files ----
    file_confs: List[Dict[str, Any]] = []
    if "files" in parsed:
        file_confs = list(parsed["files"] or [])
    elif "patterns" in parsed:
        fc = {k: v for k, v in parsed.items() if k != "files"}
        file_confs = [fc]
    else:
        raise RuntimeError("parsing config must define either 'files' or 'patterns'.")

    frames: List[pd.DataFrame] = []
    used_files: List[str] = []

    for fc in file_confs:
        patterns = _as_list(fc.get("patterns"))
        if not patterns:
            raise RuntimeError("Each file config in parsing.files must include 'patterns'.")
        sep = fc.get("sep")
        header = fc.get("header", "infer")
        columns = fc.get("columns")
        dtype = fc.get("dtype")
        na_values = fc.get("na_values")
        comment = fc.get("comment")
        decimal = fc.get("decimal")
        encoding = fc.get("encoding")
        keep_source = bool(fc.get("keep_source", False))
        on_bad_lines = fc.get("on_bad_lines", "error")

        for pat in patterns:
            for path in sorted(raw_root.glob(pat)):
                if not path.is_file():
                    continue
                # If malfunction is set, filter raw files to those containing that code
                if wanted_mal and re.search(rf"{re.escape(wanted_mal)}", path.name, re.IGNORECASE) is None:
                    continue

                df = _read_one(
                    path,
                    sep=sep,
                    header=header,
                    names=columns,
                    dtype=dtype,
                    na_values=na_values,
                    comment=comment,
                    decimal=decimal,
                    encoding=encoding,
                    on_bad_lines=on_bad_lines,
                )
                if keep_source:
                    df = df.assign(source=str(path.name))
                frames.append(df)
                used_files.append(str(path.relative_to(raw_root)))

    if not frames:
        raise RuntimeError(
            f"No files matched under {raw_root} (after malfunction filter={wanted_mal}). "
            "Check parsing.files[].patterns / parsing.patterns / parsing.malfunction."
        )

    df_all = pd.concat(frames, axis=0, ignore_index=True)

    if rename_map:
        df_all = df_all.rename(columns=rename_map)
    if keep_cols:
        missing = [c for c in keep_cols if c not in df_all.columns]
        if missing:
            raise RuntimeError(f"keep_cols contains missing columns: {missing}")
        df_all = df_all[keep_cols]

    for c in sort_by:
        if c not in df_all.columns:
            raise RuntimeError(f"sort_by column '{c}' not found in frame.")
    df_all = df_all.sort_values(by=sort_by, kind="mergesort").reset_index(drop=True)

    # infer malfunction from sources if not explicitly provided
    def infer_mal_from_sources(sources: List[str]) -> Optional[str]:
        for s in sources:
            m = re.search(r"(FD\d{3})", s, re.IGNORECASE)
            if m:
                return m.group(1).upper()
        return None

    mal = wanted_mal or infer_mal_from_sources(used_files) or "FD000"

    engines = df_all[engine_col].unique().tolist()
    counts = {}

    for eng in engines:
        g = df_all[df_all[engine_col] == eng]

        subdir = dname_tpl.format(engine_id=eng, malfunction=mal)
        out_dir = Path(parsed_dir) / subdir if subdir else Path(parsed_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        fname = fname_tpl.format(engine_id=eng, malfunction=mal)
        out_path = out_dir / fname

        if out_format == "parquet":
            g.to_parquet(out_path, index=False)
        elif out_format == "csv":
            g.to_csv(out_path, index=False)
        else:
            raise RuntimeError(f"Unsupported output format: {out_format}")

        counts[str(eng)] = int(len(g))
        log.info(f"Wrote parsed engine file: {out_path}  (rows={len(g)})")

    manifest = {
        "engine_col": engine_col,
        "cycle_col": cycle_col,
        "malfunction": mal,
        "engines": engines,
        "rows_per_engine": counts,
        "columns": list(df_all.columns),
        "source_files": used_files,
        "output": {"format": out_format, "filename_template": fname_tpl, "directory_template": dname_tpl},
    }
    (Path(parsed_dir) / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    log.info(f"Parsing complete. Engines={len(engines)}  Malfunction={mal}  Source files={len(used_files)}  Out={parsed_dir}")

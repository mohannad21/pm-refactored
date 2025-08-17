# projects/AZURE/parser.py
from __future__ import annotations
import json
from pathlib import Path
from typing import Dict, Any, List
import pandas as pd
import numpy as np
import logging

log = logging.getLogger("AZURE.Parser")
if not log.handlers:
    h = logging.StreamHandler()
    h.setFormatter(logging.Formatter("[%(levelname)s] %(message)s"))
    log.addHandler(h)
log.setLevel(logging.INFO)


def _read_csv(p: Path) -> pd.DataFrame:
    log.info(f"Reading {p}")
    return pd.read_csv(p)


def _errors_wide(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    d["value"] = 1
    w = (
        d.pivot_table(
            index=["machineID", "datetime"],
            columns="errorID",
            values="value",
            aggfunc="max",
            fill_value=0,
        )
        .reset_index()
        .rename_axis(None, axis=1)
    )
    for col in ["error1", "error2", "error3", "error4", "error5"]:
        if col not in w.columns:
            w[col] = 0
    return w


def _maint_wide(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    d["value"] = 1
    w = (
        d.pivot_table(
            index=["machineID", "datetime"],
            columns="comp",
            values="value",
            aggfunc="max",
            fill_value=0,
        )
        .reset_index()
        .rename_axis(None, axis=1)
        .rename(
            columns={
                "comp1": "comp_maint1",
                "comp2": "comp_maint2",
                "comp3": "comp_maint3",
                "comp4": "comp_maint4",
            }
        )
    )
    for c in ["comp_maint1", "comp_maint2", "comp_maint3", "comp_maint4"]:
        if c not in w.columns:
            w[c] = 0
    return w


def _merge_all(raw_dir: Path, files: Dict[str, str]) -> pd.DataFrame:
    tele = _read_csv(raw_dir / files["telemetry"])
    errs = _read_csv(raw_dir / files["errors"])
    fails = _read_csv(raw_dir / files["failures"])
    maint = _read_csv(raw_dir / files["maintenance"])
    mach = _read_csv(raw_dir / files["machines"])

    for d in (tele, errs, fails, maint):
        d["datetime"] = pd.to_datetime(d["datetime"])

    errs_w = _errors_wide(errs)
    maint_w = _maint_wide(maint)
    fails = (
        fails.groupby(["machineID", "datetime"], as_index=False)["failure"]
        .agg(lambda s: "+".join(sorted(set(s))))
    )

    out = (
        tele.merge(errs_w, on=["machineID", "datetime"], how="left")
        .merge(fails, on=["machineID", "datetime"], how="left")
        .merge(maint_w, on=["machineID", "datetime"], how="left")
        .merge(mach, on="machineID", how="left")
    )

    out = out.fillna(
        {
            "error1": 0,
            "error2": 0,
            "error3": 0,
            "error4": 0,
            "error5": 0,
            "comp_maint1": 0,
            "comp_maint2": 0,
            "comp_maint3": 0,
            "comp_maint4": 0,
            "failure": "0",
        }
    )
    out = out.sort_values(["machineID", "datetime"], kind="mergesort").reset_index(drop=True)
    out["cycle"] = out.groupby("machineID").cumcount()  # 0..N-1 (rebased later per episode)
    return out


def parse_all(raw_dir: str, parsed_dir: str, cfg: dict) -> None:
    """
    - Use parsing.malfunction to pick which maintenance flag becomes the single 'label' column:
        COMP1 -> comp_maint1, ..., COMP4 -> comp_maint4
    - Drop the other comp_maint* columns after creating 'label'.
    - Optionally filter episodes by exact failure == selected component (TURBOFAN-style).
    - Do not keep 'machineID', 'age', 'cycle_original/cycle_orig', 'failure'.
    """
    P = cfg.get("parsing") or {}
    files = P.get("files") or {}
    mal = (P.get("malfunction") or "ALL").upper()
    out_tpl = (P.get("output") or {}).get("filename_template") or "engine_{malfunction}_{engine_id}.parquet"

    label_map = {
        "COMP1": "comp_maint1",
        "COMP2": "comp_maint2",
        "COMP3": "comp_maint3",
        "COMP4": "comp_maint4",
    }
    chosen_label_col = label_map.get(mal, None)  # if ALL/*, will be None

    raw_root = Path(raw_dir)
    out_root = Path(parsed_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    df = _merge_all(raw_root, files)

    written: List[dict] = []
    for machine_id, g in df.groupby("machineID", sort=False):
        g = g.sort_values("datetime").reset_index(drop=True)

        fail_idx = np.flatnonzero((g["failure"] != "0").to_numpy())
        if len(fail_idx) == 0:
            continue

        start = 0
        ep_no = 1
        for idx in fail_idx:
            ep = g.iloc[start : idx + 1].copy()
            if ep.empty:
                start = idx + 1
                ep_no += 1
                continue

            # TURBOFAN-style optional filtering: keep only episodes with exact failure == selected component
            if mal in {"COMP1", "COMP2", "COMP3", "COMP4"}:
                required = mal.lower()  # 'comp1'...
                if str(g.loc[idx, "failure"]).lower() != required:
                    start = idx + 1
                    ep_no += 1
                    continue

            # rebase cycle to 0..L-1
            ep["cycle"] = np.arange(len(ep), dtype=int)

            # build single 'label' from the chosen comp_maint* (if provided); else default to zeros
            if chosen_label_col and chosen_label_col in ep.columns:
                ep["label"] = ep[chosen_label_col].astype(int)
            else:
                ep["label"] = 0

            # numeric engine id
            ep = ep.assign(engine_id=int(machine_id))

            # drop maintenance columns after creating label
            drop_maint = [c for c in ["comp_maint1", "comp_maint2", "comp_maint3", "comp_maint4"] if c in ep.columns]
            drop_cols = drop_maint + [c for c in ["machineID", "age", "cycle_original", "cycle_orig", "failure"] if c in ep.columns]
            ep = ep.drop(columns=drop_cols, errors="ignore")

            # filename (malfunction tag + engine id with episode to keep uniqueness)
            engine_id_name = f"{int(machine_id)}_ep{ep_no:02d}"
            fname = out_tpl.format(malfunction=mal, engine_id=engine_id_name)
            out_path = out_root / fname
            ep.to_parquet(out_path, index=False)

            written.append(
                {
                    "path": str(out_path),
                    "rows": int(len(ep)),
                    "engine_id": engine_id_name,
                    "machineID": int(machine_id),
                    "episode": int(ep_no),
                    "malfunction": mal,
                    "label_source": chosen_label_col or "zeros",
                }
            )
            log.info(f"Wrote {out_path}  rows={len(ep)}")

            start = idx + 1
            ep_no += 1

    manifest = {
        "malfunction": mal,
        "files_used": files,
        "episodes_written": len(written),
        "rows_total": int(df.shape[0]),
        "outputs": written[:1000],
    }
    (out_root / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    log.info(f"Parsing complete. Episodes written: {len(written)} → {out_root}")

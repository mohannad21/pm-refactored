from __future__ import annotations
from typing import Optional, Dict, Any, List
from pydantic import BaseModel, Field
from pathlib import Path
import yaml
import copy

# ---------- pydantic models (same public surface) ----------

class PathsCfg(BaseModel):
    raw: str
    parsed: str
    processed: str
    normalized: str
    windows: str
    plots: str
    scalers: str = Field(default="outputs/scalers")
    boundary_models: str = Field(default="outputs/risk")

class ProjectCfg(BaseModel):
    dataset_name: str = "TURBOFAN"
    paths: PathsCfg

    # buckets stay flexible; each step reads only what it needs
    parsing: Optional[Dict[str, Any]] = None
    split: Optional[Dict[str, Any]] = None
    normalize: Optional[Dict[str, Any]] = None
    windowing: Optional[Dict[str, Any]] = None
    encoder: Optional[Dict[str, Any]] = None
    forecaster: Optional[Dict[str, Any]] = None
    scoring: Optional[Dict[str, Any]] = None

    # keep the raw merged dict around for stages that need full access
    raw: Dict[str, Any] = Field(default_factory=dict)

    # ---------- loaders ----------
    @staticmethod
    def from_yaml(path: str | Path) -> "ProjectCfg":
        data = _load_yaml(path)
        cfg = ProjectCfg(**data)
        cfg.raw = data
        return cfg

    @staticmethod
    def from_files(files: List[str | Path]) -> "ProjectCfg":
        merged: Dict[str, Any] = {}
        for f in files:
            merged = _deep_merge(merged, _load_yaml(f))
        cfg = ProjectCfg(**merged)
        cfg.raw = merged
        return cfg

    @staticmethod
    def from_dir(dir_path: str | Path) -> "ProjectCfg":
        p = Path(dir_path)
        # deterministic order; later files override earlier keys
        order = ["paths.yaml", "processing.yaml", "encoder.yaml", "forecaster.yaml", "scoring.yaml"]
        merged: Dict[str, Any] = {}
        for name in order:
            f = p / name
            if f.exists():
                merged = _deep_merge(merged, _load_yaml(f))
        # also load any other *.yaml files (after the ordered set)
        for extra in sorted(p.glob("*.yaml")):
            if extra.name not in order:
                merged = _deep_merge(merged, _load_yaml(extra))
        cfg = ProjectCfg(**merged)
        cfg.raw = merged
        return cfg

# ---------- helpers ----------

def _load_yaml(path: str | Path) -> Dict[str, Any]:
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict):
        raise ValueError(f"YAML root must be a mapping: {path}")
    return data

def _deep_merge(a: Dict[str, Any], b: Dict[str, Any]) -> Dict[str, Any]:
    """deep merge dict b into a (returns a new dict). lists/leaf values are replaced."""
    out = copy.deepcopy(a)
    for k, v in b.items():
        if k in out and isinstance(out[k], dict) and isinstance(v, dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out

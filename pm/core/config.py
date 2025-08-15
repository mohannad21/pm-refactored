from __future__ import annotations
from typing import Optional, Dict, Any
from pydantic import BaseModel, Field
import yaml
from pathlib import Path

class PathsCfg(BaseModel):
    raw: str
    parsed: str
    processed: str
    normalized: str
    windows: str
    plots: str
    scalers: str = Field("outputs/models")
    boundary_models: str = Field("outputs/risk")

class BoundaryCfg(BaseModel):
    alpha: float = 0.2
    cal_fraction: float = 0.2
    seed: int = 42

class SmoothingCfg(BaseModel):
    enabled: bool = False
    method: str = "moving_average"
    window: int = 5
    center: bool = True

class DiffusionCfg(BaseModel):
    H: int = 8
    gamma: float = 0.85
    epochs: int = 10
    batch: int = 64
    lr: float = 3e-4
    weight_decay: float = 0.05

class ProjectCfg(BaseModel):
    dataset_name: str = "turbofan"
    paths: PathsCfg
    parsing: Optional[Dict[str, Any]] = None
    boundary: BoundaryCfg = BoundaryCfg()
    smoothing: SmoothingCfg = SmoothingCfg()
    diffusion: Optional[DiffusionCfg] = None

    @staticmethod
    def from_yaml(path: str | Path) -> "ProjectCfg":
        data = yaml.safe_load(Path(path).read_text()) or {}
        return ProjectCfg(**data)

from __future__ import annotations
import os, tempfile, shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Dict
from src.core.logging import get_logger

log = get_logger("ArtifactStore")

@dataclass
class Paths:
    raw: str
    parsed: str
    processed: str
    normalized: str
    windows: str
    plots: str
    scalers: str
    boundary_models: str

class ArtifactStore:
    def __init__(self, root: str, paths: Dict[str, str]):
        self.root = Path(root)
        self.paths = {k: self.root / v for k, v in paths.items()}
        for p in self.paths.values():
            p.mkdir(parents=True, exist_ok=True)

    def p(self, key: str) -> Path:
        return self.paths[key]

    @staticmethod
    def _atomic_write(tmp_dir: Path, dest: Path, write_fn):
        tmp_dir.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=tmp_dir, delete=False) as tf:
            tmp = Path(tf.name)
        write_fn(tmp)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(tmp), str(dest))

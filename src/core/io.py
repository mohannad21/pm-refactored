from __future__ import annotations
import os, tempfile, shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional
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
    statistics: str

class ArtifactStore:
    def __init__(self, root: str, paths: Dict[str, str], run_id: Optional[str] = None):
        self.root = Path(root)
        self.paths = {k: self.root / v for k, v in paths.items()}
        for p in self.paths.values():
            p.mkdir(parents=True, exist_ok=True)
        self.run_id = run_id or "RUN"

    # ---------- run-aware helpers ----------
    def stage_base(self, key: str, malfunction: Optional[str] = None) -> Path:
        base = self.paths[key]
        return base / malfunction.upper() if malfunction else base

    def stage_dir(self, key: str, malfunction: str, run_id: Optional[str] = None) -> Path:
        rid = run_id or self.run_id
        d = self.stage_base(key, malfunction) / rid
        d.mkdir(parents=True, exist_ok=True)
        return d


    def read_latest_pointer(self, key: str, malfunction: str) -> str | None:
        p = self.stage_base(key, malfunction) / "LATEST"
        if p.exists():
            try:
                rid = p.read_text(encoding="utf-8").strip()
                return rid or None
            except Exception:
                return None
        return None

    def stats_dir(self, malfunction: str, run_id: Optional[str] = None) -> Path:
        rid = run_id or self.run_id
        d = self.paths["statistics"] / malfunction.upper() / rid
        d.mkdir(parents=True, exist_ok=True)
        return d

    def model_group_dir(self, group: str, malfunction: str, run_id: Optional[str] = None) -> Path:
        rid = run_id or self.run_id
        d = self.paths["scalers"] / group / malfunction.upper() / rid
        d.mkdir(parents=True, exist_ok=True)
        return d

    def write_latest_pointer(self, key: str, malfunction: str, run_id: Optional[str] = None) -> None:
        rid = run_id or self.run_id
        base = self.stage_base(key, malfunction)
        base.mkdir(parents=True, exist_ok=True)
        (base / "LATEST").write_text(rid, encoding="utf-8")

    def write_latest_pointer_stats(self, malfunction: str, run_id: Optional[str] = None) -> None:
        rid = run_id or self.run_id
        base = self.paths["statistics"] / malfunction.upper()
        base.mkdir(parents=True, exist_ok=True)
        (base / "LATEST").write_text(rid, encoding="utf-8")

    # ---------- misc ----------
    def p(self, key: str) -> Path:
        # legacy accessor to the *root* path (not run-aware)
        return self.paths[key]

    @staticmethod
    def _atomic_write(tmp_dir: Path, dest: Path, write_fn):
        tmp_dir.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=tmp_dir, delete=False) as tf:
            tmp = Path(tf.name)
        write_fn(tmp)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(tmp), str(dest))


    def _exp_index_path(self, malfunction: str) -> Path:
        d = self.paths["statistics"] / malfunction.upper()
        d.mkdir(parents=True, exist_ok=True)
        return d / "EXPERIMENTS.json"

    def get_experiment_run_id(self, malfunction: str, param_hash: str) -> str | None:
        p = self._exp_index_path(malfunction)
        if not p.exists():
            return None
        try:
            import json
            data = json.loads(p.read_text(encoding="utf-8") or "{}")
            return data.get(param_hash)
        except Exception:
            return None

    def set_experiment_run_id(self, malfunction: str, param_hash: str, run_id: str) -> None:
        p = self._exp_index_path(malfunction)
        try:
            import json
            data = {}
            if p.exists():
                data = json.loads(p.read_text(encoding="utf-8") or "{}")
            data[param_hash] = run_id
            p.write_text(json.dumps(data, indent=2), encoding="utf-8")
        except Exception:
            pass

    # Return the run dir for a stage without creating it
    def stage_run_dir(self, key: str, malfunction: str, run_id: str) -> Path:
        return self.stage_base(key, malfunction) / run_id

    def experiment_is_complete(self, malfunction: str, run_id: str) -> bool:
        for key in ("parsed", "processed", "normalized", "windows"):
            done = self.stage_run_dir(key, malfunction, run_id) / "DONE"
            if not done.exists():
                return False
        return True

# Clear dir contents; recreate dir
def clear_dir(path: Path) -> None:
    if path.exists():
        for entry in path.iterdir():
            try:
                if entry.is_dir():
                    shutil.rmtree(entry, ignore_errors=True)
                else:
                    entry.unlink(missing_ok=True)
            except Exception:
                try:
                    shutil.rmtree(entry, ignore_errors=True)
                except Exception:
                    pass
    path.mkdir(parents=True, exist_ok=True)

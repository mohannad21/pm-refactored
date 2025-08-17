from __future__ import annotations
from pathlib import Path
from datetime import datetime

from src.core.config import ProjectCfg
from src.core.io import ArtifactStore
from src.core.stages import run_stages
from src.preprocessing.parse import ParseStage
from src.preprocessing.split import SplitStage
from src.preprocessing.normalize import NormalizeStage
from src.preprocessing.window import WindowStage


PROJECT_DIR = Path(__file__).resolve().parent
ROOT        = PROJECT_DIR.parents[1]
CONFIG_DIR  = PROJECT_DIR / "configs"


def main(run_id: str | None = None):
    cfg = ProjectCfg.from_dir(str(CONFIG_DIR))
    rid = run_id or datetime.now().strftime("%Y%m%d-%H%M%S")
    store = ArtifactStore(str(ROOT), cfg.paths.model_dump(), run_id=rid)

    run_stages([
        ParseStage(cfg, store),
        SplitStage(cfg, store),
        NormalizeStage(cfg, store),
        WindowStage(cfg, store),
    ])

    print(f"[all] pipeline done  run_id={rid}")

if __name__ == "__main__":
    main()

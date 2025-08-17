from __future__ import annotations
from pathlib import Path
from datetime import datetime

from src.core.config import ProjectCfg
from src.core.io import ArtifactStore
from src.preprocessing.parse import ParseStage
from src.preprocessing.split import SplitStage
from src.preprocessing.normalize import NormalizeStage
from src.preprocessing.window import WindowStage


PROJECT_DIR = Path(__file__).resolve().parent
ROOT        = PROJECT_DIR.parents[1]
CONFIG_DIR  = PROJECT_DIR / "configs"


def main(run_id: str | None = None, ensure_input: bool = True):
    cfg  = ProjectCfg.from_dir(str(CONFIG_DIR))
    mal  = ((cfg.parsing or {}).get("malfunction") or "FD000").upper()

    store = ArtifactStore(str(ROOT), cfg.paths.model_dump())

    # default to the latest NORMALIZED run
    rid = run_id or store.read_latest_pointer("normalized", mal)

    if rid is None and ensure_input:
        rid = datetime.now().strftime("%Y%m%d-%H%M%S")
        store.run_id = rid
        # build upstream stages so NORMALIZED exists
        ParseStage(cfg, store).run()
        SplitStage(cfg, store).run()
        NormalizeStage(cfg, store).run()
    else:
        store.run_id = rid or datetime.now().strftime("%Y%m%d-%H%M%S")

    WindowStage(cfg, store).run()
    print(f"[window] done  run_id={store.run_id}")

if __name__ == "__main__":
    main()

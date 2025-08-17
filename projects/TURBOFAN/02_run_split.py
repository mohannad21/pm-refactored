from __future__ import annotations
from pathlib import Path
from datetime import datetime

from src.core.config import ProjectCfg
from src.core.io import ArtifactStore
from src.preprocessing.parse import ParseStage
from src.preprocessing.split import SplitStage


PROJECT_DIR = Path(__file__).resolve().parent      # …/projects/TURBOFAN
ROOT        = PROJECT_DIR.parents[1]               # …/pm-refactored
CONFIG_DIR  = PROJECT_DIR / "configs"


def main(run_id: str | None = None, ensure_input: bool = True):
    cfg  = ProjectCfg.from_dir(str(CONFIG_DIR))
    mal  = ((cfg.parsing or {}).get("malfunction") or "FD000").upper()

    # store without run_id first so we can query pointers
    store = ArtifactStore(str(ROOT), cfg.paths.model_dump())

    # default to the latest PARSED run
    rid = run_id or store.read_latest_pointer("parsed", mal)

    # if we don't have inputs yet, optionally build them
    if rid is None and ensure_input:
        rid = datetime.now().strftime("%Y%m%d-%H%M%S")
        store.run_id = rid
        ParseStage(cfg, store).run()
    else:
        store.run_id = rid or datetime.now().strftime("%Y%m%d-%H%M%S")

    SplitStage(cfg, store).run()
    print(f"[split] done  run_id={store.run_id}")

if __name__ == "__main__":
    main()
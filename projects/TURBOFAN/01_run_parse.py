from pathlib import Path
from datetime import datetime
from src.core.config import ProjectCfg
from src.core.io import ArtifactStore
from src.preprocessing.parse import ParseStage

PROJECT_DIR = Path(__file__).resolve().parent     # …/projects/TURBOFAN
ROOT        = PROJECT_DIR.parents[1]              # …/pm-refactored  ✅
CONFIG_DIR  = PROJECT_DIR / "configs"



def main(run_id: str | None = None):
    cfg   = ProjectCfg.from_dir(str(CONFIG_DIR))
    rid   = run_id or datetime.now().strftime("%Y%m%d-%H%M%S")
    store = ArtifactStore(str(ROOT), cfg.paths.model_dump(), run_id=rid)
    ParseStage(cfg, store).run()
    print(f"[parse] done  run_id={rid}")

if __name__ == "__main__":
    main()

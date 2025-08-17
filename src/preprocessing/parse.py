from __future__ import annotations
from importlib import import_module
from pathlib import Path
from src.core.io import clear_dir
from src.core.stages import Stage
from src.core.logging import get_logger

# --- bootstrap import paths for VS Code runs ---
from pathlib import Path
import sys
THIS_FILE = Path(__file__).resolve()
REPO_ROOT = THIS_FILE.parents[2]          # <repo>/
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))    # makes both 'src' and 'projects' importable
# -----------------------------------------------

log = get_logger("ParseStage")

class ParseStage(Stage):
    def run(self) -> None:
        project = getattr(self.cfg, "dataset_name", None) or (self.cfg.raw.get("dataset_name") if hasattr(self.cfg, "raw") else None)
        if not project:
            raise RuntimeError("dataset_name not found in config; set it in paths.yaml (e.g., TURBOFAN).")

        mod_path = f"projects.{project}.parser"
        try:
            mod = import_module(mod_path)
        except ModuleNotFoundError as e:
            raise RuntimeError(f"Project parser not found: {mod_path}. Create projects/{project}/parser.py") from e

        if not hasattr(mod, "parse_all"):
            raise RuntimeError(f"{mod_path} must define parse_all(raw_dir: str, parsed_dir: str, cfg: dict)")

        raw_dir = str(self.store.p("raw"))
        cfg_dict = getattr(self.cfg, "raw", {})  # merged config
        mal = ((self.cfg.parsing or {}).get("malfunction") or "FD000").upper()

        # run-aware output dir: data/02_parsed/<MAL>/<run_id>/
        parsed_dir = self.store.stage_dir("parsed", mal)
        if (self.cfg.parsing or {}).get("clear_output", False):
            log.info(f"Clearing parsed dir (run): {parsed_dir}")
            clear_dir(Path(parsed_dir))

        log.info(f"[run={self.store.run_id}] Parsing project={project}  raw={raw_dir}  -> parsed={parsed_dir}")
        mod.parse_all(raw_dir, str(parsed_dir), cfg_dict)
        self.store.write_latest_pointer("parsed", mal)
        (Path(parsed_dir) / "DONE").touch()
        log.info("Parsing completed.")

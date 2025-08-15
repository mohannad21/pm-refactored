from __future__ import annotations
from importlib import import_module
from src.core.stages import Stage
from src.core.logging import get_logger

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
        parsed_dir = str(self.store.p("parsed"))
        cfg_dict = getattr(self.cfg, "raw", {})  # full merged config

        log.info(f"Parsing project={project}  raw={raw_dir}  -> parsed={parsed_dir}")
        mod.parse_all(raw_dir, parsed_dir, cfg_dict)
        log.info("Parsing completed.")

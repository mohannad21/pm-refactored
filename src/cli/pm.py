# FILE: src/cli/pm.py
import json
import hashlib
from datetime import datetime
import typer
from typing import List, Optional

from src.core.config import ProjectCfg
from src.core.io import ArtifactStore
from src.core.stages import run_stages
from src.preprocessing.parse import ParseStage
from src.preprocessing.split import SplitStage
from src.preprocessing.normalize import NormalizeStage
from src.preprocessing.window import WindowStage

app = typer.Typer(add_completion=False, no_args_is_help=True)

def _short_hash(obj: dict, length: int = 8) -> str:
    blob = json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha1(blob).hexdigest()[:length]

def _run_pipeline(
    *,
    project: str,
    config: Optional[List[str]],
    config_dir: Optional[str],
    root: str,
    run_id: Optional[str],
    skip_if_exists: bool,
    force: bool,
):
    # load config
    if config:
        cfg = ProjectCfg.from_files(config)
    elif config_dir:
        cfg = ProjectCfg.from_dir(config_dir)
    else:
        cfg = ProjectCfg.from_dir(f"projects/{project}/configs")

    mal = ((cfg.parsing or {}).get("malfunction") or "AUTO").upper()
    run_params = {
        "dataset": cfg.dataset_name,
        "malfunction": mal,
        "split": cfg.split or {},
        "normalize": cfg.normalize or {},
        "windowing": cfg.windowing or {},
    }
    param_hash = _short_hash(run_params)

    store = ArtifactStore(root, cfg.paths.model_dump())

    # force overrides skip
    if force:
        skip_if_exists = False

    existing = store.get_experiment_run_id(mal, param_hash)
    if skip_if_exists and existing and store.experiment_is_complete(mal, existing):
        print(f"[run] Found existing COMPLETED run for same parameters: run_id={existing} (mal={mal}, hash={param_hash}). Skipping pipeline.")
        return

    auto_id = f"{datetime.now().strftime('%Y%m%d-%H%M%S')}-{mal}-{param_hash}"
    rid = run_id or auto_id
    store.run_id = rid

    print(f"[run] run_id={store.run_id}  dataset={cfg.dataset_name}  malfunction={mal}  hash={param_hash}")

    run_stages([
        ParseStage(cfg, store),
        SplitStage(cfg, store),
        NormalizeStage(cfg, store),
        WindowStage(cfg, store),
    ])

    store.set_experiment_run_id(mal, param_hash, store.run_id)

# -------- Root style (no subcommand) --------
@app.callback(invoke_without_command=True)
def _root(
    ctx: typer.Context,
    # Accept an optional positional word for compatibility (e.g., "pipeline")
    cmd: Optional[str] = typer.Argument(None, help="(compat) pass 'pipeline' or leave empty"),
    project: str = typer.Option("TURBOFAN", help="Project name (projects/<project>/)"),
    config: List[str] = typer.Option(None, "--config", "-c", help="One or more YAML files to merge"),
    config_dir: Optional[str] = typer.Option(None, "--config-dir", help="Directory with multiple YAMLs"),
    root: str = typer.Option(".", help="Project root for artifact paths"),
    run_id: Optional[str] = typer.Option(None, help="Optional custom run_id (otherwise auto)"),
    skip_if_exists: bool = typer.Option(True, "--skip-if-exists/--no-skip-if-exists", help="Skip if an identical completed run exists"),
    force: bool = typer.Option(False, "--force", "-f", help="Ignore existing completed runs and re-run"),
):
    # If a subcommand is used, don't run here.
    if ctx.invoked_subcommand:
        return
    # Swallow a stray "pipeline" positional word for compatibility.
    if cmd and cmd.lower() not in ("pipeline",):
        raise typer.BadParameter(f"Unexpected argument: {cmd}")
    return _run_pipeline(
        project=project,
        config=config,
        config_dir=config_dir,
        root=root,
        run_id=run_id,
        skip_if_exists=skip_if_exists,
        force=force,
    )

# -------- Subcommand style --------
@app.command()
def pipeline(
    project: str = typer.Option("TURBOFAN", help="Project name (projects/<project>/)"),
    config: List[str] = typer.Option(None, "--config", "-c", help="One or more YAML files to merge"),
    config_dir: Optional[str] = typer.Option(None, "--config-dir", help="Directory with multiple YAMLs"),
    root: str = typer.Option(".", help="Project root for artifact paths"),
    run_id: Optional[str] = typer.Option(None, help="Optional custom run_id (otherwise auto)"),
    skip_if_exists: bool = typer.Option(True, "--skip-if-exists/--no-skip-if-exists", help="Skip if an identical completed run exists"),
    force: bool = typer.Option(False, "--force", "-f", help="Ignore existing completed runs and re-run"),
):
    return _run_pipeline(
        project=project,
        config=config,
        config_dir=config_dir,
        root=root,
        run_id=run_id,
        skip_if_exists=skip_if_exists,
        force=force,
    )

if __name__ == "__main__":
    app()

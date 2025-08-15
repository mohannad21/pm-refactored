import typer
from typing import List, Optional
from importlib import import_module

from src.core.config import ProjectCfg
from src.core.io import ArtifactStore
from src.core.stages import run_stages
from src.preprocessing.parse import ParseStage
from src.preprocessing.split import SplitStage
from src.preprocessing.normalize import NormalizeStage
from src.preprocessing.window import WindowStage

app = typer.Typer(add_completion=False, no_args_is_help=True)

@app.command()
def pipeline(
    project: str = typer.Option("TURBOFAN", help="Project name (matches projects/<project>/)"),
    config: List[str] = typer.Option(None, "--config", "-c", help="One or more YAML files to merge"),
    config_dir: Optional[str] = typer.Option(None, "--config-dir", help="Directory with multiple YAMLs"),
    root: str = typer.Option(".", help="Project root for artifact paths"),
):
    # resolve config
    if config:
        cfg = ProjectCfg.from_files(config)
    elif config_dir:
        cfg = ProjectCfg.from_dir(config_dir)
    else:
        cfg = ProjectCfg.from_dir(f"projects/{project}/configs")

    # artifact store
    store = ArtifactStore(root, cfg.paths.model_dump())

    # run data steps
    run_stages([
        ParseStage(cfg, store),
        SplitStage(cfg, store),
        NormalizeStage(cfg, store),
        WindowStage(cfg, store),
    ])

if __name__ == "__main__":
    app()

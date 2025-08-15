import typer
from src.core.config import ProjectCfg
from src.core.io import ArtifactStore
from src.core.stages import run_stages
from src.pipeline.parse import ParseStage
from src.pipeline.split import SplitStage
from src.pipeline.normalize import NormalizeStage
from src.pipeline.window import WindowStage

app = typer.Typer(add_completion=False, no_args_is_help=True)

@app.command()
def pipeline(config: str = "projects/TORBOFAN/configs.yaml", root: str = "."):
    cfg = ProjectCfg.from_yaml(config)
    store = ArtifactStore(root, cfg.paths.model_dump())
    run_stages([ParseStage(cfg, store),
                SplitStage(cfg, store),
                NormalizeStage(cfg, store),
                WindowStage(cfg, store)])

if __name__ == "__main__":
    app()

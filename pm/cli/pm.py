import typer
from pm.core.config import ProjectCfg
from pm.core.io import ArtifactStore
from pm.core.stages import run_stages
from pm.pipeline.parse import ParseStage
from pm.pipeline.split import SplitStage
from pm.pipeline.normalize import NormalizeStage
from pm.pipeline.window import WindowStage

app = typer.Typer(add_completion=False, no_args_is_help=True)

@app.command()
def pipeline(config: str = "projects/CMAPSS/configs.yaml", root: str = "."):
    cfg = ProjectCfg.from_yaml(config)
    store = ArtifactStore(root, cfg.paths.model_dump())
    run_stages([ParseStage(cfg, store),
                SplitStage(cfg, store),
                NormalizeStage(cfg, store),
                WindowStage(cfg, store)])

if __name__ == "__main__":
    app()

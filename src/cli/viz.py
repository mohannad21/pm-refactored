# FILE: src/cli/viz.py
import typer
from typing import Optional
from dash import Dash, dcc, html

from src.viz import shared
from src.viz import processed_vs_normalized as tab_pvn

app = typer.Typer(add_completion=False, no_args_is_help=True)

@app.command()
def main(
    cmd: Optional[str] = typer.Argument(None, help="(compat) pass 'dash' or leave empty"),
    project: str = typer.Option("TURBOFAN", help="Project name"),
    config_dir: str = typer.Option(..., "--config-dir", help="Directory with YAML configs"),
    root: str = typer.Option(".", help="Project root (base for outputs)"),
    malfunction: Optional[str] = typer.Option(None, help="FD00* (defaults to parsing.malfunction)"),
    run_id: Optional[str] = typer.Option(None, help="Run id (default = latest normalized/processed)"),
    host: str = typer.Option("127.0.0.1", help="Host to bind"),
    port: int = typer.Option(8050, help="Port"),
    debug: bool = typer.Option(False, help="Dash debug"),
):
    # Initialize dynamic paths (no hard-coding)
    shared.init_context(config_dir=config_dir, root=root, malfunction=malfunction, run_id=run_id)

    app_dash = Dash(__name__)
    app_dash.layout = html.Div([
        dcc.Tabs(
            id="tabs",
            value="tab-processed-vs-normalized",
            children=[tab_pvn.layout],
        )
    ])

    tab_pvn.register_callbacks(app_dash)
    app_dash.run(host=host, port=port, debug=debug)

if __name__ == "__main__":
    app()

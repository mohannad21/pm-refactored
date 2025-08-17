# Run the Dash visualization for this project (no CLI args needed).
from __future__ import annotations
from pathlib import Path
import sys
from dash import Dash, dcc, html

# --- make repo importable no matter where this file runs from ---
THIS_FILE = Path(__file__).resolve()
REPO_ROOT = THIS_FILE.parents[2]              # <repo>/
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.viz import shared
from src.viz import processed_vs_normalized as tab_pvn

PROJECT_DIR = THIS_FILE.parent                # projects/TURBOFAN
ROOT        = REPO_ROOT                       # repo root
CONFIG_DIR  = PROJECT_DIR / "configs"

def main(
    host: str = "127.0.0.1",
    port: int = 8050,
    debug: bool = False,
    malfunction: str | None = None,   # e.g., "FD001" (optional)
    run_id: str | None = None,        # pick a specific run (optional)
):
    # resolve the processed/normalized dirs based on latest or provided run_id
    shared.init_context(
        config_dir=str(CONFIG_DIR),
        root=str(ROOT),
        malfunction=malfunction,
        run_id=run_id,
    )

    app = Dash(__name__)
    app.layout = html.Div([
        dcc.Tabs(
            id="tabs",
            value="tab-processed-vs-normalized",
            children=[tab_pvn.layout],
        )
    ])

    tab_pvn.register_callbacks(app)
    app.run(host=host, port=port, debug=debug)

if __name__ == "__main__":
    # tweak defaults here if you like
    main(debug=False)

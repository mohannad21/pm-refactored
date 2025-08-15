# plotly_plots/app.py
from dash import Dash, dcc, html
import os
import pandas as pd

from src.visualization.tab_trajectories import (
    layout as tab4_layout,
    register_callbacks as tab4_register,
)
from src.visualization.tab_original_vs_hidden import (
    layout as tab1_layout,
    register_callbacks as tab1_register,
)
from src.visualization.tab_original_vs_normalized import (
    layout as tab2_layout,
    register_callbacks as tab2_register,
)
from src.visualization.tab_original_vs_predictions import (
    layout as tab3_layout,
    register_callbacks as tab3_register,  # NEW
)

app = Dash(__name__)

import os
BOUNDARY_RING_PATH = "outputs/dash_data/boundary_ring.parquet"
boundary_ring = pd.read_parquet(BOUNDARY_RING_PATH) if os.path.exists(BOUNDARY_RING_PATH) else pd.DataFrame()

try:
    boundary_ring = (
        pd.read_parquet(BOUNDARY_RING_PATH)
        if os.path.exists(BOUNDARY_RING_PATH)
        else pd.DataFrame()
    )
except Exception:
    boundary_ring = pd.DataFrame()

app.layout = html.Div(
    [
        html.H2("Predictive Maintenance Viewer"),
        dcc.Tabs(
            id="tabs",
            value="tab-original-hidden",  # default must match a tab's .value
            children=[
                tab1_layout,              # value="tab-original-hidden"
                tab2_layout,              # value="tab-original-vs-normalized"
                tab3_layout,              # value defined inside tab3 module
                tab4_layout, 
            ],
        ),
    ],
    style={"maxWidth": "1400px", "margin": "0 auto", "padding": "10px"},
)

tab1_register(app)
tab2_register(app)
tab3_register(app)  
tab4_register(app)  

if __name__ == "__main__":
    app.run(debug=True, host="127.0.0.1", port=8050)

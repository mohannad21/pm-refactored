# plotly_plots/tab_original_vs_predictions.py
import os
import re
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from dash import dcc, html, Input, Output, State, ALL, ctx
from . import shared

PREDICTIONS_PATH = os.environ.get("PREDICTIONS_PARQUET", "outputs/dash_data/predictions_all.parquet")

def _read_parquet_safe(path: str) -> pd.DataFrame:
    return pd.read_parquet(path) if path and os.path.exists(path) else pd.DataFrame()

PRED_DF = _read_parquet_safe(PREDICTIONS_PATH)


def _short_engine_label(name: str) -> str:
    """
    Format engine file basename to: '<FDxxx> <engine_number>'
    Works with names like:
      - engine_0001_FD001_test.parquet  -> 'FD001 0001'
      - FD002_engine_0007_test.parquet  -> 'FD002 0007'
    Falls back to basename without extension if pattern not found.
    """
    base = os.path.splitext(name)[0]

    # Try: engine_<num>_<FDxxx>_...
    m = re.search(r"engine_(\d+)_((FD\d{3}))", base, flags=re.IGNORECASE)
    if m:
        eng, fd = m.group(1), m.group(2).upper()
        return f"{fd} {eng}"

    # Try: <FDxxx>_..._engine_<num>
    m = re.search(r"((FD\d{3})).*?engine_(\d+)", base, flags=re.IGNORECASE)
    if m:
        fd, eng = m.group(1).upper(), m.group(2)
        return f"{fd} {eng}"

    # Try generic: find FDxxx anywhere + first number group
    m_fd = re.search(r"(FD\d{3})", base, flags=re.IGNORECASE)
    m_eng = re.search(r"(\d+)", base)
    if m_fd and m_eng:
        return f"{m_fd.group(1).upper()} {m_eng.group(1)}"

    return base  # fallback


layout = dcc.Tab(
    label="Predictions (Original vs Forecast)",
    value="tab-predictions",
    children=[
        # top: engine selector (compact)
        html.Div([
            html.Div([
                html.Label("Engine", style={"display": "block", "fontWeight": 600, "marginBottom": "4px"}),
                dcc.Dropdown(id="pred-engine", clearable=False, style={"width": "260px"}),
            ], style={"display": "inline-block", "paddingRight": "12px"}),
        ], style={"marginBottom": 8}),

        # main: LEFT sensors panel, RIGHT graph
        html.Div([
            html.Div(
                id="sensor-buttons-panel",
                style={
                    "width": "140px", "flex": "0 0 140px",
                    "overflowY": "auto",
                    "borderRight": "1px solid #eee",
                    "paddingRight": "8px",
                    "height": "80vh"
                },
            ),
            dcc.Graph(id="pred-figure-one", style={"height": "80vh", "width": "100%"}),
        ], style={"display": "flex", "gap": "12px"}),

        # store the currently selected sensor
        dcc.Store(id="pred-selected-sensor"),
    ]
)


def register_callbacks(app):

    # Engines from predictions parquet with short labels
    @app.callback(
        Output("pred-engine", "options"),
        Output("pred-engine", "value"),
        Input("tabs", "value"),
        prevent_initial_call=False,
    )
    def _populate_engine_opts(_tab):
        if PRED_DF.empty:
            return [], None
        engines = PRED_DF["engine_file"].dropna().unique().tolist()
        engines.sort()
        opts = [{"label": _short_engine_label(e), "value": e} for e in engines]
        return opts, (engines[0] if engines else None)

    # Build the sensor button panel for the selected engine (left side)
    @app.callback(
        Output("sensor-buttons-panel", "children"),
        Output("pred-selected-sensor", "data"),
        Input("pred-engine", "value"),
        prevent_initial_call=False,
    )
    def _build_sensor_buttons(engine_file):
        if not engine_file:
            return [], None

        # sensors available in normalized engine AND with matching pred_*
        ts_df = shared.read_normalized_engine(engine_file)
        if ts_df.empty:
            return [html.Div("No data for this engine.")], None

        cols = [c for c in ts_df.columns if c not in ("engine_id","cycle","label","engine_kind","time_in_cycles","rul_at_last")]
        ordered = (
            [c for c in cols if c.startswith("s_")] +
            [c for c in cols if c.startswith("st_")] +
            [c for c in cols if not (c.startswith("s_") or c.startswith("st_"))]
        )
        pred_cols = {c.replace("pred_","") for c in PRED_DF.columns if c.startswith("pred_")}
        sensors = [c for c in ordered if c in pred_cols]

        if not sensors:
            return [html.Div("No prediction columns for this engine.")], None

        default_sensor = sensors[0]

        btns = [
            html.Button(
                s,
                id={"type": "sensor-btn", "name": s},
                n_clicks=0,
                title=s,  # native tooltip
                style={
                    "display": "block",
                    "width": "100%",
                    "textAlign": "left",
                    "padding": "6px 8px",
                    "margin": "4px 0",
                    "border": "1px solid #ddd",
                    "borderRadius": "8px",
                    "background": "#f9f9f9",
                    "cursor": "pointer",
                    "fontSize": "12px",
                    "whiteSpace": "nowrap",
                    "overflow": "hidden",
                    "textOverflow": "ellipsis",
                },
            )
            for s in sensors
        ]
        return [html.H4("Sensors", style={"marginTop": 0, "fontSize": "14px"}), *btns], default_sensor

    # Handle sensor button clicks → update pred-selected-sensor
    @app.callback(
        Output("pred-selected-sensor", "data", allow_duplicate=True),
        Input({"type": "sensor-btn", "name": ALL}, "n_clicks"),
        State({"type": "sensor-btn", "name": ALL}, "id"),
        State("pred-selected-sensor", "data"),
        prevent_initial_call=True,
    )
    def _set_selected_sensor(n_clicks_list, ids, current):
        if not ids:
            return current
        trig = ctx.triggered_id
        if isinstance(trig, dict) and trig.get("type") == "sensor-btn":
            return trig.get("name")
        return current

    # Update button styles so the active sensor is highlighted
    @app.callback(
        Output({"type": "sensor-btn", "name": ALL}, "style"),
        Input("pred-selected-sensor", "data"),
        State({"type": "sensor-btn", "name": ALL}, "id"),
        State({"type": "sensor-btn", "name": ALL}, "style"),
        prevent_initial_call=True,
    )
    def _highlight_active_sensor(active, ids, styles):
        out = []
        for i, s in enumerate(ids):
            st = dict(styles[i]) if styles and i < len(styles) else {}
            if s.get("name") == active:
                st.update({"background": "#e6f0ff", "border": "1px solid #6aa0ff", "fontWeight": "600"})
            else:
                st.update({"background": "#f9f9f9", "border": "1px solid #ddd", "fontWeight": "400"})
            out.append(st)
        return out

    # Single-plot: original vs predicted for the selected sensor
    @app.callback(
        Output("pred-figure-one", "figure"),
        Input("pred-engine", "value"),
        Input("pred-selected-sensor", "data"),
    )
    def _update_single_plot(engine_file, sensor):
        if not engine_file or not sensor:
            return go.Figure()

        ts_df = shared.read_normalized_engine(engine_file).sort_values("cycle").reset_index(drop=True)
        if ts_df.empty or sensor not in ts_df.columns:
            return go.Figure()

        pred_df = PRED_DF[PRED_DF["engine_file"] == engine_file].copy()
        if pred_df.empty:
            return go.Figure()
        pred_df = pred_df.sort_values(["engine_id","cycle"]).reset_index(drop=True)

        base = ts_df[["engine_id","cycle","label", sensor]].copy()
        pred_col = f"pred_{sensor}"
        if pred_col in pred_df.columns:
            base = base.merge(pred_df[["engine_id","cycle", pred_col]], on=["engine_id","cycle"], how="left")
        else:
            base[pred_col] = np.nan

        fig = go.Figure()

        # label bands
        fig.update_layout(shapes=shared.build_label_bands(ts_df))

        # originals
        fig.add_trace(go.Scattergl(
            x=base["cycle"], y=base[sensor],
            mode="lines", name=f"{sensor} (orig)"
        ))

        # predictions
        if base[pred_col].notna().any():
            fig.add_trace(go.Scattergl(
                x=base["cycle"], y=base[pred_col],
                mode="lines", name=f"{sensor} (pred)",
                line=dict(dash="dash")
            ))

        fig.update_layout(
            title=f"Original vs Predicted — {_short_engine_label(engine_file)} · {sensor}",
            xaxis_title="Cycle", yaxis_title="Value",
            hovermode="x",
            margin=dict(l=10, r=10, t=50, b=10),
            legend=dict(orientation="h", y=1.02),
            height=800
        )
        return fig

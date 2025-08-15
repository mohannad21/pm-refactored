# plotly_plots/tab_original_vs_hidden.py
import os
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from dash import dcc, html, Input, Output
from . import shared

# Optional boundary overlay (drawn if present)
BOUNDARY_RING_PATH = "outputs/dash_data/boundary_ring.parquet"
BOUNDARY_RING = (
    pd.read_parquet(BOUNDARY_RING_PATH)
    if os.path.exists(BOUNDARY_RING_PATH)
    else pd.DataFrame()
)

layout = dcc.Tab(
    label="Original vs Hidden Space",
    value="tab-original-hidden",
    children=[
        html.Div(
            [
                html.Div(
                    [
                        html.Label("Engine File"),
                        dcc.Dropdown(id="orig-hidden-engine", clearable=False),
                    ],
                    style={"width": "40%", "display": "inline-block", "paddingRight": "12px"},
                ),
                html.Div(
                    [
                        html.Label("Sensors (Original)"),
                        dcc.Dropdown(id="orig-hidden-sensors", multi=True, clearable=False),
                    ],
                    style={"width": "40%", "display": "inline-block"},
                ),
            ],
            style={"marginBottom": 8},
        ),
        dcc.Graph(id="orig-hidden-plot", style={"height": "60vh"}),
        dcc.Graph(id="orig-ts-plot", style={"height": "40vh"}),
    ],
)

def _compute_global_xy_bounds():
    """
    Use the biggest extents from ALL datapoints (background + all focus engines).
    Returns (xmin, xmax, ymin, ymax) or None if not available.
    """
    xs, ys = [], []
    for df in (shared.BG_DF, shared.FOCUS_ALL):
        if getattr(df, "empty", True):
            continue
        if "x" in df.columns and "y" in df.columns:
            x = df["x"].to_numpy(dtype=float, copy=False)
            y = df["y"].to_numpy(dtype=float, copy=False)
            mask = np.isfinite(x) & np.isfinite(y)
            if mask.any():
                xs.append(x[mask])
                ys.append(y[mask])
    if not xs:
        return None

    x_all = np.concatenate(xs)
    y_all = np.concatenate(ys)
    xmin, xmax = float(np.min(x_all)), float(np.max(x_all))
    ymin, ymax = float(np.min(y_all)), float(np.max(y_all))

    # Handle degenerate ranges
    if not np.isfinite(xmin) or not np.isfinite(xmax) or xmin == xmax:
        xmin, xmax = xmin - 0.5, xmax + 0.5
    if not np.isfinite(ymin) or not np.isfinite(ymax) or ymin == ymax:
        ymin, ymax = ymin - 0.5, ymax + 0.5

    # Pad by 5%
    dx = xmax - xmin
    dy = ymax - ymin
    padx = 0.05 * (dx if dx > 0 else 1.0)
    pady = 0.05 * (dy if dy > 0 else 1.0)
    return (xmin - padx, xmax + padx, ymin - pady, ymax + pady)

# Compute once at import — fixed global bounds for the session
_GLOBAL_BOUNDS = _compute_global_xy_bounds()

def register_callbacks(app):

    # Engines come from the embedding file (outputs/dash_data/emb_focus_all.parquet)
    @app.callback(
        Output("orig-hidden-engine", "options"),
        Output("orig-hidden-engine", "value"),
        Input("tabs", "value"),
        prevent_initial_call=False,
    )
    def load_engine_options(_tab):
        engines = shared.engine_file_options()
        opts = [{"label": e, "value": e} for e in engines]
        return opts, (engines[0] if engines else None)

    # Sensors come from the selected *normalized* engine file under datasets/04_normalized
    @app.callback(
        Output("orig-hidden-sensors", "options"),
        Output("orig-hidden-sensors", "value"),
        Input("orig-hidden-engine", "value"),
        prevent_initial_call=False,
    )
    def load_sensor_options(engine_file):
        df = shared.read_normalized_engine(engine_file)
        if df.empty:
            return [], []
        # prefer sensors (s_*) then settings (st_*)
        cols = [c for c in df.columns if c not in ("engine_id", "cycle", "label", "engine_kind", "time_in_cycles", "rul_at_last")]
        ordered = (
            [c for c in cols if c.startswith("s_")]
            + [c for c in cols if c.startswith("st_")]
            + [c for c in cols if not (c.startswith("s_") or c.startswith("st_"))]
        )
        opts = [{"label": c, "value": c} for c in ordered]
        return opts, ordered[:3]  # default to max 3

    # Main plots: hidden space from outputs/dash_data; original TS from normalized engine
    @app.callback(
        Output("orig-hidden-plot", "figure"),
        Output("orig-ts-plot", "figure"),
        Input("orig-hidden-engine", "value"),
        Input("orig-hidden-sensors", "value"),
        Input("orig-ts-plot", "hoverData"),
    )
    def update_graphs(engine_file, sensors, hoverData):
        if not engine_file or shared.FOCUS_ALL.empty:
            return go.Figure(), go.Figure()

        # Hidden space focus for this engine (from emb_focus_all.parquet)
        focus_df = shared.FOCUS_ALL[shared.FOCUS_ALL["engine_file"] == engine_file].copy()
        if focus_df.empty:
            return go.Figure(), go.Figure()

        # Sort by cycle for a sane path
        if "cycle_origin" in focus_df.columns:
            focus_df = focus_df.sort_values("cycle_origin")

        focus_df["label_name"] = focus_df["label"].map(shared.LABEL_MAP).fillna(focus_df["label"].astype(str))
        cycles_sorted = np.sort(focus_df["cycle_origin"].to_numpy())

        # Original series: read the selected normalized engine parquet
        ts_df = shared.read_normalized_engine(engine_file).sort_values("cycle").reset_index(drop=True)
        ts_plot = shared.thin_df(ts_df, max_points=4000)


        # Hidden space figure
        fig_hidden = go.Figure()

        # Background cloud
        if not shared.BG_DF.empty:
            fig_hidden.add_trace(
                go.Scattergl(
                    x=shared.BG_DF["x"],
                    y=shared.BG_DF["y"],
                    mode="markers",
                    marker_color="rgba(120,120,120,0.45)",
                    name="Background",
                    hoverinfo="skip",
                )
            )

        # Boundary ring overlay (if present)
        if not BOUNDARY_RING.empty:
            fig_hidden.add_trace(
                go.Scattergl(
                    x=BOUNDARY_RING["x"],
                    y=BOUNDARY_RING["y"],
                    mode="lines",
                    name="Boundary (95%)",
                    line=dict(color="royalblue", width=2),
                    hoverinfo="skip",
                )
            )
            # soft fill needs non-GL trace
            fig_hidden.add_trace(
                go.Scatter(
                    x=BOUNDARY_RING["x"].tolist() + [BOUNDARY_RING["x"].iloc[0]],
                    y=BOUNDARY_RING["y"].tolist() + [BOUNDARY_RING["y"].iloc[0]],
                    mode="lines",
                    line=dict(width=0),
                    fill="toself",
                    fillcolor="rgba(65,105,225,0.08)",
                    name="Safe zone",
                    showlegend=False,
                    hoverinfo="skip",
                )
            )

        # Trajectory line + points
        fig_hidden.add_trace(
            go.Scattergl(
                x=focus_df["x"],
                y=focus_df["y"],
                mode="lines",
                line=dict(width=2, color="rgba(0,0,0,0.35)"),
                name="Trajectory",
                hoverinfo="skip",
            )
        )
        fig_hidden.add_trace(
            go.Scattergl(
                x=focus_df["x"],
                y=focus_df["y"],
                mode="markers",
                marker=dict(size=11, line=dict(width=0.6, color="black")),
                marker_color=focus_df["label"].map(shared.POINT_COLOR),
                text=[f"cycle:{c}, label:{l}" for c, l in zip(focus_df["cycle_origin"], focus_df["label_name"])],
                hovertemplate="%{text}<extra></extra>",
                showlegend=False,
            )
        )

        # ---- Fixed axis ranges from GLOBAL biggest datapoints ----
        if _GLOBAL_BOUNDS is not None:
            gx0, gx1, gy0, gy1 = _GLOBAL_BOUNDS
        else:
            # Fallback to current traces if globals unavailable
            xmin = float(min(focus_df["x"].min(), shared.BG_DF["x"].min() if not shared.BG_DF.empty else focus_df["x"].min()))
            xmax = float(max(focus_df["x"].max(), shared.BG_DF["x"].max() if not shared.BG_DF.empty else focus_df["x"].max()))
            ymin = float(min(focus_df["y"].min(), shared.BG_DF["y"].min() if not shared.BG_DF.empty else focus_df["y"].min()))
            ymax = float(max(focus_df["y"].max(), shared.BG_DF["y"].max() if not shared.BG_DF.empty else focus_df["y"].max()))
            dx = xmax - xmin if xmax > xmin else 1.0
            dy = ymax - ymin if ymax > ymin else 1.0
            gx0, gx1 = xmin - 0.05 * dx, xmax + 0.05 * dx
            gy0, gy1 = ymin - 0.05 * dy, ymax + 0.05 * dy

        fig_hidden.update_xaxes(range=[gx0, gx1], autorange=False)
        fig_hidden.update_yaxes(range=[gy0, gy1], autorange=False, scaleanchor="x", scaleratio=1)

        fig_hidden.update_layout(
            title="Hidden Space (PCA)",
            xaxis_title="PC1",
            yaxis_title="PC2",
            margin=dict(l=10, r=10, t=50, b=10),
            legend=dict(orientation="h", y=1.02),
        )

        # Time series figure
        fig_ts = go.Figure()
        sensors = sensors or []
        for s in sensors:
            if s in ts_plot.columns:
                fig_ts.add_trace(go.Scattergl(x=ts_plot["cycle"], y=ts_plot[s], mode="lines", name=s))

        # Hover link: TS → highlight point in hidden
        if hoverData and "points" in hoverData and hoverData["points"]:
            hvx = hoverData["points"][0].get("x")
            matched_cycle = shared.nearest_cycle_origin(cycles_sorted, hvx)
            if matched_cycle is not None:
                match = focus_df[focus_df["cycle_origin"] == matched_cycle]
                if not match.empty:
                    fig_hidden.add_trace(
                        go.Scattergl(
                            x=match["x"],
                            y=match["y"],
                            mode="markers",
                            marker=dict(size=18, symbol="star"),
                            marker_color="gold",
                            name="Hovered",
                            hoverinfo="skip",
                            showlegend=False,
                        )
                    )
                    fig_ts.add_vline(x=matched_cycle, line_width=2, line_dash="dash", line_color="gold")

        fig_ts.update_layout(
            title="Original (from Normalized engines)",
            xaxis_title="Cycle",
            yaxis_title="Value",
            hovermode="x",
            margin=dict(l=10, r=10, t=50, b=10),
            legend=dict(orientation="h", y=1.02),
        )
        return fig_hidden, fig_ts

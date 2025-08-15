# plotly_plots/tab_original_vs_normalized.py
import os
import plotly.graph_objects as go
from dash import dcc, html, Input, Output
from . import shared

layout = dcc.Tab(label="Original vs Normalized", value="tab-original-vs-normalized", children=[
    html.Div([
        html.Div([
            html.Label("Engine (normalized file)"),
            dcc.Dropdown(id="norm-file", clearable=False),
        ], style={"width": "40%", "display": "inline-block", "paddingRight": "12px"}),

        html.Div([
            html.Label("Sensors"),
            dcc.Dropdown(id="norm-sensors", multi=True, clearable=False),
        ], style={"width": "55%", "display": "inline-block"}),
    ], style={"marginBottom": 8}),

    dcc.Graph(id="norm-plot", style={"height": "48vh", "marginBottom": "10px"}),
    dcc.Graph(id="orig-plot", style={"height": "48vh"}),
])

def _vline_at_cycle(x):
    """Vertical guide line spanning full plot height."""
    return dict(
        type="line",
        x0=x, x1=x,
        yref="paper", y0=0, y1=1,
        line=dict(width=1.5, dash="dot", color="#444")
    )

def register_callbacks(app):

    @app.callback(
        Output("norm-file", "options"),
        Output("norm-file", "value"),
        Input("tabs", "value"),
        prevent_initial_call=False,
    )
    def populate_files(_tab_value):
        files = shared.list_normalized_files()
        opts = [{"label": f, "value": f} for f in files]
        return opts, (files[0] if files else None)

    @app.callback(
        Output("norm-sensors", "options"),
        Output("norm-sensors", "value"),
        Input("norm-file", "value"),
    )
    def populate_sensors(filename):
        if not filename:
            return [], []
        # Read normalized file (single engine per file)
        npath = os.path.join(shared.NORMALIZED_DIR, filename)
        ndf = shared._read_parquet_safe(npath)
        cols = [c for c in ndf.columns if c not in ("engine_id","cycle","label","engine_kind","time_in_cycles","rul_at_last")]
        ordered = [c for c in cols if c.startswith("s_")] + [c for c in cols if c.startswith("st_")] + [c for c in cols if not (c.startswith("s_") or c.startswith("st_"))]
        opts = [{"label": s, "value": s} for s in ordered]
        default_sel = ordered[:3]  # show max 3 sensors by default
        return opts, default_sel

    @app.callback(
        Output("norm-plot", "figure"),
        Output("orig-plot", "figure"),
        Input("norm-file", "value"),
        Input("norm-sensors", "value"),
        Input("norm-plot", "hoverData"),
        Input("orig-plot", "hoverData"),
    )
    def update_plots(filename, sensors, hover_norm, hover_orig):
        if not filename:
            return go.Figure(), go.Figure()

        npath = os.path.join(shared.NORMALIZED_DIR, filename)
        opath = os.path.join(shared.PROCESSED_DIR, filename)  # original data dir

        ndf = shared._read_parquet_safe(npath)
        odf = shared._read_parquet_safe(opath)

        ndf = ndf.sort_values("cycle").reset_index(drop=True)
        odf = odf.sort_values("cycle").reset_index(drop=True) if not odf.empty else odf
        nplot = shared.thin_df(ndf, max_points=4000)
        oplot = shared.thin_df(odf, max_points=4000) if not odf.empty else odf

        def _cycle_from_hover(hd):
            try:
                return hd["points"][0]["x"] if hd and "points" in hd and hd["points"] else None
            except Exception:
                return None
        hover_cycle = _cycle_from_hover(hover_norm) or _cycle_from_hover(hover_orig)

        # ---- Normalized plot ----
        fig_norm = go.Figure()
        shapes_norm = list(shared.build_label_bands(ndf))
        if hover_cycle is not None:
            shapes_norm.append(_vline_at_cycle(hover_cycle))
        for s in (sensors or []):
            if s in nplot.columns:
                fig_norm.add_trace(go.Scattergl(x=nplot["cycle"], y=nplot[s], mode="lines", name=s))
        if "label" in ndf.columns and (sensors or []):
            first_y = ndf[sensors[0]].min() if sensors and sensors[0] in ndf.columns else 0
            fig_norm.add_trace(go.Scattergl(
                x=ndf["cycle"], y=[first_y]*len(ndf),
                mode="markers", marker=dict(size=6),
                marker_color=ndf["label"].map(shared.POINT_COLOR),
                hovertext=[shared.LABEL_MAP.get(int(l), str(l)) for l in ndf["label"]],
                hovertemplate="cycle=%{x}, %{hovertext}<extra></extra>",
                showlegend=False
            ))
        fig_norm.update_layout(
            title=f"Normalized — {filename}",
            xaxis_title="Cycle", yaxis_title="Value",
            hovermode="x", legend=dict(orientation="h", y=1.02),
            margin=dict(l=10, r=10, t=50, b=10),
            shapes=shapes_norm,
        )

        # ---- Original plot ----
        fig_orig = go.Figure()
        if not odf.empty:
            shapes_orig = list(shared.build_label_bands(odf))
            if hover_cycle is not None:
                shapes_orig.append(_vline_at_cycle(hover_cycle))
            for s in (sensors or []):
                if s in oplot.columns:
                    fig_orig.add_trace(go.Scattergl(x=oplot["cycle"], y=oplot[s], mode="lines", name=s))
            if "label" in odf.columns and (sensors or []):
                first_y_o = odf[sensors[0]].min() if sensors and sensors[0] in odf.columns else 0
                fig_orig.add_trace(go.Scattergl(
                    x=odf["cycle"], y=[first_y_o]*len(odf),
                    mode="markers", marker=dict(size=6),
                    marker_color=odf["label"].map(shared.POINT_COLOR),
                    hovertext=[shared.LABEL_MAP.get(int(l), str(l)) for l in odf["label"]],
                    hovertemplate="cycle=%{x}, %{hovertext}<extra></extra>",
                    showlegend=False
                ))
            fig_orig.update_layout(
                title=f"Original — {filename}",
                xaxis_title="Cycle", yaxis_title="Value",
                hovermode="x", legend=dict(orientation="h", y=1.02),
                margin=dict(l=10, r=10, t=50, b=10),
                shapes=shapes_orig,
            )
        else:
            shapes_orig = []
            if hover_cycle is not None:
                shapes_orig.append(_vline_at_cycle(hover_cycle))
            fig_orig.update_layout(
                title=f"Original — {filename} (file not found in processed dir)",
                margin=dict(l=10, r=10, t=50, b=10),
                shapes=shapes_orig,
            )

        return fig_norm, fig_orig

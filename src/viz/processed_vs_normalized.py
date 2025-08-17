# FILE: src/viz/processed_vs_normalized.py
import os
import re
from typing import List, Tuple, Optional, Dict, Set

import plotly.graph_objects as go
from dash import dcc, html, Input, Output, State
import pandas as pd

from . import shared

# Slightly narrower than before
_PAGE_STYLE = {"maxWidth": "1000px", "width": "90vw", "margin": "0 auto"}

layout = dcc.Tab(
    label="Processed vs Normalized",
    value="tab-processed-vs-normalized",
    children=[
        html.Div(
            [
                html.Div(
                    [
                        html.Label("Split"),
                        dcc.Dropdown(id="pvn-split", clearable=False),
                    ],
                    style={"display": "inline-block", "width": "32%", "paddingRight": "8px"},
                ),
                html.Div(
                    [
                        html.Label("Malfunction"),
                        dcc.Dropdown(id="pvn-mal", clearable=False),
                    ],
                    style={"display": "inline-block", "width": "32%", "paddingRight": "8px"},
                ),
                html.Div(
                    [
                        html.Label("Engine"),
                        dcc.Dropdown(id="pvn-engine", clearable=False),
                    ],
                    style={"display": "inline-block", "width": "32%"},
                ),

                dcc.Graph(id="pvn-plot-processed",  style={"height": "45vh", "marginTop": "10px"}),
                dcc.Graph(id="pvn-plot-normalized", style={"height": "45vh", "marginTop": "10px"}),
            ],
            style=_PAGE_STYLE,
        ),
    ],
)

# Accept both classic FD001-style and custom (e.g., AZURE) malfunction tags
_FILENAME_RE = re.compile(r"^engine_([A-Za-z0-9]+)_(.+)__([A-Za-z]+)\.parquet$")

def _parse_filename(fname: str) -> Optional[Tuple[str, str, str]]:
    m = _FILENAME_RE.match(fname)
    if not m:
        return None
    mal, eng, split = m.group(1).upper(), m.group(2), m.group(3).lower()
    return mal, eng, split

def _available_triplets() -> Set[Tuple[str, str, str]]:
    """Return (mal, eng, split) that exist in BOTH processed and normalized."""
    pdir, ndir = shared.PROCESSED_DIR, shared.NORMALIZED_DIR
    if not (os.path.isdir(pdir) and os.path.isdir(ndir)):
        return set()

    def _as_set(d):
        out = set()
        for f in os.listdir(d):
            if f.endswith(".parquet"):
                parsed = _parse_filename(f)
                if parsed:
                    out.add(parsed)
        return out

    proc = _as_set(pdir)
    norm = _as_set(ndir)
    return proc.intersection(norm)

def _by_split(trips: Set[Tuple[str, str, str]]) -> Dict[str, Set[Tuple[str, str, str]]]:
    out: Dict[str, Set[Tuple[str, str, str]]] = {}
    for t in trips:
        out.setdefault(t[2], set()).add(t)
    return out

def _mals_for_split(trips: Set[Tuple[str, str, str]], split: str) -> List[str]:
    return sorted({mal for (mal, _eng, sp) in trips if sp == split})

def _engs_for_split_mal(trips: Set[Tuple[str, str, str]], split: str, mal: str) -> List[str]:
    return sorted({eng for (m, eng, sp) in trips if sp == split and m == mal})

def _fname(mal: str, eng: str, split: str) -> str:
    return f"engine_{mal}_{eng}__{split}.parquet"

def _sensor_columns(df: pd.DataFrame) -> List[str]:
    non = {"engine_id", "cycle", "label"}
    num = df.select_dtypes(include=["number"]).columns.tolist()
    return [c for c in num if c not in non]

def _vline_at_cycle(x):
    return dict(type="line", x0=x, x1=x, yref="paper", y0=0, y1=1,
                line=dict(width=1.5, dash="dot", color="#444"))

def _cycle_from_hover(hd):
    try:
        return hd["points"][0]["x"] if hd and "points" in hd and hd["points"] else None
    except Exception:
        return None

def _band_shapes(pdf: pd.DataFrame, ndf: pd.DataFrame):
    # Prefer labels from the processed view; fall back to normalized if needed
    sh = shared.build_label_bands(pdf)
    if not sh:
        sh = shared.build_label_bands(ndf)
    return sh

def register_callbacks(app):
    # 1) Populate dependent dropdowns (split -> mal -> engine)
    @app.callback(
        Output("pvn-split", "options"),
        Output("pvn-split", "value"),
        Output("pvn-mal", "options"),
        Output("pvn-mal", "value"),
        Output("pvn-engine", "options"),
        Output("pvn-engine", "value"),
        Input("tabs", "value"),
        Input("pvn-split", "value"),
        Input("pvn-mal", "value"),
        prevent_initial_call=False,
    )
    def populate_dropdowns(_tab_val, split_val, mal_val):
        trips = _available_triplets()
        if not trips:
            return [], None, [], None, [], None

        splits = sorted({sp for (_m, _e, sp) in trips})
        split_cur = split_val if split_val in splits else (splits[0] if splits else None)

        mals = _mals_for_split(trips, split_cur) if split_cur else []
        mal_cur = mal_val if (mal_val in mals) else (mals[0] if mals else None)

        engs = _engs_for_split_mal(trips, split_cur, mal_cur) if (split_cur and mal_cur) else []
        eng_cur = engs[0] if engs else None

        return (
            [{"label": s, "value": s} for s in splits], split_cur,
            [{"label": m, "value": m} for m in mals], mal_cur,
            [{"label": e, "value": e} for e in engs], eng_cur
        )

    # 2) Plot updates
    @app.callback(
        Output("pvn-plot-processed", "figure"),
        Output("pvn-plot-normalized", "figure"),
        Input("pvn-split", "value"),
        Input("pvn-mal", "value"),
        Input("pvn-engine", "value"),
        Input("pvn-plot-processed", "hoverData"),
        Input("pvn-plot-normalized", "hoverData"),
    )
    def update_plots(split_val, mal_val, eng_val, hover_proc, hover_norm):
        empty = go.Figure()
        if not (split_val and mal_val and eng_val):
            return empty, empty

        filename = _fname(mal_val, eng_val, split_val)
        p_path = os.path.join(shared.PROCESSED_DIR,  filename)
        n_path = os.path.join(shared.NORMALIZED_DIR, filename)

        pdf = shared._read_parquet_safe(p_path)
        ndf = shared._read_parquet_safe(n_path)

        if pdf.empty and ndf.empty:
            return empty, empty

        if "cycle" in pdf.columns: pdf = pdf.sort_values("cycle").reset_index(drop=True)
        if "cycle" in ndf.columns: ndf = ndf.sort_values("cycle").reset_index(drop=True)

        pplot = shared.thin_df(pdf, max_points=4000) if not pdf.empty else pdf
        nplot = shared.thin_df(ndf, max_points=4000) if not ndf.empty else ndf

        hover_cycle = _cycle_from_hover(hover_proc) or _cycle_from_hover(hover_norm)
        shapes = _band_shapes(pdf, ndf)
        shapes_p = list(shapes)
        shapes_n = list(shapes)
        if hover_cycle is not None:
            vline = _vline_at_cycle(hover_cycle)
            shapes_p.append(vline)
            shapes_n.append(vline)

        # Processed
        fig_p = go.Figure()
        for s in _sensor_columns(pplot) if not pplot.empty else []:
            fig_p.add_trace(go.Scattergl(x=pplot["cycle"], y=pplot[s], mode="lines", name=s))
        fig_p.update_layout(
            title=f"Original (Processed) — {filename}",
            xaxis_title="Cycle", yaxis_title="Value",
            hovermode="x", legend=dict(orientation="h", y=1.02),
            margin=dict(l=10, r=10, t=50, b=10),
            shapes=shapes_p,
            paper_bgcolor="white", plot_bgcolor="white",
        )

        # Normalized
        fig_n = go.Figure()
        for s in _sensor_columns(nplot) if not nplot.empty else []:
            fig_n.add_trace(go.Scattergl(x=nplot["cycle"], y=nplot[s], mode="lines", name=s))
        fig_n.update_layout(
            title=f"Normalized — {filename}",
            xaxis_title="Cycle", yaxis_title="Value",
            hovermode="x", legend=dict(orientation="h", y=1.02),
            margin=dict(l=10, r=10, t=50, b=10),
            shapes=shapes_n,
            paper_bgcolor="white", plot_bgcolor="white",
        )

        return fig_p, fig_n

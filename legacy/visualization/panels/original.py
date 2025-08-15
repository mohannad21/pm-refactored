# src/visualization/panels/original_panel.py
from __future__ import annotations
import plotly.graph_objects as go

from src.visualization import shared
from .common import LOOK_BACK

def build(
    engine_file: str,
    h_cycle: int | None,
    sensors: list[str] | None,
    look_back: int | None = None,   # <- optional for backward compatibility
):
    """
    Render original (normalized) sensors up to h.
    If look_back is provided, it overrides the default from common.LOOK_BACK.
    """
    fig_ts = go.Figure()
    if not engine_file:
        return fig_ts

    ts = shared.read_normalized_engine(engine_file)
    if ts.empty:
        fig_ts.update_layout(
            title="Original (normalized) — no engine data found",
            margin=dict(l=10, r=10, t=50, b=10),
        )
        return fig_ts

    lb = LOOK_BACK if look_back is None else int(look_back)

    ts = ts.sort_values("cycle").reset_index(drop=True)
    # label bands (if any)
    fig_ts.update_layout(shapes=shared.build_label_bands(ts))

    sensors = sensors or []
    for s in sensors:
        if s in ts.columns:
            fig_ts.add_trace(go.Scattergl(x=ts["cycle"], y=ts[s], mode="lines", name=s))

    if h_cycle is not None:
        # vertical at h
        fig_ts.add_vline(x=int(h_cycle), line_width=2, line_dash="dash", line_color="gold")
        # look_back shading
        lb_start = max(int(ts["cycle"].min()), int(h_cycle) - lb + 1)
        fig_ts.add_vrect(
            x0=lb_start, x1=int(h_cycle),
            fillcolor="gold", opacity=0.15, line_width=0, layer="below"
        )

    fig_ts.update_layout(
        title=f"Original (normalized) — look_back={lb}",
        xaxis_title="Cycle", yaxis_title="Value",
        hovermode="x",
        margin=dict(l=10, r=10, t=50, b=10),
        legend=dict(orientation="h", y=1.02),
    )
    return fig_ts

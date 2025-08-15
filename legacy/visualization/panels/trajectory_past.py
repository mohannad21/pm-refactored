# src/visualization/panels/trajectory_past.py
from __future__ import annotations
import plotly.graph_objects as go

from src.visualization import shared
from .common import engine_focus, RING

def build(engine_file: str, h_cycle: int | None):
    fig_lat = go.Figure()
    if not engine_file or h_cycle is None:
        fig_lat.update_layout(
            title="Latent (last 5)",
            xaxis_title="PC1", yaxis_title="PC2",
            margin=dict(l=10, r=10, t=50, b=10),
            legend=dict(orientation="h", y=1.02),
        )
        return fig_lat

    f = engine_focus(engine_file)
    if f.empty:
        return fig_lat

    # Background (scatter cloud)
    if not shared.BG_DF.empty:
        fig_lat.add_trace(go.Scattergl(
            x=shared.BG_DF["x"], y=shared.BG_DF["y"], mode="markers",
            marker_color="rgba(120,120,120,0.35)", name="Background", hoverinfo="skip"
        ))
    # Boundary ring (if available)
    if not RING.empty:
        fig_lat.add_trace(go.Scattergl(
            x=RING["x"], y=RING["y"], mode="lines",
            name="Boundary", line=dict(width=2), hoverinfo="skip"
        ))

    # Only the last 5 steps up to h
    f_up = f[f["cycle_origin"] <= h_cycle]
    tail = f_up.tail(5)
    fig_lat.add_trace(go.Scattergl(
        x=tail["x"], y=tail["y"], mode="lines+markers",
        line=dict(width=3, color="black"),
        marker=dict(size=8),
        name="last 5",
    ))
    # Head marker at current point
    last = tail.tail(1)
    if not last.empty:
        fig_lat.add_trace(go.Scattergl(
            x=last["x"], y=last["y"], mode="markers",
            marker=dict(size=14, color="gold", symbol="star"),
            name="h", hoverinfo="skip"
        ))

    fig_lat.update_layout(
        title=f"Latent (last 5 up to cycle {h_cycle})",
        xaxis_title="PC1", yaxis_title="PC2",
        margin=dict(l=10, r=10, t=50, b=10),
        legend=dict(orientation="h", y=1.02)
    )
    return fig_lat

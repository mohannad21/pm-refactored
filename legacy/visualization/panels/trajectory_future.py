# src/visualization/panels/trajectory_future.py
from __future__ import annotations
import numpy as np
import plotly.graph_objects as go
from .common import get_paths_and_xy
from src.visualization import shared
from .common import (
    engine_focus,
    load_cfg,
    z_for_cycle,
    project_xy,
    RING,
    load_boundary_model,        # <-- import (needed for scaled ring)
)

from src.generators.diffusion.sample import generate_paths_for_engine as _sample_paths_latent


def build(engine_file, h_cycle, q_paths, v_horizon,
          eta=None, step_k=None, step_k_norm=None, boundary_k=None, **_):
    """
    Future trajectories in latent (PCA) space starting from the current cycle.
    """
    fig = go.Figure()

    # Early exit / empty states
    if not engine_file or h_cycle is None:
        fig.update_layout(
            title="Futures — awaiting selection",
            xaxis_title="PC1",
            yaxis_title="PC2",
            margin=dict(l=10, r=10, t=50, b=10),
            legend=dict(orientation="h", y=1.02),
        )
        return fig

    f = engine_focus(engine_file)
    if f.empty:
        fig.update_layout(
            title="Futures — no embedding data for this engine",
            xaxis_title="PC1",
            yaxis_title="PC2",
            margin=dict(l=10, r=10, t=50, b=10),
            legend=dict(orientation="h", y=1.02),
        )
        return fig

    # Background cloud
    if not shared.BG_DF.empty:
        fig.add_trace(
            go.Scattergl(
                x=shared.BG_DF["x"],
                y=shared.BG_DF["y"],
                mode="markers",
                marker_color="rgba(120,120,120,0.35)",
                name="Background",
                hoverinfo="skip",
            )
        )

    # Boundary ring (scaled when boundary_k is set)
    if not RING.empty:
        bm = load_boundary_model()
        if bm is not None and (boundary_k is not None):
            s = float(boundary_k)
            cx, cy = float(bm["center"][0]), float(bm["center"][1])
            xs = cx + (RING["x"] - cx) * s
            ys = cy + (RING["y"] - cy) * s
        else:
            xs, ys = RING["x"], RING["y"]

        fig.add_trace(go.Scattergl(
            x=xs, y=ys, mode="lines",
            name="Boundary", line=dict(width=2), hoverinfo="skip"
        ))

    # Current starting point (up to h)
    f_up = f[f["cycle_origin"] <= h_cycle]
    cur = f_up.tail(1)
    cur_x = cur_y = None
    if not cur.empty:
        fig.add_trace(
            go.Scattergl(
                x=cur["x"],
                y=cur["y"],
                mode="markers",
                marker=dict(size=12, color="gold", symbol="star"),
                name="start",
                hoverinfo="skip",
            )
        )
        cur_x = float(cur["x"].iloc[0])
        cur_y = float(cur["y"].iloc[0])

    # ---- Build a temporary config (SHALLOW overrides only) ----
    cfg = load_cfg()
    diff = dict((cfg.get("diffusion") or {}))
    samp = dict((diff.get("sampling") or {}))

    if v_horizon is not None:
        diff["horizon"] = int(v_horizon)
    if step_k is not None:
        diff["step_clip_k"] = float(step_k)
    if step_k_norm is not None:
        diff["step_clip_k_norm"] = float(step_k_norm)
    if eta is not None:
        samp["eta"] = float(eta)
    if q_paths is not None:
        samp["n_paths"] = int(q_paths)

    diff["sampling"] = samp
    cfg2 = dict(cfg)
    cfg2["diffusion"] = diff

    # ---- Sample futures from current latent ----
    zc, li, _ = z_for_cycle(engine_file, h_cycle)
    if zc is None:
        fig.update_layout(
            title=f"Futures from cycle {h_cycle} — no latent found",
            xaxis_title="PC1",
            yaxis_title="PC2",
            margin=dict(l=10, r=10, t=50, b=10),
            legend=dict(orientation="h", y=1.02),
        )
        return fig

    q = int(samp.get("n_paths", 5))
    v = int(diff.get("horizon", 5))
    eta_used = float(samp.get("eta", 0.0))

    paths, xy, q, v = get_paths_and_xy(
        engine_file, int(h_cycle), q_paths, v_horizon, eta, step_k, step_k_norm
    )
    if xy is None or q == 0 or v == 0:
        fig.update_layout(
            title=f"Futures from cycle {h_cycle} — no latent found",
            xaxis_title="PC1", yaxis_title="PC2",
            margin=dict(l=10, r=10, t=50, b=10),
            legend=dict(orientation="h", y=1.02),
        )
        return fig
    xy = project_xy(paths)  # [q, v, 2]

    # Show at most max_paths in the UI to keep it responsive
    show_cap = int((cfg.get("viz") or {}).get("max_paths", 30))
    show_n = min(q, show_cap)

    for i in range(min(show_n, xy.shape[0])):
        xs = xy[i, :, 0].tolist()
        ys = xy[i, :, 1].tolist()
        if cur_x is not None and cur_y is not None:
            xs = [cur_x] + xs
            ys = [cur_y] + ys
        fig.add_trace(
            go.Scattergl(
                x=xs,
                y=ys,
                mode="lines+markers",
                line=dict(width=3),
                marker=dict(size=6),
                name=("sample" if i == 0 else None),
                showlegend=(i == 0),
            )
        )

    # Fix axes roughly to background extents, if available
    if not shared.BG_DF.empty:
        x_min, x_max = float(shared.BG_DF["x"].min()), float(shared.BG_DF["x"].max())
        y_min, y_max = float(shared.BG_DF["y"].min()), float(shared.BG_DF["y"].max())
        fig.update_xaxes(range=[x_min, x_max])
        fig.update_yaxes(range=[y_min, y_max])

    # Title shows the effective knobs used
    title_bits = [f"{show_n} paths × {v} steps", f"η={eta_used:g}"]
    if "step_clip_k" in diff:
        title_bits.append(f"k={float(diff['step_clip_k']):g}")
    if "step_clip_k_norm" in diff:
        title_bits.append(f"k_norm={float(diff['step_clip_k_norm']):g}")

    fig.update_layout(
        title=f"Futures from cycle {h_cycle} — " + " · ".join(title_bits),
        xaxis_title="PC1",
        yaxis_title="PC2",
        margin=dict(l=10, r=10, t=50, b=10),
        legend=dict(orientation="h", y=1.02),
    )
    return fig

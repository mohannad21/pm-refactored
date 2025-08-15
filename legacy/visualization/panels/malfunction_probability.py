# src/visualization/panels/malfunction_probability.py
from __future__ import annotations
import numpy as np
import plotly.graph_objects as go

from src.visualization import shared
from .common import load_boundary_model, z_for_cycle, project_xy, load_cfg
from .common import get_paths_and_xy  # add at top with other imports

from src.generators.diffusion.sample import generate_paths_for_engine as _sample_paths_latent

_SERIES_NAME = "m(h)"

def _extract_m_history(prev_fig, current_engine_file: str):
    """
    Return (xs, ys) for the existing m(h) series if the previous figure belongs
    to the same engine; otherwise return empty lists.
    """
    if not prev_fig:
        return [], []

    try:
        # guard: stick to the same engine
        prev_meta = prev_fig.get("layout", {}).get("meta", {}) if isinstance(prev_fig, dict) else (prev_fig.layout.meta or {})
        prev_engine = prev_meta.get("engine_file") if isinstance(prev_meta, dict) else None
        if prev_engine and prev_engine != current_engine_file:
            return [], []
    except Exception:
        return [], []

    try:
        data = prev_fig.get("data", []) if isinstance(prev_fig, dict) else list(prev_fig.data)
        for tr in data:
            t = tr if isinstance(tr, dict) else tr.to_plotly_json()
            if str(t.get("name", "")) == _SERIES_NAME:
                xs = list(t.get("x", []) or [])
                ys = list(t.get("y", []) or [])
                return xs, ys
    except Exception:
        pass
    return [], []


def _extract_previous_prob_lines(prev_fig, current_engine_file: str):
    """
    Pull previous probability traces from the existing figure, but only if they
    belong to the same engine. Returned traces are restyled to be thinner and
    semi-transparent so the newest one can stand out.
    """
    if not prev_fig:
        return []

    # Guard: only keep history for the same engine
    try:
        prev_meta = prev_fig.get("layout", {}).get("meta", {}) if isinstance(prev_fig, dict) else (prev_fig.layout.meta or {})
        prev_engine = prev_meta.get("engine_file") if isinstance(prev_meta, dict) else None
        if prev_engine and prev_engine != current_engine_file:
            return []
    except Exception:
        # If anything looks off, don't carry over history
        return []

    traces = []
    try:
        data = prev_fig.get("data", []) if isinstance(prev_fig, dict) else list(prev_fig.data)
        for tr in data:
            # Normalize to dict
            t = tr if isinstance(tr, dict) else tr.to_plotly_json()
            name = t.get("name")
            if not isinstance(name, str):
                continue
            if name.startswith("P(malfunction"):
                # Restyle older probability lines: thinner & translucent red
                traces.append(
                    go.Scatter(
                        x=t.get("x", []),
                        y=t.get("y", []),
                        mode="lines",
                        name=name + " (prev)",
                        line=dict(width=2, color="rgba(220,0,0,0.45)"),
                        legendgroup="probabilities",
                        showlegend=False,  # avoid legend clutter
                        hovertemplate="cycle=%{x}<br>P_any=%{y:.2f}<extra></extra>",
                    )
                )
    except Exception:
        pass
    return traces


def build(
    engine_file: str,
    h_cycle: int | None,
    sensors: list[str] | None,
    q_paths: int | None = None,
    v_horizon: int | None = None,
    eta: float | None = None,
    step_k: float | None = None,
    step_k_norm: float | None = None,
    boundary_k: float | None = None,
    prev_fig=None,
    **_,
):
    fig = go.Figure()
    p_any = p_end = None

    # ---- normalized sensors up to h (unchanged) ----
    ts = shared.read_normalized_engine(engine_file) if engine_file else None
    sensors = (sensors or [])
    sensors = [s for s in sensors if (ts is not None and not ts.empty and s in ts.columns)]
    if ts is not None and not ts.empty and sensors:
        ts = ts.sort_values("cycle").reset_index(drop=True)
        mins = {s: float(ts[s].min()) for s in sensors}
        maxs = {s: float(ts[s].max()) for s in sensors}
        denom = {s: (maxs[s] - mins[s]) or 1.0 for s in sensors}
        sub = ts if h_cycle is None else ts[ts["cycle"] <= int(h_cycle)]
        for s in sensors:
            y = (sub[s] - mins[s]) / denom[s]
            fig.add_trace(go.Scatter(
                x=sub["cycle"], y=y, mode="lines+markers", name=s,
                marker=dict(size=4), line=dict(width=1.8),
                hovertemplate="cycle=%{x}<br>"+s+" (norm)=%{y:.3f}<extra></extra>",
            ))
        if h_cycle is not None:
            fig.add_vline(x=int(h_cycle), line_width=2, line_dash="dash", line_color="gold")

    # ---- sampler config (SHALLOW COPIES ONLY) ----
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

    # ---- probabilities from sampled futures ----
    if engine_file and h_cycle is not None:
        zc, li, _ = z_for_cycle(engine_file, h_cycle)
        if zc is not None:
            q = int(samp.get("n_paths", 5))
            v = int(diff.get("horizon", 5))
            eta_used = float(samp.get("eta", 0.0))

            paths, xy, q, v = get_paths_and_xy(
                engine_file, int(h_cycle), q_paths, v_horizon, eta, step_k, step_k_norm
            )

            bm = None
            if xy is not None and q > 0 and v > 0:
                bm = load_boundary_model()

            if bm is not None and xy is not None and xy.size:
                c = np.asarray(bm["center"], dtype=float).reshape(1, 1, 2)
                r = float(bm["radius"])
                k_bound = float(boundary_k) if boundary_k is not None else 1.0
                r_eff = r * k_bound

                d = np.sqrt(np.sum((xy - c) ** 2, axis=2))   # [q, v]
                outside_step = d > r_eff
                p_end = float(outside_step[:, -1].mean())
                p_any = float(outside_step.any(axis=1).mean())

                # ---- m(h) time series (use p_end as m) ----
                m = max(p_end, 0.0)
                hx, hy = _extract_m_history(prev_fig, engine_file)

                # also re-plot previous probability lines (faded) for context
                for tr in _extract_previous_prob_lines(prev_fig, engine_file):
                    fig.add_trace(tr)

                h_now = int(h_cycle)
                # reset series if we looped back to the start of the engine timeline
                if hx and h_now < int(hx[-1]):
                    hx, hy = [], []

                if not hx or h_now != int(hx[-1]):
                    hx.append(h_now)
                    hy.append(m)
                else:
                    hy[-1] = m  # overwrite current step

                fig.add_trace(go.Scattergl(
                    x=hx, y=hy,
                    mode="lines+markers",
                    name=_SERIES_NAME,
                    line=dict(width=4, color="crimson"),
                    marker=dict(size=8, color="crimson"),
                    hovertemplate="cycle=%{x}<br>m=%{y:.2f}<extra></extra>",
                    legendgroup="probabilities",
                    showlegend=True,
                ))

                # Annotation at the latest point
                fig.add_trace(go.Scatter(
                    x=[h_now], y=[m],
                    mode="markers+text",
                    text=[f"m={m:.2f}"],
                    textposition="top center",
                    marker=dict(size=10, symbol="diamond", color="crimson"),
                    showlegend=False,
                    hoverinfo="skip",
                ))

                # Visual guides for the current forecasting window [h, h+V]
                fig.add_vline(x=h_now, line_width=2, line_dash="dash", line_color="gold")
                fig.add_vrect(x0=h_now, x1=h_now + v, fillcolor="rgba(220,0,0,0.06)", line_width=0, layer="below")

    # ---- layout ----
    fig.update_layout(
        title="Normalized sensors (0–1) + probability of malfunction (red)",
        xaxis_title="Cycle", yaxis_title="Value (0–1)",
        hovermode="x",
        margin=dict(l=10, r=10, t=50, b=10),
        legend=dict(orientation="h", y=1.02),
        yaxis=dict(range=[0, 1], zeroline=True, zerolinewidth=2, constrain="domain"),
        # Tag engine in meta so we can reset history on engine change
        meta={"engine_file": engine_file},
    )
    if p_any is None and p_end is None:
        fig.add_annotation(
            xref="paper", yref="paper", x=0.99, y=0.02, xanchor="right",
            text="No boundary available — showing sensors only",
            showarrow=False, font=dict(size=12, color="crimson")
        )
    return fig


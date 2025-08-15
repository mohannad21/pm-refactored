# src/visualization/tab_trajectories.py
from __future__ import annotations

import numpy as np
from dash import dcc, html, Input, Output, State, ctx

from src.visualization import shared
from src.utils import read_yaml

# Panels
from src.visualization.panels.trajectory_past import build as build_traj_past
from src.visualization.panels.original import build as build_original
from src.visualization.panels.trajectory_future import build as build_traj_future
from src.visualization.panels.malfunction_probability import build as build_malprob
from src.visualization.panels.common import engine_focus


def _read_eta_default(default: float = 0.10) -> float:
    try:
        cfg = read_yaml("configs/turbofan.yaml") or {}
        return float(((cfg.get("diffusion") or {}).get("sampling") or {}).get("eta", default))
    except Exception:
        return default

def _read_clip_defaults(k_default: float = 2.0, kn_default: float = 1.25):
    try:
        cfg = read_yaml("configs/turbofan.yaml") or {}
        d = (cfg.get("diffusion") or {})
        return float(d.get("step_clip_k", k_default)), float(d.get("step_clip_k_norm", kn_default))
    except Exception:
        return k_default, kn_default


def _read_lookback(default: int = 32) -> int:
    try:
        cfg = read_yaml("configs/turbofan.yaml")
        return int((cfg.get("windowing") or {}).get("look_back", default))
    except Exception:
        return default

_LOOK_BACK = _read_lookback()
_DEFAULT_ETA = _read_eta_default()
_DEFAULT_STEP_K, _DEFAULT_STEP_K_NORM = _read_clip_defaults()

layout = dcc.Tab(
    label="Trajectories",
    value="tab-trajectories",
    children=[
        # Controls
        html.Div([
            html.Div([
                html.Label("Engine"),
                dcc.Dropdown(id="traj-engine", clearable=False, style={"width": "280px"}),
            ], style={"display": "inline-block", "paddingRight": "12px"}),

            html.Div([
                html.Label("Sensors (original)"),
                dcc.Dropdown(id="traj-sensors", multi=True, clearable=False, style={"width": "380px"}),
            ], style={"display": "inline-block", "paddingRight": "12px"}),

            html.Div([
                html.Label("Q paths"),
                dcc.Input(id="traj-q", type="number", min=1, max=300, value=5, step=1, style={"width": "80px"}),
            ], style={"display": "inline-block", "paddingRight": "12px"}),

            html.Div([
                html.Label("V horizon"),
                dcc.Input(id="traj-v", type="number", min=1, max=200, value=5, step=1, style={"width": "90px"}),
            ], style={"display": "inline-block", "paddingRight": "12px"}),

            html.Div([
                html.Label("Eta"),
                dcc.Input(id="traj-eta", type="number", min=0, max=1, step=0.01,
                        value=float(_DEFAULT_ETA), style={"width": "90px"}),
            ], style={"display": "inline-block", "paddingRight": "12px"}),

            html.Div([
                html.Label("Step clip k"),
                dcc.Input(id="traj-step-k", type="number", min=0, max=10, step=0.05,
                        value=float(_DEFAULT_STEP_K), style={"width": "110px"}),
            ], style={"display": "inline-block", "paddingRight": "12px"}),

            html.Div([
                html.Label("Step clip k‖Δz‖"),
                dcc.Input(id="traj-step-k-norm", type="number", min=0, max=10, step=0.05,
                        value=float(_DEFAULT_STEP_K_NORM), style={"width": "130px"}),
            ], style={"display": "inline-block", "paddingRight": "12px"}),

            html.Div([
                html.Label("Boundary scale k"),
                dcc.Input(id="traj-boundary-k", type="number", min=0.1, max=5, step=0.05,
                        value=1.0, style={"width": "130px"}),
            ], style={"display": "inline-block", "paddingRight": "12px"}),

            html.Button("Play", id="traj-play", n_clicks=0, style={"marginRight": "6px"}),
            html.Button("Pause", id="traj-pause", n_clicks=0),
        ], style={"marginBottom": 8}),

        # Slider + hidden timer
        html.Div([
            dcc.Slider(id="traj-slider", min=0, max=10, step=1, value=0, updatemode="drag",
                       tooltip={"always_visible": False}),
            dcc.Interval(id="traj-interval", interval=250, n_intervals=0, disabled=True),
            dcc.Store(id="traj-current-cycle"),
            dcc.Store(id="traj-rendering", data=False),   # <-- ADD THIS LINE
        ], style={"marginBottom": 8}),

        # 2x2 grid
        html.Div([
            html.Div([
                dcc.Graph(id="traj-latent-full", style={"height": "42vh"}),        # upper-left
                dcc.Graph(id="traj-original-up-to-h", style={"height": "42vh"}),   # bottom-left
            ], style={"width": "50%", "display": "inline-block", "verticalAlign": "top"}),

            html.Div([
                dcc.Graph(id="traj-latent-zoom-futures", style={"height": "42vh"}),  # upper-right
                dcc.Graph(id="traj-decoded-one", style={"height": "42vh"}),           # bottom-right
            ], style={"width": "50%", "display": "inline-block", "verticalAlign": "top"}),
        ])
    ],
)

def register_callbacks(app):
    # Populate engine options
    @app.callback(
        Output("traj-engine", "options"),
        Output("traj-engine", "value"),
        Input("tabs", "value"),
        prevent_initial_call=False,
    )
    def _init_engines(_tab):
        engines = shared.engine_file_options()
        opts = [{"label": e, "value": e} for e in engines]
        return opts, (engines[0] if engines else None)

    # Populate sensors for selected engine (from normalized file)
    @app.callback(
        Output("traj-sensors", "options"),
        Output("traj-sensors", "value"),
        Input("traj-engine", "value"),
    )
    def _init_sensors(engine_file):
        df = shared.read_normalized_engine(engine_file)
        if df.empty:
            return [], []
        cols = [c for c in df.columns if c not in ("engine_id","cycle","label","engine_kind","time_in_cycles","rul_at_last")]
        ordered = [c for c in cols if c.startswith("s_")] + [c for c in cols if c.startswith("st_")] + [c for c in cols if not (c.startswith("s_") or c.startswith("st_"))]
        opts = [{"label": c, "value": c} for c in ordered]
        return opts, ordered[:3]

    # Initialize slider range per engine
    @app.callback(
        Output("traj-slider", "min"),
        Output("traj-slider", "max"),
        Output("traj-slider", "marks"),
        Input("traj-engine", "value"),
    )
    def _init_slider(engine_file):
        f = engine_focus(engine_file)
        if f.empty:
            return 0, 0, {}
        cyc = f["cycle_origin"].to_numpy()
        marks = {
            int(cyc[0]): {"label": str(int(cyc[0]))},
            int(cyc[-1]): {"label": str(int(cyc[-1]))},
        }
        return int(cyc[0]), int(cyc[-1]), marks

    # Play/Pause controls
    @app.callback(
        Output("traj-interval", "disabled"),
        Input("traj-play", "n_clicks"),
        Input("traj-pause", "n_clicks"),
        State("traj-interval", "disabled"),
        prevent_initial_call=False,
    )
    def _toggle_timer(n_play, n_pause, disabled):
        trig = ctx.triggered_id
        if trig == "traj-play":
            return False
        if trig == "traj-pause":
            return True
        return True

    # Controller: the ONLY writer to traj-slider.value
    @app.callback(
        Output("traj-slider", "value"),
        Input("traj-interval", "n_intervals"),
        Input("traj-engine", "value"),
        State("traj-slider", "value"),
        State("traj-slider", "min"),
        State("traj-slider", "max"),
        State("traj-rendering", "data"),   # <-- NEW: gate on busy flag
        prevent_initial_call=True,
    )
    def _control_slider(_n, engine_file, val, vmin, vmax, is_rendering):
        # Don't advance if the previous frame hasn't finished rendering
        if is_rendering:
            return val

        f = engine_focus(engine_file)
        if f is None or f.empty:
            return val

        cyc = np.sort(f["cycle_origin"].to_numpy())
        if cyc.size == 0:
            return val

        trig = ctx.triggered_id

        # On engine change or empty value -> start at first available cycle
        if trig == "traj-engine" or val is None:
            return int(cyc[0])

        if trig == "traj-interval":
            # advance to the next actual cycle in focus_df
            i = np.searchsorted(cyc, val, side="right")
            return int(cyc[0] if i >= len(cyc) else cyc[i])

        return int(val)


    @app.callback(
        Output("traj-current-cycle", "data"),
        Input("traj-slider", "value"),
        State("traj-engine", "value"),
    )
    def _snap_cycle(val, engine_file):
        f = engine_focus(engine_file)
        if f.empty:
            return None
        cyc = np.sort(f["cycle_origin"].to_numpy())
        m = shared.nearest_cycle_origin(cyc, val)
        return int(m) if m is not None else None

    @app.callback(
        Output("traj-rendering", "data", allow_duplicate=True),
        Input("traj-slider", "value"),
        prevent_initial_call=True,
    )
    def _mark_rendering(_):
        return True


    # One callback renders all four plots, then marks rendering=False
    @app.callback(
        Output("traj-latent-full", "figure"),
        Output("traj-original-up-to-h", "figure"),
        Output("traj-latent-zoom-futures", "figure"),
        Output("traj-decoded-one", "figure"),
        Output("traj-rendering", "data"),  # <- clear busy when done
        Input("traj-current-cycle", "data"),
        State("traj-engine", "value"),
        State("traj-sensors", "value"),
        State("traj-q", "value"),
        State("traj-v", "value"),
        State("traj-eta", "value"),
        State("traj-step-k", "value"),
        State("traj-step-k-norm", "value"),
        State("traj-boundary-k", "value"),
        State("traj-decoded-one", "figure"),  # keep history for the red prob line
        prevent_initial_call=False,
    )
    def _render_all(h_cycle, engine_file, sensors, q_paths, v_horizon,
                    eta, step_k, step_k_norm, boundary_k, prev_decoded_fig):

        # Left column
        fig_left_top  = build_traj_past(engine_file, h_cycle)
        fig_left_bot  = build_original(engine_file, h_cycle, sensors, _LOOK_BACK)

        # Sanitize numeric knobs (same logic as before)
        def _f(x, lo, hi, dflt):
            try:
                v = float(x); return min(max(v, lo), hi)
            except Exception:
                return dflt
        eta      = _f(eta,        0.0,  1.0,  _DEFAULT_ETA)
        step_k   = _f(step_k,     0.0, 10.0,  _DEFAULT_STEP_K)
        step_kn  = _f(step_k_norm,0.0, 10.0,  _DEFAULT_STEP_K_NORM)
        bound_k  = _f(boundary_k, 0.1,  5.0,  1.0)

        # Right column
        fig_right_top = build_traj_future(
            engine_file, h_cycle, q_paths, v_horizon,
            eta=eta, step_k=step_k, step_k_norm=step_kn, boundary_k=bound_k
        )

        fig_right_bot = build_malprob(
            engine_file, h_cycle, sensors,
            q_paths, v_horizon, eta=eta,
            step_k=step_k, step_k_norm=step_kn,
            boundary_k=bound_k, prev_fig=prev_decoded_fig
        )

        # All done — allow the controller to advance on the next tick
        return fig_left_top, fig_left_bot, fig_right_top, fig_right_bot, False

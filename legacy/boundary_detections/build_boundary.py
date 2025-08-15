import argparse, os
import pandas as pd
from src.utils import read_yaml, get_logger
from .svdd2d import run_build

log = get_logger("boundary")

def run(cfg: dict):
    vae_outs = ((cfg.get("vae") or {}).get("outputs") or {})
    dash_dir = vae_outs.get("dash_dir", "outputs/dash_data")
    model_dir = (cfg.get("paths") or {}).get("boundary_models", "outputs/risk")

    bg_path   = os.path.join(dash_dir, "emb_background.parquet")
    ring_path = os.path.join(dash_dir, "boundary_ring.parquet")
    model_json = os.path.join(model_dir, "boundary_conformal.json")

    if not os.path.exists(bg_path):
        log.warning(f"Background embedding not found: {bg_path}. "
                    f"Run the latent step first: --steps latent")
        return

    # Quick sanity log
    try:
        n_bg = len(pd.read_parquet(bg_path))
        log.info(f"Loaded background: {bg_path} (rows={n_bg})")
    except Exception as e:
        log.warning(f"Failed to read {bg_path}: {e}")
        return

    bcfg = (cfg.get("boundary") or {})
    alpha = float(bcfg.get("alpha", 0.05))
    cal_fraction = float(bcfg.get("cal_fraction", 0.2))
    seed = int(bcfg.get("seed", 42))

    run_build(bg_path, model_json, ring_path, alpha=alpha, cal_fraction=cal_fraction, seed=seed)
    log.info(f"Boundary saved: {model_json}")
    log.info(f"Ring saved: {ring_path}")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="projects/TURBOFAN/config.yaml")
    args = ap.parse_args()
    run(read_yaml(args.config))

if __name__ == "__main__":
    main()


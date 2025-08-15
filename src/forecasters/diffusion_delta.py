from src.core.registry import register_forecaster
@register_forecaster("diffusion_delta")
class DiffusionDelta:
    def __init__(self, cfg): self.cfg = cfg
    def fit(self, windows_dir: str, out_dir: str):
        from legacy.generators.diffusion.trainer import train
        train(config=self.cfg.model_dump(), windows_dir=windows_dir, out_dir=out_dir)
    def sample(self, windows_dir: str, out_dir: str):
        from legacy.generators.diffusion.sample import generate_paths_for_engine
        generate_paths_for_engine(config=self.cfg.model_dump(), windows_dir=windows_dir, out_dir=out_dir)

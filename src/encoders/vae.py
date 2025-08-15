from src.core.registry import register_encoder
from src.core.logging import get_logger
log = get_logger("VAE")

@register_encoder("vae")
class VAEEncoder:
    def __init__(self, cfg): self.cfg = cfg
    def fit(self, windows_dir: str, out_dir: str):
        from legacy.trainers.vae_trainer import train
        train(config=self.cfg.model_dump(), windows_dir=windows_dir, out_dir=out_dir)
    def encode(self, windows_dir: str, out_dir: str):
        from legacy.latent.encode_to_latent import run as encode_latent
        encode_latent(config=self.cfg.model_dump(), windows_dir=windows_dir, out_dir=out_dir)

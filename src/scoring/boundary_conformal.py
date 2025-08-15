from src.core.registry import register_scorer
@register_scorer("boundary_conformal")
class BoundaryConformal:
    def __init__(self, cfg): self.cfg = cfg
    def fit(self, emb_path: str, model_dir: str):
        from legacy.boundary_detections.build_boundary import build_boundary
        build_boundary(emb_path, model_dir, config=self.cfg)

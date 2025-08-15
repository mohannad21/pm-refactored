from src.core.stages import Stage
from src.core.logging import get_logger
log = get_logger("NormalizeStage")

class NormalizeStage(Stage):
    def run(self) -> None:
        from legacy.data_preprocessing.normalize import normalize_all
        processed = str(self.store.p("processed"))
        normalized = str(self.store.p("normalized"))
        normalize_all(processed, normalized, config=self.cfg.model_dump())
        log.info("Normalization completed.")

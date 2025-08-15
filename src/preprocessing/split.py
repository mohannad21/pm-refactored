from src.core.stages import Stage
from src.core.logging import get_logger
log = get_logger("SplitStage")

class SplitStage(Stage):
    def run(self) -> None:
        from legacy.data_preprocessing.process import split_train_test
        parsed = str(self.store.p("parsed"))
        processed = str(self.store.p("processed"))
        split_train_test(parsed, processed, train_ratio=0.8, seed=42, config=self.cfg.model_dump())
        log.info("Split completed.")

from src.core.stages import Stage
from src.core.logging import get_logger
log = get_logger("WindowStage")

class WindowStage(Stage):
    def run(self) -> None:
        from legacy.data_preprocessing.split_xy import make_windows
        normalized = str(self.store.p("normalized"))
        windows = str(self.store.p("windows"))
        make_windows(normalized, windows, config=self.cfg.model_dump())
        log.info("Windowing completed.")

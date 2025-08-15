from src.core.stages import Stage
from src.core.logging import get_logger
log = get_logger("ParseStage")

class ParseStage(Stage):
    def run(self) -> None:
        # defer to legacy implementation
        from legacy.data_preprocessing.parse import parse_all
        raw   = str(self.store.p("raw"))
        parsed= str(self.store.p("parsed"))
        cfg   = self.cfg.model_dump()
        parse_all(raw, parsed, cfg)
        log.info("Parsing completed.")

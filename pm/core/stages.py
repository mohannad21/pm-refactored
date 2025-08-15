from __future__ import annotations
from abc import ABC, abstractmethod
from src.core.logging import get_logger
log = get_logger("Stage")

class Stage(ABC):
    def __init__(self, cfg, store): self.cfg, self.store = cfg, store
    @abstractmethod
    def run(self) -> None: ...

def run_stages(stages) -> None:
    for s in stages:
        log.info(f"▶ Running stage: {s.__class__.__name__}")
        s.run()

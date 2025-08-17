import os, shutil, logging, datetime, yaml

def get_logger(name: str) -> logging.Logger:
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger
    logger.setLevel(logging.INFO)
    h = logging.StreamHandler()
    h.setFormatter(logging.Formatter(
        fmt="[%(_ts)s] %(levelname)s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    ))
    # inject a timestamp without messing with default timefmt
    class _Adapter(logging.LoggerAdapter):
        def process(self, msg, kwargs):
            extra = kwargs.get("extra", {})
            extra["_ts"] = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            kwargs["extra"] = extra
            return msg, kwargs
    adapter = _Adapter(logger, {})
    logger.addHandler(h)
    return adapter  # behaves like a logger

def clear_and_create_dir(path: str):
    shutil.rmtree(path, ignore_errors=True)
    os.makedirs(path, exist_ok=True)

def read_yaml(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}

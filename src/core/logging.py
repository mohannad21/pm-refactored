import logging, datetime

def get_logger(name: str) -> logging.Logger:
    logger = logging.getLogger(name)
    if logger.handlers:  # already configured
        return logger
    logger.setLevel(logging.INFO)
    h = logging.StreamHandler()
    fmt = "[%(asctime)s] %(levelname)s | %(name)s | %(message)s"
    h.setFormatter(logging.Formatter(fmt=fmt, datefmt="%Y-%m-%d %H:%M:%S"))
    logger.addHandler(h)
    return logger

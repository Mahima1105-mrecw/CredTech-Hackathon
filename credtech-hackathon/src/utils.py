import os
import logging

def get_env(key: str, default: str = "") -> str:
    return os.environ.get(key, default)

def get_logger(name: str):
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    return logging.getLogger(name)

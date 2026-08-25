"""日志配置（loguru）。"""

import sys

from loguru import logger

from .config import LOGS_DIR, ensure_dirs

_CONSOLE_FMT = (
    "<green>{time:YYYY-MM-DD HH:mm:ss}</green> | "
    "<level>{level:<7}</level> | "
    "<cyan>{name}</cyan>:<cyan>{line}</cyan> - {message}"
)
_FILE_FMT = "{time:YYYY-MM-DD HH:mm:ss} | {level:<7} | {name}:{line} - {message}"


def setup_logger(level: str = "INFO", file_name: str = "app.log"):
    """初始化全局 logger：控制台 + 文件输出，返回配置好的 logger。"""
    ensure_dirs()
    logger.remove()
    logger.add(sys.stderr, level=level, format=_CONSOLE_FMT, enqueue=True)
    logger.add(
        LOGS_DIR / file_name,
        level=level,
        rotation="10 MB",
        retention="14 days",
        encoding="utf-8",
        format=_FILE_FMT,
        enqueue=True,
    )
    return logger

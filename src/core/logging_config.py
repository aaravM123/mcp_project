import os
import sys

from loguru import logger


def setup_logging():
    logger.remove()

    logger.add(
        sys.stdout,
        colorize=False,
        serialize=True,
        enqueue=True,
        backtrace=True,
        diagnose=False,
    )

    os.makedirs("logs", exist_ok=True)
    logger.add("logs/app.log", serialize=True, rotation="10 MB")

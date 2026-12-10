"""logging configuration. Implemented in Phase 0."""

import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path


def _project_root() -> Path:
    for parent in Path(__file__).resolve().parents:
        if (parent / "pyproject.toml").is_file():
            return parent
    raise RuntimeError("Project root: pyproject.toml was not found")


def setup_logging(level: str = "INFO", log_dir: str | Path | None = None) -> None:
    numeric_level = getattr(logging, level.upper(), None)
    if not isinstance(numeric_level, int):
        raise ValueError("logging level must be DEBUG, INFO, WARNING, or ERROR")

    directory = Path(log_dir) if log_dir is not None else _project_root() / "logs"
    directory.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger()
    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
    )

    goldsentinel_handlers = [
        handler
        for handler in logger.handlers
        if getattr(handler, "_goldsentinel_handler", False)
    ]
    if goldsentinel_handlers:
        for handler in goldsentinel_handlers:
            handler.setLevel(numeric_level)
        logger.setLevel(numeric_level)
        return

    console = logging.StreamHandler()
    console.setFormatter(formatter)
    console.setLevel(numeric_level)
    console._goldsentinel_handler = True

    file_handler = RotatingFileHandler(
        directory / "goldsentinel.log",
        maxBytes=1024 * 1024,
        backupCount=5,
        encoding="utf-8",
    )
    file_handler.setFormatter(formatter)
    file_handler.setLevel(numeric_level)
    file_handler._goldsentinel_handler = True

    logger.setLevel(numeric_level)
    logger.addHandler(console)
    logger.addHandler(file_handler)

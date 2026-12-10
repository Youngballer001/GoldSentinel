"""Tests for utils/logging_setup.py. Added in Phase 0."""

import logging

from goldsentinel.utils.logging_setup import setup_logging


def cleanup_goldsentinel_handlers():
    logger = logging.getLogger()
    for handler in list(logger.handlers):
        if getattr(handler, "_goldsentinel_handler", False):
            handler.close()
            logger.removeHandler(handler)


def test_handlers_created_file_and_idempotent(tmp_path):
    cleanup_goldsentinel_handlers()
    setup_logging("INFO", tmp_path)
    logger = logging.getLogger()
    gold_handlers = [
        handler
        for handler in logger.handlers
        if getattr(handler, "_goldsentinel_handler", False)
    ]
    assert len(gold_handlers) == 2

    setup_logging("INFO", tmp_path)
    gold_handlers = [
        handler
        for handler in logger.handlers
        if getattr(handler, "_goldsentinel_handler", False)
    ]
    assert len(gold_handlers) == 2

    logging.getLogger("goldsentinel.test").info("test log")
    for handler in gold_handlers:
        handler.flush()
    assert (tmp_path / "goldsentinel.log").is_file()
    cleanup_goldsentinel_handlers()

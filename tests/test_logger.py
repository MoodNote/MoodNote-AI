import logging
import re

import pytest

from src.utils.logger import _resolve_level, get_logger, setup_logger


@pytest.fixture
def logger_name():
    """A logger name of its own, with its handlers closed afterwards (Windows locks open files)."""
    name = "moodnote_test_logger"
    yield name
    logger = logging.getLogger(name)
    for handler in logger.handlers:
        handler.close()
    logger.handlers.clear()


def test_resolve_level_reads_env_var(monkeypatch):
    monkeypatch.setenv("MOODNOTE_LOG_LEVEL", "debug")
    assert _resolve_level(None) == logging.DEBUG


def test_resolve_level_falls_back_to_info_on_unknown_name():
    assert _resolve_level("verbose") == logging.INFO


def test_resolve_level_keeps_int():
    assert _resolve_level(logging.WARNING) == logging.WARNING


def test_setup_logger_console_only(logger_name, tmp_path):
    logger = setup_logger(logger_name, log_dir=str(tmp_path), level="WARNING", log_to_file=False)
    assert logger.level == logging.WARNING
    assert len(logger.handlers) == 1
    assert not any(tmp_path.iterdir())


def test_setup_logger_writes_file(logger_name, tmp_path):
    logger = setup_logger(logger_name, log_dir=str(tmp_path), log_file="run.log", log_to_file=True)
    logger.info("xin chào")
    for handler in logger.handlers:
        handler.flush()
    assert "xin chào" in (tmp_path / "run.log").read_text(encoding="utf-8")


@pytest.mark.parametrize(("env", "files"), [("0", 0), ("1", 1)])
def test_setup_logger_reads_log_to_file_from_env(logger_name, tmp_path, monkeypatch, env, files):
    monkeypatch.setenv("MOODNOTE_LOG_TO_FILE", env)
    setup_logger(logger_name, log_dir=str(tmp_path))
    names = [path.name for path in tmp_path.iterdir()]
    assert len(names) == files
    assert all(re.fullmatch(rf"{logger_name}_\d{{8}}_\d{{6}}\.log", name) for name in names)


def test_setup_logger_twice_does_not_duplicate_handlers(logger_name):
    setup_logger(logger_name, log_to_file=False)
    logger = setup_logger(logger_name, log_to_file=False)
    assert len(logger.handlers) == 1


def test_get_logger_is_child_of_moodnote():
    assert get_logger().name == "moodnote"
    assert get_logger("trainer").name == "moodnote.trainer"

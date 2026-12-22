import logging

import structlog

from multi_doc_chat.logger.custom_logger import CustomLogger


def test_vercel_logger_uses_console_without_creating_log_files(monkeypatch, tmp_path):
    configured = {}
    monkeypatch.setenv("VERCEL", "1")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(logging, "basicConfig", lambda **kwargs: configured.update(kwargs))
    monkeypatch.setattr(structlog, "configure", lambda **kwargs: None)
    monkeypatch.setattr(structlog, "get_logger", lambda name: name)

    logger = CustomLogger().get_logger("test")

    assert logger == "test"
    assert len(configured["handlers"]) == 1
    assert not isinstance(configured["handlers"][0], logging.FileHandler)
    assert not (tmp_path / "logs").exists()

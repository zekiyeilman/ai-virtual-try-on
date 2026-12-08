"""Testler gerçek veriye dokunmaz: KABIN360_DATA / KABIN360_LOCK geçici klasöre yönlendirilir."""
import importlib
import os
import shutil
from pathlib import Path

import pytest

REAL = Path(__file__).resolve().parents[2] / "out" / "web_data"


@pytest.fixture()
def env(tmp_path, monkeypatch):
    monkeypatch.setenv("KABIN360_DATA", str(tmp_path / "data"))
    monkeypatch.setenv("KABIN360_LOCK", str(tmp_path / "goruntu.lock"))
    monkeypatch.setenv("KABIN360_FAKE_TRYON", "1")
    monkeypatch.setenv("KABIN360_BACKGROUND", "0")
    monkeypatch.setenv("KABIN360_FAKE_DELAY", "0")
    from web.backend import config, store
    importlib.reload(config)
    store.reset_store_for_tests()
    yield tmp_path
    store.reset_store_for_tests()
    importlib.reload(config)

import os

import pytest


@pytest.fixture(autouse=True)
def _lightweight_app_env(monkeypatch):
    """Avoid DB init during unit-style tests unless integration marker sets SKIP_DB_INIT=0."""
    if os.getenv("FORCE_DB_INIT") == "1":
        return
    monkeypatch.setenv("SKIP_DB_INIT", "1")


@pytest.fixture
def client():
    from fastapi.testclient import TestClient

    from src.main import app

    with TestClient(app) as c:
        yield c

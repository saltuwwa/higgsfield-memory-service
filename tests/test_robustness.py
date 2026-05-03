"""Malformed input should return 4xx, not crash."""

import pytest


def test_health_ok(client):
    r = client.get("/health")
    assert r.status_code == 200


def test_turns_invalid_json(client):
    r = client.post("/turns", content=b"{not-json", headers={"Content-Type": "application/json"})
    assert r.status_code == 422


def test_turns_missing_fields(client):
    r = client.post("/turns", json={"session_id": "x"})
    assert r.status_code == 422


@pytest.mark.parametrize(
    "payload",
    [
        {"x": "y"},
        {"session_id": "", "messages": []},
    ],
)
def test_recall_validation(client, payload):
    r = client.post("/recall", json=payload)
    assert r.status_code == 422

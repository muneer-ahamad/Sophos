
import pytest

from fastapi.testclient import TestClient
from src.api.main import app


@pytest.fixture(scope="module")
def client():

    with TestClient(app) as test_client:
        yield test_client


def test_health(client):

    response = client.get("/api/health")

    assert response.status_code == 200
    assert response.json()["status"] == "healthy"
    assert response.json()["passages"] > 0


def test_greeting(client):

    response = client.post(
        "/api/chat",
        json={"message": "Hello"}
    )

    assert response.status_code == 200

    data = response.json()

    assert data["intent"] == "greeting"
    assert "Sophos" in data["answer"]
    assert data["session_id"]


def test_knowledge(client):

    response = client.post(
        "/api/chat",
        json={"message": "Who is Zeus?"}
    )

    assert response.status_code == 200
    assert response.json()["sources"]


def test_empty_message(client):

    response = client.post(
        "/api/chat",
        json={"message": ""}
    )

    assert response.status_code == 422


def test_whitespace_message(client):

    response = client.post(
        "/api/chat",
        json={"message": "   "}
    )

    assert response.status_code == 400


def test_session_isolation(client):

    first = client.post(
        "/api/sessions"
    ).json()["session_id"]

    second = client.post(
        "/api/sessions"
    ).json()["session_id"]

    assert first != second

    knowledge = client.post(
        "/api/chat",
        json={
            "session_id": first,
            "message": "Who is Zeus?"
        }
    )

    assert knowledge.json()["sources"]

    followup = client.post(
        "/api/chat",
        json={
            "session_id": second,
            "message": "Who wrote this work?"
        }
    )

    assert followup.status_code == 200
    assert followup.json()["sources"] == []


def test_delete_session(client):

    session_id = client.post(
        "/api/sessions"
    ).json()["session_id"]

    response = client.delete(
        f"/api/sessions/{session_id}"
    )

    assert response.status_code == 200

    response = client.post(
        "/api/chat",
        json={
            "session_id": session_id,
            "message": "Hello"
        }
    )

    assert response.status_code == 404


def test_stats(client):

    response = client.get("/api/stats")

    assert response.status_code == 200
    assert response.json()["indexed_passages"] > 0

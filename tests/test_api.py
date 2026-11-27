import pytest
from fastapi.testclient import TestClient

from spam_filter_game import create_app

from .conftest import HAM, SPAM


@pytest.fixture(scope="module")
def client(toy_filter):
    return TestClient(create_app(model=toy_filter))


def test_health_is_ok(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_classify_returns_label_and_probability(client):
    spam = client.post("/classify", json={"message": SPAM[0]})
    ham = client.post("/classify", json={"message": HAM[0]})
    assert spam.status_code == 200 and ham.status_code == 200
    assert spam.json()["label"] == "spam" and spam.json()["spam_probability"] > 0.5
    assert ham.json()["label"] == "ham" and ham.json()["spam_probability"] <= 0.5


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"message": "   "},
        {"message": 12345},
        {"text": "wrong field"},
    ],
)
def test_malformed_input_returns_422(client, payload):
    assert client.post("/classify", json=payload).status_code == 422


def test_invalid_json_returns_422(client):
    response = client.post(
        "/classify", content=b"{not json", headers={"content-type": "application/json"}
    )
    assert response.status_code == 422


from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)


def test_home():
    response = client.get("/")
    assert response.status_code == 200
    assert response.json() == {
        "message": "Ticket Router API is running!"
    }


def test_predict_ticket(monkeypatch):
    def fake_predict(text):
        return {
            "category": "Billing and Payments",
            "confidence": 0.90
        }

    monkeypatch.setattr("app.main.predict_ticket", fake_predict)

    response = client.post(
        "/predict",
        json={"text": "I was charged twice"}
    )

    assert response.status_code == 200
    assert response.json()["category"] == "Billing and Payments"


def test_empty_ticket():
    response = client.post(
        "/predict",
        json={"text": "   "}
    )

    assert response.status_code == 400

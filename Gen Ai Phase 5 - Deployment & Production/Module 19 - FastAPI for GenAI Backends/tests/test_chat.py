
from fastapi.testclient import TestClient

# Import aplikasi FastAPI
# Pastikan app_19_6.py memiliki objek: app = FastAPI()
from app_19_6 import app

# Membuat test client
client = TestClient(app)


# Test 1: Health Check
def test_health():
    response = client.get("/v1/health")

    assert response.status_code == 200
    assert response.json()["status"] in ("ok", "degraded")


# Test 2: Chat tanpa API Key
def test_chat_missing_auth():
    response = client.post(
        "/v1/chat",
        json={
            "messages": [
                {
                    "role": "user",
                    "content": "hi"
                }
            ]
        }
    )

    assert response.status_code in (401, 403)


# Test 3: Chat menggunakan model tidak valid
def test_chat_invalid_model():
    response = client.post(
        "/v1/chat",
        headers={
            "X-API-Key": "dev-key-123"
        },
        json={
            "messages": [
                {
                    "role": "user",
                    "content": "hi"
                }
            ],
            "model": "gpt-9000"
        }
    )

    assert response.status_code == 422

# 19.9 Running and Testing (FastAPI TestClient)
import importlib.util
from pathlib import Path
from fastapi.testclient import TestClient
from pydantic import ValidationError

_DIR = Path(__file__).resolve().parent


def _load_module(filename: str):
    spec = importlib.util.spec_from_file_location(filename, _DIR / filename)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load {filename}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


core_mod = _load_module("19.3 Core Application.py")
chat_mod = _load_module("19.5 Chat Endpoint with Streaming.py")
models_mod = _load_module("19.4 Request and Response Models.py")

app = core_mod.app
app.include_router(chat_mod.router, prefix="/v1", tags=["chat"])


def run_tests() -> None:
    with TestClient(app) as client:
        resp_health = client.get("/health")
        assert resp_health.status_code == 200
        assert resp_health.json()["status"] in ("ok", "degraded")

        resp_no_auth = client.post(
            "/v1/chat", json={"messages": [{"role": "user", "content": "hi"}]}
        )
        assert resp_no_auth.status_code in (401, 403)

        # Validate Pydantic model rejection
        try:
            models_mod.ChatRequest(
                messages=[models_mod.Message(role="user", content="hi")],
                model="gpt-9000",
            )
        except ValidationError:
            pass
        else:
            raise AssertionError("Expected ValidationError for gpt-9000")

    print("Module 19 TestClient checks passed.")


if __name__ == "__main__":
    run_tests()

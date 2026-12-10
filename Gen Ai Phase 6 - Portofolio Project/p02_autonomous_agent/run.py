"""Launcher untuk menjalankan Backend (FastAPI) & Frontend (Streamlit) P02 Autonomous AI Agent."""
import os
import subprocess
import sys
import time
from pathlib import Path
import requests

PROJECT_DIR = Path(__file__).resolve().parent
BACKEND_PORT = int(os.environ.get("PORT", "8001"))
FRONTEND_PORT = int(os.environ.get("STREAMLIT_PORT", "8502"))
BACKEND_URL = f"http://127.0.0.1:{BACKEND_PORT}"


def wait_for_health(url: str, timeout: int = 30) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            r = requests.get(f"{url}/health", timeout=2)
            if r.status_code == 200:
                return True
        except Exception:
            pass
        time.sleep(0.5)
    return False


def main() -> int:
    env = os.environ.copy()
    env["PORT"] = str(BACKEND_PORT)
    env["AGENT_BACKEND_URL"] = BACKEND_URL

    print(f"Menjalankan Backend P02 di {BACKEND_URL} ...")
    backend_proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "backend.main:app", "--host", "127.0.0.1", "--port", str(BACKEND_PORT)],
        cwd=str(PROJECT_DIR),
        env=env,
    )

    try:
        if not wait_for_health(BACKEND_URL, timeout=30):
            print("Backend gagal merespons /health dalam 30 detik.")
            return 1

        print(f"Backend siap! Menjalankan Frontend P02 di http://localhost:{FRONTEND_PORT} ...")
        return subprocess.call(
            [
                sys.executable,
                "-m",
                "streamlit",
                "run",
                str(PROJECT_DIR / "frontend" / "app.py"),
                "--server.port",
                str(FRONTEND_PORT),
            ],
            cwd=str(PROJECT_DIR),
            env=env,
        )
    except KeyboardInterrupt:
        return 0
    finally:
        if backend_proc.poll() is None:
            backend_proc.terminate()
            try:
                backend_proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                backend_proc.kill()


if __name__ == "__main__":
    raise SystemExit(main())

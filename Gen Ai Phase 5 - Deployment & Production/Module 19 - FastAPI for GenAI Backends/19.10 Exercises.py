"""Module 19 FastAPI exercises (offline TestClient smoke test)."""

import json
import sqlite3
import tempfile
import time
from pathlib import Path
from typing import Generator

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from fastapi.testclient import TestClient
from pydantic import BaseModel, Field

from prometheus_fastapi_instrumentator import Instrumentator
from prometheus_client import Counter


# ==========================================
# EXERCISE 1: EMBEDDING ENDPOINT
# ==========================================

class EmbedRequest(BaseModel):
    texts: list[str] = Field(
        ...,
        min_length=1,
        max_length=100
    )


# ==========================================
# EXERCISE 2: SQLITE CONVERSATION STORE
# ==========================================

class ConversationStore:

    def __init__(self, db_path: str):
        self.db_path = db_path

        self._conn = sqlite3.connect(
            db_path,
            check_same_thread=False
        )

        self._conn.execute("""
            CREATE TABLE IF NOT EXISTS session_messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT,
                role TEXT,
                content TEXT,
                ts REAL
            )
        """)

        self._conn.commit()

    def add(self, session_id: str, role: str, content: str):

        self._conn.execute(
            """
            INSERT INTO session_messages
            (session_id, role, content, ts)
            VALUES (?, ?, ?, ?)
            """,
            (session_id, role, content, time.time())
        )

        self._conn.commit()

    def get(self, session_id: str) -> list[dict]:

        rows = self._conn.execute(
            """
            SELECT role, content
            FROM session_messages
            WHERE session_id = ?
            ORDER BY id ASC
            """,
            (session_id,)
        ).fetchall()

        return [
            {
                "role": row[0],
                "content": row[1]
            }
            for row in rows
        ]

    def close(self):
        self._conn.close()


# ==========================================
# EXERCISE 3: PROMETHEUS METRICS
# ==========================================

llm_tokens_total = Counter(
    "llm_tokens_total",
    "Total number of LLM tokens processed"
)


# ==========================================
# REQUEST MODELS
# ==========================================

class ChatRequest(BaseModel):
    session_id: str
    message: str


# ==========================================
# CREATE FASTAPI APPLICATION
# ==========================================

def create_exercise_app(db_path: str):

    app = FastAPI(
        title="Module 19 Exercises API"
    )

    store = ConversationStore(db_path)

    # Store accessible through app state
    app.state.store = store

    # ======================================
    # EXERCISE 1: EMBEDDING
    # ======================================

    @app.post("/v1/embed")
    def embed_endpoint(req: EmbedRequest):

        vectors = [
            [
                float(len(text)),
                float(len(text.split())),
                0.5,
                1.0
            ]
            for text in req.texts
        ]

        return {
            "embeddings": vectors,
            "count": len(vectors)
        }

    # ======================================
    # EXERCISE 2: CHAT AND SESSION HISTORY
    # ======================================

    @app.post("/v1/chat")
    def chat_endpoint(req: ChatRequest):

        store.add(
            req.session_id,
            "user",
            req.message
        )

        # Mock assistant response
        answer = f"You asked: {req.message}"

        store.add(
            req.session_id,
            "assistant",
            answer
        )

        llm_tokens_total.inc(
            len((req.message + " " + answer).split())
        )

        return {
            "session_id": req.session_id,
            "response": answer
        }

    @app.get("/v1/sessions/{session_id}")
    def get_session(session_id: str):

        messages = store.get(session_id)

        if not messages:
            raise HTTPException(
                status_code=404,
                detail="Session not found"
            )

        return {
            "session_id": session_id,
            "messages": messages
        }

    # ======================================
    # EXERCISE 4: STREAMING SSE
    # ======================================

    @app.post("/v1/chat/stream")
    def stream_endpoint(req: ChatRequest):

        def generate() -> Generator[str, None, None]:

            store.add(
                req.session_id,
                "user",
                req.message
            )

            answer = f"You asked: {req.message}"

            store.add(
                req.session_id,
                "assistant",
                answer
            )

            words = answer.split()

            for word in words:

                data = {
                    "token": word
                }

                yield (
                    f"event: token\n"
                    f"data: {json.dumps(data)}\n\n"
                )

            token_count = len(words)

            llm_tokens_total.inc(token_count)

            done_data = {
                "total_tokens": token_count
            }

            yield (
                f"event: done\n"
                f"data: {json.dumps(done_data)}\n\n"
            )

        return StreamingResponse(
            generate(),
            media_type="text/event-stream"
        )

    # ======================================
    # EXERCISE 3: EXPOSE PROMETHEUS METRICS
    # ======================================

    Instrumentator().instrument(app).expose(
        app,
        endpoint="/metrics"
    )

    return app, store


# ==========================================
# RUNNER / SMOKE TEST
# ==========================================

if __name__ == "__main__":

    db_file = (
        Path(tempfile.gettempdir())
        / "module19_exercises.db"
    )

    app, store = create_exercise_app(
        str(db_file)
    )

    results = {}

    try:

        with TestClient(app) as client:

            # Exercise 1
            r1 = client.post(
                "/v1/embed",
                json={
                    "texts": [
                        "hello",
                        "world test"
                    ]
                }
            )

            assert r1.status_code == 200
            assert r1.json()["count"] == 2

            results["exercise_1_embed"] = "PASSED"

            # Exercise 2
            r2 = client.post(
                "/v1/chat",
                json={
                    "session_id": "s1",
                    "message": "What is FastAPI?"
                }
            )

            assert r2.status_code == 200

            r3 = client.get(
                "/v1/sessions/s1"
            )

            assert r3.status_code == 200
            assert len(r3.json()["messages"]) == 2

            results["exercise_2_sqlite"] = "PASSED"

            # Exercise 3
            r4 = client.get("/metrics")

            assert r4.status_code == 200
            assert "http_requests_total" in r4.text
            assert "http_request_duration_seconds" in r4.text
            assert "llm_tokens_total" in r4.text

            results["exercise_3_prometheus"] = "PASSED"

            # Exercise 4
            r5 = client.post(
                "/v1/chat/stream",
                json={
                    "session_id": "s2",
                    "message": "Hello FastAPI"
                }
            )

            assert r5.status_code == 200

            chunks = r5.text.strip().split("\n\n")

            assert len(chunks) > 0

            # Every SSE chunk must have event and data
            for chunk in chunks:
                assert "event:" in chunk
                assert "data:" in chunk

            # Done event must be the last event
            assert "event: done" in chunks[-1]

            done_chunk = chunks[-1]

            done_json = json.loads(
                done_chunk.split("data: ", 1)[1]
            )

            assert done_json["total_tokens"] > 0

            results["exercise_4_streaming"] = "PASSED"

    finally:

        store.close()
        db_file.unlink(missing_ok=True)

    print("\n========== MODULE 19 RESULTS ==========")

    print(
        json.dumps(
            results,
            indent=4
        )
    )

    print("\nALL EXERCISES PASSED!")

"""Module 17 memory & state exercises.

Exercises 1-4 cover:
1. HybridMemory (WindowMemory + VectorMemory with deduplication)
2. Automatic entity extraction in a conversation loop
3. PersistentSession.search_history using Python cosine similarity
4. MemoryManager for multi-user routing, history capping, and JSON export

Run this file directly to execute a dependency-free offline smoke test.
"""

from __future__ import annotations

import importlib.util
import json
import math
import os
import tempfile
import time
from pathlib import Path
from typing import Callable, Optional

import numpy as np

_MODULE_DIR = Path(__file__).resolve().parent


def _load_symbol(filename: str, symbol: str):
    path = _MODULE_DIR / filename
    spec = importlib.util.spec_from_file_location(path.stem, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return getattr(module, symbol)


WindowMemory = _load_symbol("17.2 Window Memory.py", "WindowMemory")
PersistentSession = _load_symbol(
    "17.5 Cross-Session Persistence with SQLite.py", "PersistentSession"
)


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    va = np.asarray(a, dtype=np.float32)
    vb = np.asarray(b, dtype=np.float32)
    na = float(np.linalg.norm(va))
    nb = float(np.linalg.norm(vb))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(np.dot(va, vb) / (na * nb))


# ---------------------------------------------------------------------------
# Exercise 1: HybridMemory (WindowMemory + VectorMemory)
# ---------------------------------------------------------------------------
class HybridMemory:
    """Combines recent WindowMemory with semantic long-term recall."""

    def __init__(
        self,
        max_turns: int = 4,
        embed_fn: Optional[Callable[[list[str]], list[list[float]]]] = None,
    ):
        self.window = WindowMemory(max_turns=max_turns)
        self._embed_fn = embed_fn
        self._archive: list[dict] = []

    def add(self, role: str, content: str) -> None:
        self.window.add(role, content)
        embedding = self._embed_fn([content])[0] if self._embed_fn else []
        self._archive.append(
            {
                "role": role,
                "content": content,
                "timestamp": time.time(),
                "embedding": embedding,
            }
        )

    def recall_relevant(self, query: str, k: int = 3) -> list[dict]:
        if not self._archive or not self._embed_fn:
            return []
        q_emb = self._embed_fn([query])[0]
        scored = [
            (
                _cosine_similarity(q_emb, item["embedding"]),
                item,
            )
            for item in self._archive
        ]
        scored.sort(key=lambda pair: pair[0], reverse=True)
        return [
            {
                "role": item["role"],
                "content": item["content"],
                "relevance": round(score, 4),
            }
            for score, item in scored[:k]
        ]

    def build_messages(
        self,
        current_query: str,
        system_prompt: str = "You are a helpful AI assistant.",
        k: int = 3,
    ) -> list[dict]:
        recent = self.window.get_messages()
        recent_keys = {(m["role"], m["content"]) for m in recent}

        recalled = [
            m
            for m in self.recall_relevant(current_query, k=k)
            if (m["role"], m["content"]) not in recent_keys
        ]

        effective_system = system_prompt
        if recalled:
            history_lines = "\n".join(
                f"{m['role'].upper()}: {m['content']}" for m in recalled
            )
            effective_system += f"\n\nRelevant earlier context:\n{history_lines}"

        return [{"role": "system", "content": effective_system}, *recent]


# ---------------------------------------------------------------------------
# Exercise 2: Automatic entity extraction in conversation loop
# ---------------------------------------------------------------------------
def run_entity_aware_turn(
    user_message: str,
    assistant_reply: str,
    entity_memory,
    base_system_prompt: str = "You are a helpful AI assistant.",
) -> str:
    """Extract entities from the full exchange and return next system prompt."""
    exchange = f"USER: {user_message}\nASSISTANT: {assistant_reply}"
    entity_memory.extract_and_update(exchange, role="exchange")
    entity_context = entity_memory.get_relevant_context(exchange)
    if not entity_context:
        return base_system_prompt
    return f"{base_system_prompt}\n\n{entity_context}"


# ---------------------------------------------------------------------------
# Exercise 3: PersistentSession with search_history (Python cosine similarity)
# ---------------------------------------------------------------------------
class SearchablePersistentSession(PersistentSession):
    """Extends PersistentSession with in-Python semantic search over history."""

    def search_history(
        self,
        query: str,
        embed_fn: Optional[Callable[[list[str]], list[list[float]]]] = None,
        top_k: int = 5,
    ) -> list[dict]:
        rows = self._conn.execute(
            """SELECT role, content, timestamp FROM messages
               WHERE session_id=?
               ORDER BY timestamp ASC""",
            (self.session_id,),
        ).fetchall()
        if not rows:
            return []

        if embed_fn is None:
            VectorMemory = _load_symbol(
                "17.6 Vector Memory - Searchable Long-Term History.py", "embed"
            )
            embed_fn = VectorMemory

        texts = [r[1] for r in rows]
        embeddings = embed_fn([query, *texts])
        q_emb, doc_embs = embeddings[0], embeddings[1:]

        scored = []
        for (role, content, ts), emb in zip(rows, doc_embs):
            scored.append(
                {
                    "role": role,
                    "content": content,
                    "timestamp": ts,
                    "score": round(_cosine_similarity(q_emb, emb), 4),
                }
            )
        scored.sort(key=lambda item: item["score"], reverse=True)
        return scored[:top_k]


# ---------------------------------------------------------------------------
# Exercise 4: Multi-user MemoryManager
# ---------------------------------------------------------------------------
class MemoryManager:
    """Routes PersistentSession per user_id, caps history, and exports JSON."""

    def __init__(self, db_path: str, max_history_per_user: int = 50):
        self.db_path = db_path
        self.max_history_per_user = max_history_per_user
        self._sessions: dict[str, SearchablePersistentSession] = {}

    def get_session(self, user_id: str) -> SearchablePersistentSession:
        if user_id not in self._sessions:
            self._sessions[user_id] = SearchablePersistentSession(
                db_path=self.db_path,
                session_id=user_id,
                max_window=self.max_history_per_user,
            )
        return self._sessions[user_id]

    def add_message(self, user_id: str, role: str, content: str) -> None:
        session = self.get_session(user_id)
        session.add_message(role, content)
        self._enforce_limit(session)

    def _enforce_limit(self, session: SearchablePersistentSession) -> None:
        count = session.message_count()
        excess = count - self.max_history_per_user
        if excess <= 0:
            return
        session._conn.execute(
            """DELETE FROM messages WHERE id IN (
                   SELECT id FROM messages
                   WHERE session_id=?
                   ORDER BY timestamp ASC, id ASC
                   LIMIT ?
               )""",
            (session.session_id, excess),
        )
        session._conn.commit()

    def export_session(self, user_id: str) -> str:
        session = self.get_session(user_id)
        rows = session._conn.execute(
            """SELECT role, content, timestamp FROM messages
               WHERE session_id=?
               ORDER BY timestamp ASC, id ASC""",
            (user_id,),
        ).fetchall()
        payload = {
            "user_id": user_id,
            "summary": session.load_summary(),
            "entities": session.get_entities(),
            "messages": [
                {"role": r[0], "content": r[1], "timestamp": r[2]} for r in rows
            ],
        }
        return json.dumps(payload, indent=2)

    def close_all(self) -> None:
        for session in self._sessions.values():
            session.close()
        self._sessions.clear()


# ---------------------------------------------------------------------------
# Offline smoke test
# ---------------------------------------------------------------------------
def _mock_embed(texts: list[str]) -> list[list[float]]:
    """Deterministic bag-of-words style vector for offline smoke testing."""
    vocab = ["rag", "chroma", "pinecone", "chunk", "memory", "sqlite", "alice"]
    vectors = []
    for text in texts:
        low = text.lower()
        vectors.append([float(low.count(word)) for word in vocab])
    return vectors


def _smoke_test() -> None:
    # 1. HybridMemory
    print("=== Exercise 1: HybridMemory ===")
    hm = HybridMemory(max_turns=1, embed_fn=_mock_embed)
    hm.add("user", "We use Chroma for local RAG.")
    hm.add("assistant", "Chroma is great for prototyping.")
    hm.add("user", "What about SQLite memory?")
    hm.add("assistant", "SQLite persists sessions cleanly.")
    msgs = hm.build_messages("Tell me about Chroma RAG", k=2)
    assert msgs[0]["role"] == "system"
    assert "Relevant earlier context" in msgs[0]["content"]
    for m in msgs:
        print(f"  [{m['role']}] {m['content']}")

    # 2. Automatic Entity Extraction in Conversation Loop
    print("\n=== Exercise 2: Automatic Entity Extraction ===")

    class _MockEntityMemory:
        def __init__(self):
            self._entities: dict[str, str] = {}

        def extract_and_update(self, text: str, role: str) -> list[str]:
            updated = []
            if "alice" in text.lower():
                self._entities["Alice"] = "Alice (PERSON) - stack: ChromaDB, RAG"
                updated.append("Alice")
            return updated

        def get_relevant_context(self, text: str) -> str:
            hits = [v for k, v in self._entities.items() if k.lower() in text.lower()]
            return "Known context:\n  - " + "\n  - ".join(hits) if hits else ""

    next_system = run_entity_aware_turn(
        user_message="Alice is building a RAG pipeline with ChromaDB.",
        assistant_reply="Great choice, Alice! ChromaDB works well for local RAG.",
        entity_memory=_MockEntityMemory(),
    )
    assert "Known context:" in next_system
    print(next_system)

    # 3 & 4. SearchablePersistentSession + MemoryManager
    db_file = Path(tempfile.gettempdir()) / "module17_exercises_test.db"
    manager = MemoryManager(str(db_file), max_history_per_user=3)
    try:
        manager.add_message("alice", "user", "I like Chroma for RAG.")
        manager.add_message("alice", "assistant", "Noted!")
        manager.add_message("alice", "user", "Let's test SQLite memory.")
        manager.add_message("alice", "assistant", "SQLite is ready.")

        alice_session = manager.get_session("alice")
        assert alice_session.message_count() == 3  # oldest turn trimmed

        print("\n=== Exercise 3: PersistentSession.search_history ===")
        hits = alice_session.search_history("SQLite memory", embed_fn=_mock_embed, top_k=2)
        assert len(hits) == 2
        for h in hits:
            print(f"  score={h['score']} | [{h['role']}] {h['content']}")

        print("\n=== Exercise 4: MemoryManager.export_session ===")
        exported_str = manager.export_session("alice")
        exported = json.loads(exported_str)
        assert exported["user_id"] == "alice"
        assert len(exported["messages"]) == 3
        print(exported_str)
    finally:
        manager.close_all()
        db_file.unlink(missing_ok=True)

    print("\nModule 17 exercises smoke test passed.")


if __name__ == "__main__":
    _smoke_test()

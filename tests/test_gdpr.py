"""GDPR: deleting a conversation (right to erasure) and the retention purge."""
import pytest
from fastapi.testclient import TestClient

import app.agents.memory_admin as memory_admin
import app.main as main
from app.config import settings


def test_delete_endpoint_calls_checkpointer(monkeypatch):
    deleted = []
    monkeypatch.setattr(memory_admin.checkpointer, "delete_thread", lambda t: deleted.append(t))
    monkeypatch.setattr(settings, "RAG_API_KEY", None)
    r = TestClient(main.app).delete("/threads/abc-123")
    assert r.status_code == 200 and r.json() == {"deleted": "abc-123"}
    assert deleted == ["abc-123"]


def test_delete_endpoint_requires_key(monkeypatch):
    monkeypatch.setattr(settings, "RAG_API_KEY", "secret")
    assert TestClient(main.app).delete("/threads/abc").status_code == 401


def test_delete_really_removes_memory():
    """With the in-memory checkpointer used in tests: write a conversation, delete it, it is gone."""
    config = {"configurable": {"thread_id": "gdpr-test"}}
    cp = memory_admin.checkpointer
    from langgraph.checkpoint.base import empty_checkpoint
    cp.put(config | {"configurable": {"thread_id": "gdpr-test", "checkpoint_ns": ""}},
           empty_checkpoint(), {}, {})
    assert cp.get_tuple(config) is not None
    memory_admin.delete_conversation("gdpr-test")
    assert cp.get_tuple(config) is None


def test_purge_is_noop_without_postgres():
    assert memory_admin.purge_old_conversations(30) == 0
    assert memory_admin.purge_old_conversations(0) == 0


def test_purge_deletes_old_threads(monkeypatch):
    class FakeConn:
        def execute(self, sql, params):
            assert params == (30,)
            return self

        def fetchall(self):
            return [{"thread_id": "old-1"}, {"thread_id": "old-2"}]

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    class FakePool:
        def connection(self):
            return FakeConn()

    deleted = []
    monkeypatch.setattr(memory_admin.checkpointer, "conn", FakePool(), raising=False)
    monkeypatch.setattr(memory_admin.checkpointer, "delete_thread", lambda t: deleted.append(t))
    assert memory_admin.purge_old_conversations(30) == 2
    assert deleted == ["old-1", "old-2"]

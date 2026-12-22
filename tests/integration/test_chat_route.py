import pytest


def test_chat_invalid_session_returns_400(client, clear_sessions, stub_rag):
    body = {"session_id": "nope", "message": "hi"}
    resp = client.post("/chat", json=body)
    assert resp.status_code == 400
    assert "Invalid or expired" in resp.json()["detail"]


def test_chat_empty_message_returns_400(client, clear_sessions, stub_rag):
    sid = "sess_test"
    import main
    main.SESSIONS[sid] = []
    body = {"session_id": sid, "message": "   "}
    resp = client.post("/chat", json=body)
    assert resp.status_code == 400
    assert "Message cannot be empty" in resp.json()["detail"]


def test_chat_success_returns_answer_and_appends_history(client, clear_sessions, stub_rag):
    sid = "sess_test"
    import main
    main.SESSIONS[sid] = []
    body = {"session_id": sid, "message": "Hello"}
    resp = client.post("/chat", json=body)
    assert resp.status_code == 200
    assert resp.json()["answer"] == "stubbed answer"
    assert len(main.SESSIONS[sid]) == 2


def test_chat_failure_returns_500(client, clear_sessions, monkeypatch):
    sid = "sess_test"
    import main
    main.SESSIONS[sid] = []

    import main

    class BoomRAG:
        def __init__(self, session_id=None):
            pass
        def load_retriever_from_faiss(self, *a, **k):
            from multi_doc_chat.exception.custom_exception import DocumentPortalException
            raise DocumentPortalException("fail load", None)

    monkeypatch.setattr(main, "ConversationalRAG", BoomRAG)
    resp = client.post("/chat", json={"session_id": sid, "message": "hi"})
    assert resp.status_code == 500
    assert "fail load" in resp.json()["detail"].lower()


def test_vercel_session_restores_and_persists_state(monkeypatch):
    import main

    class FakePersistence:
        saved_session = None

        def load_session(self, session_id):
            assert session_id == "session_20261222_120000_12345678"
            return {"history": [], "meta": {"files": ["note.txt"]}, "index_blob_url": None}

        def save_session(self, session_id, session):
            self.saved_session = session

    persistence = FakePersistence()
    monkeypatch.setenv("VERCEL", "1")
    monkeypatch.setenv("DEV_MODE", "1")
    monkeypatch.setattr(main, "_VERCEL_PERSISTENCE", persistence)
    monkeypatch.setattr(main, "SESSIONS", {})
    monkeypatch.setattr(main, "SESSION_META", {})
    monkeypatch.setattr(main, "SESSION_INDEX_BLOBS", {})

    session_id = "session_20261222_120000_12345678"
    assert main._restore_session(session_id) is True
    main.SESSIONS[session_id].extend(
        [
            {"role": "user", "content": "Summarize this document"},
            {"role": "assistant", "content": "Summary"},
        ]
    )
    main._persist_session(session_id)

    assert len(persistence.saved_session["history"]) == 2
    assert persistence.saved_session["meta"]["files"] == ["note.txt"]
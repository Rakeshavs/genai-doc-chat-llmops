import json

from multi_doc_chat.utils import vercel_persistence
from multi_doc_chat.utils.vercel_persistence import VercelPersistence


class FakeResponse:
    def __init__(self, value=None, content=b""):
        self.value = value
        self.content = content

    def raise_for_status(self):
        return None

    def json(self):
        return self.value


def test_session_state_uses_upstash_rest_pipeline(monkeypatch):
    calls = []

    def fake_post(url, **kwargs):
        calls.append((url, kwargs))
        if kwargs["json"][0][0] == "GET":
            return FakeResponse([{"result": json.dumps({"history": [], "meta": {}})}])
        return FakeResponse([{"result": "OK"}])

    monkeypatch.setattr(vercel_persistence.requests, "post", fake_post)
    store = VercelPersistence(
        redis_url="https://redis.example",
        redis_token="redis-token",
        blob_token="blob-token",
    )

    assert store.load_session("session_1") == {"history": [], "meta": {}}
    store.save_session("session_1", {"history": [], "meta": {}})

    assert calls[0][0] == "https://redis.example/pipeline"
    assert calls[0][1]["headers"]["Authorization"] == "Bearer redis-token"
    assert calls[1][1]["json"][0][0:2] == ["SET", "multidocchat:session:session_1"]
    assert calls[1][1]["json"][0][-2:] == ["EX", VercelPersistence.SESSION_TTL_SECONDS]


def test_private_faiss_archive_round_trips_through_blob(tmp_path, monkeypatch):
    source_dir = tmp_path / "source"
    source_dir.mkdir()
    (source_dir / "index.faiss").write_bytes(b"faiss")
    (source_dir / "index.pkl").write_bytes(b"pickle")
    (source_dir / "ingested_meta.json").write_text("{}", encoding="utf-8")
    put_calls = []

    def fake_put(url, **kwargs):
        put_calls.append((url, kwargs))
        return FakeResponse(
            {"url": "https://store.private.blob.vercel-storage.com/multidocchat/session/index.zip"}
        )

    def fake_get(url, **kwargs):
        assert url == "https://store.private.blob.vercel-storage.com/multidocchat/session/index.zip"
        assert kwargs["headers"]["Authorization"] == "Bearer blob-token"
        return FakeResponse(content=put_calls[0][1]["data"])

    monkeypatch.setattr(vercel_persistence.requests, "put", fake_put)
    monkeypatch.setattr(vercel_persistence.requests, "get", fake_get)
    store = VercelPersistence(
        redis_url="https://redis.example",
        redis_token="redis-token",
        blob_token="blob-token",
    )

    blob_url = store.save_index("session", source_dir)
    assert blob_url.endswith("/index.zip")
    assert put_calls[0][1]["headers"]["x-vercel-blob-access"] == "private"

    restored_dir = tmp_path / "restored"
    store.restore_index(blob_url, restored_dir)

    assert (restored_dir / "index.faiss").read_bytes() == b"faiss"
    assert (restored_dir / "index.pkl").read_bytes() == b"pickle"
    assert (restored_dir / "ingested_meta.json").read_text(encoding="utf-8") == "{}"

from __future__ import annotations

import io
import json
import os
import zipfile
from pathlib import Path
from urllib.parse import quote, urlparse
from typing import Any

import requests


class VercelPersistenceError(RuntimeError):
    pass


class VercelPersistence:
    SESSION_TTL_SECONDS = 30 * 24 * 60 * 60
    BLOB_TTL_DAYS = 30
    MAX_INDEX_ARCHIVE_BYTES = 100 * 1024 * 1024
    INDEX_FILES = {"index.faiss", "index.pkl", "ingested_meta.json"}

    def __init__(
        self,
        redis_url: str,
        redis_token: str,
        blob_token: str,
        timeout: float = 15,
    ) -> None:
        self.redis_url = redis_url.rstrip("/")
        self.redis_token = redis_token
        self.blob_token = blob_token
        self.timeout = timeout

        if not self.redis_url.startswith("https://"):
            raise VercelPersistenceError("UPSTASH_REDIS_REST_URL must use HTTPS")

    @classmethod
    def from_environment(cls) -> VercelPersistence:
        required = (
            "UPSTASH_REDIS_REST_URL",
            "UPSTASH_REDIS_REST_TOKEN",
            "BLOB_READ_WRITE_TOKEN",
        )
        missing = [name for name in required if not os.getenv(name)]
        if missing:
            raise VercelPersistenceError(
                "Missing Vercel persistence environment variables: "
                + ", ".join(missing)
            )

        return cls(
            redis_url=os.environ["UPSTASH_REDIS_REST_URL"],
            redis_token=os.environ["UPSTASH_REDIS_REST_TOKEN"],
            blob_token=os.environ["BLOB_READ_WRITE_TOKEN"],
        )

    def _redis_pipeline(self, command: list[Any]) -> Any:
        try:
            response = requests.post(
                f"{self.redis_url}/pipeline",
                headers={
                    "Authorization": f"Bearer {self.redis_token}",
                    "Content-Type": "application/json",
                },
                json=[command],
                timeout=self.timeout,
            )
            response.raise_for_status()
            result = response.json()
        except requests.RequestException as exc:
            raise VercelPersistenceError("Upstash request failed") from exc
        except ValueError as exc:
            raise VercelPersistenceError("Upstash returned invalid JSON") from exc
        if not isinstance(result, list) or not result:
            raise VercelPersistenceError("Upstash returned an invalid response")
        if not isinstance(result[0], dict):
            raise VercelPersistenceError("Upstash returned an invalid response")
        if result[0].get("error"):
            raise VercelPersistenceError("Upstash command failed")
        return result[0].get("result")

    def load_session(self, session_id: str) -> dict[str, Any] | None:
        value = self._redis_pipeline(["GET", f"multidocchat:session:{session_id}"])
        if value is None:
            return None
        if not isinstance(value, str):
            raise VercelPersistenceError("Stored session has an invalid format")
        try:
            session = json.loads(value)
        except json.JSONDecodeError as exc:
            raise VercelPersistenceError("Stored session is not valid JSON") from exc
        if not isinstance(session, dict):
            raise VercelPersistenceError("Stored session has an invalid format")
        return session

    def save_session(self, session_id: str, session: dict[str, Any]) -> None:
        self._redis_pipeline(
            [
                "SET",
                f"multidocchat:session:{session_id}",
                json.dumps(session, ensure_ascii=False),
                "EX",
                self.SESSION_TTL_SECONDS,
            ]
        )

    @classmethod
    def create_index_archive(cls, index_dir: Path) -> bytes:
        if not all((index_dir / name).is_file() for name in ("index.faiss", "index.pkl")):
            raise VercelPersistenceError("FAISS index files are missing")

        archive = io.BytesIO()
        with zipfile.ZipFile(archive, mode="w", compression=zipfile.ZIP_DEFLATED) as zipped:
            for name in sorted(cls.INDEX_FILES):
                path = index_dir / name
                if path.is_file():
                    zipped.write(path, arcname=name)
        return archive.getvalue()

    def save_index(self, session_id: str, index_dir: Path) -> str:
        archive = self.create_index_archive(index_dir)
        if len(archive) > self.MAX_INDEX_ARCHIVE_BYTES:
            raise VercelPersistenceError("FAISS index archive exceeds the size limit")
        pathname = f"multidocchat/{session_id}/index.zip"
        try:
            response = requests.put(
                "https://vercel.com/api/blob/"
                f"?pathname={quote(pathname, safe='')}",
                headers={
                    "Authorization": f"Bearer {self.blob_token}",
                    "x-api-version": "13",
                    "x-vercel-blob-access": "private",
                    "x-content-type": "application/zip",
                    "x-add-random-suffix": "0",
                    "x-allow-overwrite": "1",
                    "x-ttl-days": str(self.BLOB_TTL_DAYS),
                },
                data=archive,
                timeout=self.timeout,
            )
            response.raise_for_status()
            result = response.json()
        except requests.RequestException as exc:
            raise VercelPersistenceError("Vercel Blob upload failed") from exc
        except ValueError as exc:
            raise VercelPersistenceError("Vercel Blob returned invalid JSON") from exc
        blob_url = result.get("url") if isinstance(result, dict) else None
        parsed_url = urlparse(blob_url or "")
        if parsed_url.scheme != "https" or not (parsed_url.hostname or "").endswith(
            ".private.blob.vercel-storage.com"
        ):
            raise VercelPersistenceError("Vercel Blob returned an invalid private URL")
        return blob_url

    def restore_index(self, blob_url: str, index_dir: Path) -> None:
        parsed_url = urlparse(blob_url)
        if parsed_url.scheme != "https" or not (parsed_url.hostname or "").endswith(
            ".private.blob.vercel-storage.com"
        ):
            raise VercelPersistenceError("Stored index URL is invalid")

        try:
            response = requests.get(
                blob_url,
                headers={"Authorization": f"Bearer {self.blob_token}"},
                timeout=self.timeout,
            )
            response.raise_for_status()
        except requests.RequestException as exc:
            raise VercelPersistenceError("Vercel Blob index download failed") from exc
        if len(response.content) > self.MAX_INDEX_ARCHIVE_BYTES:
            raise VercelPersistenceError("Stored FAISS index archive exceeds the size limit")

        index_dir.mkdir(parents=True, exist_ok=True)
        try:
            with zipfile.ZipFile(io.BytesIO(response.content)) as zipped:
                for member in zipped.infolist():
                    if member.filename not in self.INDEX_FILES or member.is_dir():
                        raise VercelPersistenceError("Stored FAISS index archive is invalid")
                zipped.extractall(index_dir)
        except zipfile.BadZipFile as exc:
            raise VercelPersistenceError("Stored FAISS index archive is corrupt") from exc

        if not all((index_dir / name).is_file() for name in ("index.faiss", "index.pkl")):
            raise VercelPersistenceError("Stored FAISS index is incomplete")

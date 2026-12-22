import pathlib
import pytest
from langchain.schema import Document
from PIL import Image

from multi_doc_chat.src.document_ingestion.data_ingestion import (
    generate_session_id,
    ChatIngestor,
    FaissManager,
)


def test_generate_session_id_format_and_uniqueness():
    a = generate_session_id()
    b = generate_session_id()
    assert a != b
    assert a.startswith("session_") and b.startswith("session_")
    # Rough pattern check: session_YYYYMMDD_HHMMSS_XXXXXXXX -> 4 parts
    assert len(a.split("_")) == 4


def test_chat_ingestor_resolve_dir_uses_session_dirs(tmp_dirs, stub_model_loader):
    ing = ChatIngestor(temp_base="data", faiss_base="faiss_index", use_session_dirs=True)
    assert ing.session_id
    assert str(ing.temp_dir).endswith(ing.session_id)
    assert str(ing.faiss_dir).endswith(ing.session_id)


def test_split_chunks_respect_size_and_overlap(tmp_dirs, stub_model_loader):
    ing = ChatIngestor(temp_base="data", faiss_base="faiss_index", use_session_dirs=True)
    docs = [Document(page_content="A" * 1200, metadata={"source": "x.txt"})]
    chunks = ing._split(docs, chunk_size=500, chunk_overlap=100)
    assert len(chunks) >= 2
    # spot check boundaries
    assert len(chunks[0].page_content) <= 500


def test_faiss_manager_add_documents_idempotent(tmp_dirs, stub_model_loader):
    fm = FaissManager(index_dir=pathlib.Path("faiss_index/test"))
    fm.load_or_create(texts=["hello", "world"], metadatas=[{"source": "a"}, {"source": "b"}])
    docs = [Document(page_content="hello", metadata={"source": "a"})]
    first = fm.add_documents(docs)
    second = fm.add_documents(docs)
    assert first >= 0
    assert second == 0


def test_scanned_pdf_page_falls_back_to_ocr(tmp_path, monkeypatch):
    import multi_doc_chat.utils.document_ops as document_ops

    pdf_path = tmp_path / "scanned.pdf"
    pdf_path.write_bytes(b"%PDF")

    class BlankPdfLoader:
        def __init__(self, *args, **kwargs):
            pass

        def load(self):
            return [Document(page_content="Scanned heading", metadata={"source": str(pdf_path), "page": 0})]

    monkeypatch.setattr(document_ops, "PyPDFLoader", BlankPdfLoader)
    monkeypatch.setattr(
        document_ops,
        "_ocr_pdf_pages",
        lambda path, pages: [
            Document(
                page_content="OCR extracted text",
                metadata={"source": str(path), "page": pages[0], "ocr": True},
            )
        ],
    )

    docs = document_ops.load_documents([pdf_path])

    assert len(docs) == 1
    assert docs[0].page_content == "OCR extracted text"
    assert docs[0].metadata["ocr"] is True


def test_image_file_uses_tesseract(monkeypatch):
    import multi_doc_chat.utils.document_ops as document_ops

    monkeypatch.delenv("VERCEL", raising=False)
    monkeypatch.setenv("OCR_PROVIDER", "tesseract")
    monkeypatch.setattr(
        document_ops.pytesseract,
        "image_to_string",
        lambda image, lang: "Text from image",
    )

    docs = document_ops._ocr_image(
        Image.new("RGB", (100, 100), "white"),
        "scan.png",
        None,
    )

    assert len(docs) == 1
    assert docs[0].page_content == "Text from image"


def test_image_ocr_uses_google_vision_when_configured(monkeypatch):
    import multi_doc_chat.utils.document_ops as document_ops

    class FakeResponse:
        def raise_for_status(self):
            return None

        def json(self):
            return {
                "responses": [
                    {"fullTextAnnotation": {"text": "Text from Vision"}}
                ]
            }

    def fake_post(url, headers, json, timeout):
        assert url.endswith("/images:annotate")
        assert headers["X-Goog-Api-Key"] == "test-key"
        assert json["requests"][0]["features"][0]["type"] == "DOCUMENT_TEXT_DETECTION"
        assert timeout == 30
        return FakeResponse()

    monkeypatch.setenv("VERCEL", "1")
    monkeypatch.delenv("OCR_PROVIDER", raising=False)
    monkeypatch.setenv("GOOGLE_CLOUD_VISION_API_KEY", "test-key")
    monkeypatch.setattr(document_ops.requests, "post", fake_post)

    docs = document_ops._ocr_image(
        Image.new("RGB", (100, 100), "white"),
        "scan.png",
    )

    assert len(docs) == 1
    assert docs[0].page_content == "Text from Vision"
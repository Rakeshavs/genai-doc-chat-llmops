from __future__ import annotations
import base64
import io
import os
from pathlib import Path
from typing import Iterable, List
from langchain.schema import Document
from langchain_community.document_loaders import PyPDFLoader, Docx2txtLoader, TextLoader
from PIL import Image
import pypdfium2 as pdfium
import pytesseract
import requests
from multi_doc_chat.logger import GLOBAL_LOGGER as log
from multi_doc_chat.exception.custom_exception import DocumentPortalException
from fastapi import UploadFile

SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt", ".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}
PDF_OCR_TEXT_THRESHOLD = 40


def _ocr_language() -> str:
    return os.getenv("OCR_LANGUAGE", "eng")


def _google_vision_text(image: Image.Image) -> str:
    api_key = os.getenv("GOOGLE_CLOUD_VISION_API_KEY")
    if not api_key:
        raise DocumentPortalException(
            "GOOGLE_CLOUD_VISION_API_KEY is required when OCR_PROVIDER=google_vision"
        )

    image_buffer = io.BytesIO()
    image.convert("RGB").save(image_buffer, format="JPEG", quality=90)
    encoded_image = base64.b64encode(image_buffer.getvalue()).decode("ascii")
    try:
        response = requests.post(
            "https://vision.googleapis.com/v1/images:annotate",
            headers={"X-Goog-Api-Key": api_key},
            json={
                "requests": [
                    {
                        "image": {"content": encoded_image},
                        "features": [{"type": "DOCUMENT_TEXT_DETECTION"}],
                    }
                ]
            },
            timeout=30,
        )
        response.raise_for_status()
        payload = response.json()
    except requests.RequestException as exc:
        raise DocumentPortalException("Google Cloud Vision OCR request failed", exc) from exc

    responses = payload.get("responses")
    if not isinstance(responses, list) or not responses or not isinstance(responses[0], dict):
        raise DocumentPortalException("Google Cloud Vision returned an invalid OCR response")
    result = responses[0]
    if result.get("error"):
        raise DocumentPortalException(
            f"Google Cloud Vision OCR failed: {result['error'].get('message', 'unknown error')}"
        )
    return result.get("fullTextAnnotation", {}).get("text", "").strip()


def _ocr_image(image: Image.Image, source: str, page: int | None = None) -> List[Document]:
    default_provider = "google_vision" if os.getenv("VERCEL") == "1" else "tesseract"
    provider = os.getenv("OCR_PROVIDER", default_provider).strip().lower()
    if provider == "google_vision":
        text = _google_vision_text(image)
    elif provider == "tesseract":
        try:
            text = pytesseract.image_to_string(image, lang=_ocr_language()).strip()
        except pytesseract.TesseractNotFoundError as exc:
            raise DocumentPortalException(
                "OCR engine Tesseract is not installed or is not on PATH",
                exc,
            ) from exc
    else:
        raise DocumentPortalException(f"Unsupported OCR_PROVIDER: {provider}")

    if not text:
        return []
    metadata = {"source": source, "ocr": True}
    if page is not None:
        metadata["page"] = page
    return [Document(page_content=text, metadata=metadata)]


def _ocr_pdf_pages(path: Path, page_numbers: Iterable[int] | None = None) -> List[Document]:
    pdf = pdfium.PdfDocument(str(path))
    selected_pages = set(page_numbers) if page_numbers is not None else set(range(len(pdf)))
    documents: List[Document] = []

    for page_number in selected_pages:
        if page_number < 0 or page_number >= len(pdf):
            continue
        page = pdf[page_number]
        bitmap = page.render(scale=2.0)
        image = bitmap.to_pil()
        documents.extend(_ocr_image(image, str(path), page_number))

    return sorted(documents, key=lambda document: document.metadata.get("page", 0))


def load_documents(paths: Iterable[Path]) -> List[Document]:
    """Load docs using appropriate loader based on extension."""
    docs: List[Document] = []
    try:
        for p in paths:
            ext = p.suffix.lower()
            if ext == ".pdf":
                loader = PyPDFLoader(str(p))
                extracted = loader.load()
                pages_to_ocr = [
                    index
                    for index, document in enumerate(extracted)
                    if len(document.page_content.strip()) < PDF_OCR_TEXT_THRESHOLD
                ]

                ocr_by_page = {
                    document.metadata["page"]: document
                    for document in _ocr_pdf_pages(p, pages_to_ocr)
                } if pages_to_ocr else {}

                for page_number, document in enumerate(extracted):
                    ocr_document = ocr_by_page.get(page_number)
                    if ocr_document:
                        docs.append(ocr_document)
                    elif document.page_content.strip():
                        docs.append(document)
                continue
            elif ext == ".docx":
                loader = Docx2txtLoader(str(p))
            elif ext == ".txt":
                loader = TextLoader(str(p), encoding="utf-8")
            elif ext in {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}:
                with Image.open(p) as image:
                    docs.extend(_ocr_image(image.convert("RGB"), str(p)))
                continue
            else:
                log.warning("Unsupported extension skipped", path=str(p))
                continue
            docs.extend(loader.load())
        log.info("Documents loaded", count=len(docs))
        return docs
    except Exception as e:
        log.error("Failed loading documents", error=str(e))
        raise DocumentPortalException("Error loading documents", e) from e
    

class FastAPIFileAdapter:
    """Adapt FastAPI UploadFile to a simple object with .name and .getbuffer()."""
    def __init__(self, uf: UploadFile):
        self._uf = uf
        self.name = uf.filename or "file"

    def getbuffer(self) -> bytes:
        self._uf.file.seek(0)
        return self._uf.file.read()

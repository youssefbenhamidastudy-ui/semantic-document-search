"""Document loading utilities for PDF, TXT, DOCX, and Markdown files."""

from __future__ import annotations

import hashlib
import re
import shutil
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

import pymupdf as fitz  # PyMuPDF
from docx import Document as DocxDocument

from src import SUPPORTED_EXTENSIONS


@dataclass
class PageContent:
    """Extracted text for a single logical page of a document."""

    page_number: int
    raw_text: str
    image_count: int = 0
    ocr_applied: bool = False


@dataclass
class LoadedDocument:
    """Structured representation of a loaded document and its metadata."""

    doc_id: str
    filename: str
    file_path: str
    file_type: str
    sha256: str
    file_size_bytes: int
    source_type: str  # "demo" or "user"
    pages: List[PageContent] = field(default_factory=list)
    page_count: int = 0
    status: str = "ok"  # "ok", "empty", "scanned_no_text", "error"
    message: str = ""
    is_scanned: bool = False
    ocr_available: bool = False
    metadata: Dict[str, str] = field(default_factory=dict)
    loaded_at: str = ""

    @property
    def total_chars(self) -> int:
        return sum(len(p.raw_text.strip()) for p in self.pages)

    @property
    def total_words(self) -> int:
        return sum(len(p.raw_text.split()) for p in self.pages)


def compute_file_sha256(file_path: Path) -> str:
    """Compute SHA-256 hex digest for a file."""
    hasher = hashlib.sha256()
    with file_path.open("rb") as fh:
        for block in iter(lambda: fh.read(65536), b""):
            hasher.update(block)
    return hasher.hexdigest()


def is_ocr_available() -> bool:
    """Return True if optional Tesseract OCR dependencies are available."""
    if shutil.which("tesseract") is None:
        return False
    try:
        import pytesseract  # noqa: F401
        from PIL import Image  # noqa: F401

        return True
    except ImportError:
        return False


def make_doc_id(file_path: Path, source_type: str = "demo") -> str:
    """Create a stable document identifier from its filename stem and source."""
    stem = re.sub(r"[^a-zA-Z0-9_-]+", "_", file_path.stem.strip().lower()).strip("_")
    if not stem:
        stem = "document"
    if source_type == "user":
        return f"user_{stem}"
    return stem


def _decode_text_bytes(raw_bytes: bytes) -> str:
    """Decode bytes with UTF-8 first, then common Western European encodings."""
    for encoding in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            return raw_bytes.decode(encoding)
        except UnicodeDecodeError:
            continue
    return raw_bytes.decode("utf-8", errors="replace")


def _ocr_pdf_page(page: fitz.Page, lang: str = "eng+fra") -> str:
    """Attempt OCR on a single PyMuPDF page when Tesseract is installed."""
    import io

    import pytesseract
    from PIL import Image

    pix = page.get_pixmap(dpi=200)
    image = Image.open(io.BytesIO(pix.tobytes("png")))
    try:
        return pytesseract.image_to_string(image, lang=lang)
    except Exception:
        return pytesseract.image_to_string(image)


def _load_pdf(
    file_path: Path,
    enable_ocr: bool = False,
) -> tuple[List[PageContent], Dict[str, str], bool, str]:
    """Load a PDF using PyMuPDF, detecting scanned image-only documents."""
    pages: List[PageContent] = []
    meta: Dict[str, str] = {}
    scanned_pages = 0
    ocr_ready = is_ocr_available()
    ocr_used = False

    with fitz.open(file_path) as pdf:
        raw_meta = pdf.metadata or {}
        for key in ("title", "author", "subject", "keywords", "creator"):
            val = raw_meta.get(key)
            if val and str(val).strip():
                meta[key] = str(val).strip()

        for idx, page in enumerate(pdf, start=1):
            text = page.get_text("text") or ""
            image_count = len(page.get_images(full=True))
            ocr_applied = False

            if len(text.strip()) < 25 and image_count > 0:
                scanned_pages += 1
                if enable_ocr and ocr_ready:
                    try:
                        ocr_text = _ocr_pdf_page(page)
                        if ocr_text.strip():
                            text = ocr_text
                            ocr_applied = True
                            ocr_used = True
                    except Exception:
                        pass

            pages.append(
                PageContent(
                    page_number=idx,
                    raw_text=text,
                    image_count=image_count,
                    ocr_applied=ocr_applied,
                )
            )

    total_pages = len(pages)
    total_chars = sum(len(p.raw_text.strip()) for p in pages)
    is_scanned = total_pages > 0 and total_chars < 30 and scanned_pages > 0

    msg = ""
    if is_scanned:
        if enable_ocr and ocr_ready:
            msg = "Scanned PDF detected; OCR ran but extracted insufficient text."
        elif ocr_ready:
            msg = (
                "Scanned/image-only PDF detected (no extractable text). "
                "Enable optional OCR to process this document."
            )
        else:
            msg = (
                "Scanned/image-only PDF detected (no extractable text). "
                "Install Tesseract OCR and pytesseract/Pillow for OCR support."
            )
    elif ocr_used:
        msg = "OCR fallback was used on one or more image-only pages."

    return pages, meta, is_scanned, msg


def _load_txt(file_path: Path) -> tuple[List[PageContent], Dict[str, str]]:
    """Load a plain text file."""
    text = _decode_text_bytes(file_path.read_bytes())
    return [PageContent(page_number=1, raw_text=text)], {}


def _load_markdown(file_path: Path) -> tuple[List[PageContent], Dict[str, str]]:
    """Load a Markdown file and extract top-level title metadata if present."""
    text = _decode_text_bytes(file_path.read_bytes())
    meta: Dict[str, str] = {}
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("# "):
            meta["title"] = stripped[2:].strip()
            break
    return [PageContent(page_number=1, raw_text=text)], meta


def _load_docx(file_path: Path) -> tuple[List[PageContent], Dict[str, str]]:
    """Load a DOCX file preserving headings, tables, and explicit page breaks."""
    doc = DocxDocument(str(file_path))
    meta: Dict[str, str] = {}
    core = doc.core_properties
    if core.title and core.title.strip():
        meta["title"] = core.title.strip()
    if core.author and core.author.strip():
        meta["author"] = core.author.strip()
    if core.subject and core.subject.strip():
        meta["subject"] = core.subject.strip()

    # Traverse document body children in order (paragraphs & tables)
    pages_buffer: List[List[str]] = [[]]
    ns_w = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"

    para_map = {p._element: p for p in doc.paragraphs}
    table_map = {t._element: t for t in doc.tables}

    for child in doc.element.body.iterchildren():
        if child in para_map:
            para = para_map[child]
            # Split on explicit XML page breaks if present inside runs
            has_page_break = False
            for br in child.iter(f"{ns_w}br"):
                if br.get(f"{ns_w}type") == "page":
                    has_page_break = True
                    break
            text = para.text.strip()
            if text:
                pages_buffer[-1].append(text)
            if has_page_break and pages_buffer[-1]:
                pages_buffer.append([])
        elif child in table_map:
            table = table_map[child]
            for row in table.rows:
                cells = [c.text.strip().replace("\n", " ") for c in row.cells]
                row_text = " | ".join(c for c in cells if c)
                if row_text:
                    pages_buffer[-1].append(row_text)

    pages: List[PageContent] = []
    for idx, lines in enumerate(pages_buffer, start=1):
        joined = "\n\n".join(lines).strip()
        if joined or idx == 1:
            pages.append(PageContent(page_number=idx, raw_text=joined))

    return pages, meta


def load_document(
    file_path: str | Path,
    source_type: str = "demo",
    enable_ocr: bool = False,
    provenance: Optional[Dict[str, str]] = None,
) -> LoadedDocument:
    """Load a supported document file into a structured LoadedDocument object."""
    path = Path(file_path)
    ext = path.suffix.lower()
    loaded_at = datetime.now(timezone.utc).isoformat()
    doc_id = make_doc_id(path, source_type=source_type)
    ocr_ready = is_ocr_available()

    if not path.exists() or not path.is_file():
        return LoadedDocument(
            doc_id=doc_id,
            filename=path.name,
            file_path=str(path),
            file_type=ext.lstrip("."),
            sha256="",
            file_size_bytes=0,
            source_type=source_type,
            status="error",
            message=f"File not found: {path}",
            ocr_available=ocr_ready,
            loaded_at=loaded_at,
        )

    if ext not in SUPPORTED_EXTENSIONS:
        return LoadedDocument(
            doc_id=doc_id,
            filename=path.name,
            file_path=str(path),
            file_type=ext.lstrip("."),
            sha256="",
            file_size_bytes=path.stat().st_size,
            source_type=source_type,
            status="error",
            message=f"Unsupported file format '{ext}'. Supported: {', '.join(SUPPORTED_EXTENSIONS)}.",
            ocr_available=ocr_ready,
            loaded_at=loaded_at,
        )

    sha256 = compute_file_sha256(path)
    file_size = path.stat().st_size

    try:
        is_scanned = False
        msg = ""
        if ext == ".pdf":
            pages, meta, is_scanned, msg = _load_pdf(path, enable_ocr=enable_ocr)
        elif ext == ".txt":
            pages, meta = _load_txt(path)
        elif ext == ".md":
            pages, meta = _load_markdown(path)
        elif ext == ".docx":
            pages, meta = _load_docx(path)
        else:
            raise ValueError(f"Unsupported extension: {ext}")

        if provenance:
            for k, v in provenance.items():
                if v:
                    meta[k] = str(v)

        total_chars = sum(len(p.raw_text.strip()) for p in pages)
        if is_scanned:
            status = "scanned_no_text"
        elif total_chars == 0:
            status = "empty"
            msg = "Document contains no extractable text."
        else:
            status = "ok"

        return LoadedDocument(
            doc_id=doc_id,
            filename=path.name,
            file_path=str(path),
            file_type=ext.lstrip("."),
            sha256=sha256,
            file_size_bytes=file_size,
            source_type=source_type,
            pages=pages,
            page_count=len(pages),
            status=status,
            message=msg,
            is_scanned=is_scanned,
            ocr_available=ocr_ready,
            metadata=meta,
            loaded_at=loaded_at,
        )
    except Exception as exc:
        return LoadedDocument(
            doc_id=doc_id,
            filename=path.name,
            file_path=str(path),
            file_type=ext.lstrip("."),
            sha256=sha256,
            file_size_bytes=file_size,
            source_type=source_type,
            status="error",
            message=f"Failed to parse {path.name}: {exc}",
            ocr_available=ocr_ready,
            loaded_at=loaded_at,
        )


def load_documents_from_directory(
    directory: str | Path,
    source_type: str = "demo",
    enable_ocr: bool = False,
    provenance_map: Optional[Dict[str, Dict[str, str]]] = None,
) -> List[LoadedDocument]:
    """Load all supported documents found in a directory (sorted deterministically)."""
    dir_path = Path(directory)
    if not dir_path.exists():
        return []

    documents: List[LoadedDocument] = []
    for entry in sorted(dir_path.iterdir(), key=lambda p: p.name.lower()):
        if entry.is_file() and entry.suffix.lower() in SUPPORTED_EXTENSIONS:
            # Skip directory README files inside demo if provenance wants them excluded
            if source_type == "demo" and entry.name.lower() == "readme.md":
                continue
            prov = provenance_map.get(entry.name) if provenance_map else None
            documents.append(
                load_document(
                    entry,
                    source_type=source_type,
                    enable_ocr=enable_ocr,
                    provenance=prov,
                )
            )
    return documents

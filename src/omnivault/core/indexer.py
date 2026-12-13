"""Full-text content extraction (PDF, DOCX, ODT, PPTX, Markdown, code) and FTS5 indexing."""
from __future__ import annotations

import json
import sqlite3
import subprocess
import time
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

from datetime import datetime

from omnivault.db.repository import (
    cleanup_inactive_indexes,
    is_content_cached,
    list_active_files_for_indexing,
    record_event,
    remove_file_from_indexes,
    upsert_file_content,
)

MAX_CONTENT_CHARS = 1_500_000
MAX_PLAIN_TEXT_BYTES = 10 * 1024 * 1024
MAX_DOC_BYTES = 100 * 1024 * 1024

PLAIN_TEXT_EXTENSIONS = {
    ".txt", ".md", ".rst", ".py", ".js", ".ts", ".jsx", ".tsx",
    ".html", ".css", ".java", ".c", ".cpp", ".h", ".hpp", ".go",
    ".rs", ".php", ".rb", ".sh", ".sql", ".json", ".yaml", ".yml",
    ".xml", ".toml", ".ini", ".cfg", ".csv", ".tsv", ".eml", ".log",
}

OFFICE_XML_EXTENSIONS = {".docx", ".odt", ".pptx"}


def _extract_pdf(path: Path) -> tuple[str, str]:
    """Extract text from PDF via PyMuPDF (fitz), pypdf, or pdftotext."""
    try:
        import fitz  # type: ignore

        try:
            fitz.TOOLS.mupdf_display_errors(False)
        except Exception:
            pass
        parts: list[str] = []
        total = 0
        with fitz.open(path) as doc:
            for page in doc:
                txt = page.get_text("text") or ""
                if txt:
                    parts.append(txt)
                    total += len(txt)
                    if total >= MAX_CONTENT_CHARS:
                        break
        return "\n".join(parts)[:MAX_CONTENT_CHARS], "fitz"
    except ImportError:
        pass
    except Exception:
        pass

    try:
        import pypdf  # type: ignore

        reader = pypdf.PdfReader(str(path))
        parts = []
        total = 0
        for page in reader.pages:
            txt = page.extract_text() or ""
            if txt:
                parts.append(txt)
                total += len(txt)
                if total >= MAX_CONTENT_CHARS:
                    break
        return "\n".join(parts)[:MAX_CONTENT_CHARS], "pypdf"
    except ImportError:
        pass
    except Exception:
        pass

    proc = subprocess.run(
        ["pdftotext", "-q", str(path), "-"],
        capture_output=True,
        text=True,
        errors="ignore",
        timeout=30,
        check=False,
    )
    if proc.returncode == 0:
        return proc.stdout[:MAX_CONTENT_CHARS], "pdftotext"
    raise RuntimeError(f"PDF text extraction failed (rc={proc.returncode})")


def _extract_xml_text(raw_xml: bytes) -> str:
    root = ET.fromstring(raw_xml)
    return " ".join(t.strip() for t in root.itertext() if t and t.strip())


def _extract_office_xml(path: Path, ext: str) -> tuple[str, str]:
    with zipfile.ZipFile(path) as zf:
        if ext == ".docx":
            names = [n for n in ("word/document.xml",) if n in zf.namelist()]
        elif ext == ".odt":
            names = [n for n in ("content.xml",) if n in zf.namelist()]
        else:  # .pptx
            names = sorted(
                n for n in zf.namelist()
                if n.startswith("ppt/slides/slide") and n.endswith(".xml")
            )
        chunks = [_extract_xml_text(zf.read(name)) for name in names]
    return "\n".join(c for c in chunks if c)[:MAX_CONTENT_CHARS], f"zipxml:{ext}"


def _extract_ipynb(path: Path) -> tuple[str, str]:
    nb = json.loads(path.read_text(encoding="utf-8", errors="ignore"))
    chunks: list[str] = []
    for cell in nb.get("cells", []):
        src = cell.get("source", "")
        if isinstance(src, list):
            src = "".join(src)
        if src:
            chunks.append(src)
    return "\n".join(chunks)[:MAX_CONTENT_CHARS], "ipynb"


def extract_text(path: Path) -> tuple[str, str] | None:
    """Return (extracted_text, extractor_name) or None if format is unsupported."""
    ext = path.suffix.lower()
    size = path.stat().st_size

    if ext == ".pdf":
        if size > MAX_DOC_BYTES:
            return None
        return _extract_pdf(path)

    if ext in OFFICE_XML_EXTENSIONS:
        if size > MAX_DOC_BYTES:
            return None
        return _extract_office_xml(path, ext)

    if ext == ".ipynb":
        if size > MAX_PLAIN_TEXT_BYTES:
            return None
        return _extract_ipynb(path)

    if ext in PLAIN_TEXT_EXTENSIONS:
        if size > MAX_PLAIN_TEXT_BYTES:
            return None
        return path.read_text(encoding="utf-8", errors="ignore")[:MAX_CONTENT_CHARS], "text"

    return None


def index_active_files(
    conn: sqlite3.Connection,
    *,
    category: str | None = None,
    ext: str | None = None,
    source_label: str | None = None,
    limit: int | None = None,
    reindex: bool = False,
) -> dict:
    """Incrementally index text of active files into SQLite FTS5."""
    t0 = time.monotonic()
    rows = list_active_files_for_indexing(
        conn,
        category=category,
        ext=ext,
        source_label=source_label,
        limit=limit,
    )

    stats = {
        "scanned": len(rows),
        "indexed": 0,
        "skipped_cached": 0,
        "skipped_unsupported": 0,
        "skipped_missing": 0,
        "errors": 0,
    }

    for row in rows:
        file_id = int(row["id"])
        path = Path(row["current_path"])
        if not path.exists() or not path.is_file():
            conn.execute(
                "UPDATE files SET status = 'deleted_missing', last_seen = ? WHERE id = ? AND status = 'active'",
                (datetime.now().isoformat(timespec="seconds"), file_id),
            )
            remove_file_from_indexes(conn, file_id)
            record_event(conn, "deleted_missing", path, None, row["sha256"], "Missing during FTS5 index")
            stats["skipped_missing"] += 1
            continue

        try:
            st = path.stat()
        except OSError:
            stats["skipped_missing"] += 1
            continue

        if not reindex and is_content_cached(conn, file_id, st.st_size, st.st_mtime):
            stats["skipped_cached"] += 1
            continue

        try:
            extracted = extract_text(path)
        except Exception:
            stats["errors"] += 1
            continue

        if extracted is None:
            stats["skipped_unsupported"] += 1
            continue

        text, extractor = extracted
        upsert_file_content(
            conn,
            file_id=file_id,
            filename=row["original_filename"],
            category=row["category"],
            size_bytes=st.st_size,
            mtime=st.st_mtime,
            extractor=extractor,
            content=text,
        )
        stats["indexed"] += 1
        if stats["indexed"] % 25 == 0:
            conn.commit()

    cleanup_inactive_indexes(conn)
    conn.commit()
    stats["elapsed"] = time.monotonic() - t0
    return stats


"""Document ingestion: load PDF / DOCX / TXT / MD files and split them into chunks."""
from __future__ import annotations

import hashlib
import logging
import re
from pathlib import Path
from typing import Iterable, List

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from .config import Settings, get_settings

log = logging.getLogger(__name__)
SUPPORTED = {".pdf", ".txt", ".md", ".docx"}


def _clean(text: str) -> str:
    text = text.replace("\x00", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def load_file(path: Path) -> List[Document]:
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        from pypdf import PdfReader

        reader = PdfReader(str(path))
        return [
            Document(page_content=_clean(page.extract_text() or ""), metadata={"source": path.name, "page": i + 1})
            for i, page in enumerate(reader.pages)
            if (page.extract_text() or "").strip()
        ]
    if suffix == ".docx":
        import docx  # python-docx

        text = "\n".join(p.text for p in docx.Document(str(path)).paragraphs)
        return [Document(page_content=_clean(text), metadata={"source": path.name, "page": 1})]
    if suffix in {".txt", ".md"}:
        text = path.read_text(encoding="utf-8", errors="ignore")
        return [Document(page_content=_clean(text), metadata={"source": path.name, "page": 1})]
    raise ValueError(f"Unsupported file type: {path.suffix}")


def load_directory(directory: Path) -> List[Document]:
    docs: List[Document] = []
    for path in sorted(Path(directory).rglob("*")):
        if path.is_file() and path.suffix.lower() in SUPPORTED:
            try:
                docs.extend(load_file(path))
            except Exception as exc:
                log.warning("Skipping %s: %s", path.name, exc)
    return docs


def split_documents(docs: Iterable[Document], settings: Settings | None = None) -> List[Document]:
    """Split into overlapping chunks and attach stable chunk ids for citations."""
    s = settings or get_settings()
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=s.chunk_size,
        chunk_overlap=s.chunk_overlap,
        separators=["\n## ", "\n### ", "\n\n", "\n", ". ", " "],
    )
    chunks = splitter.split_documents(list(docs))
    seen, unique = set(), []
    for i, chunk in enumerate(chunks):
        digest = hashlib.md5(chunk.page_content.encode()).hexdigest()
        if digest in seen:  # de-duplicate repeated boilerplate
            continue
        seen.add(digest)
        chunk.metadata["chunk_id"] = f"{chunk.metadata.get('source', 'doc')}#{i}"
        unique.append(chunk)
    return unique

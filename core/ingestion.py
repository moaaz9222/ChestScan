"""PDF ingestion, text cleaning, and semantic sentence-aware chunking pipeline."""

import json
import logging
import re
from pathlib import Path
from typing import List

from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader
from langchain_core.documents import Document

log = logging.getLogger(__name__)

try:
    import spacy

    _NLP = spacy.load("en_core_web_sm")
except Exception:
    _NLP = None


def _split_sentences(text: str) -> List[str]:
    """Split text into sentences using spaCy when available, else regex fallback."""
    if _NLP is not None:
        doc = _NLP(text)
        return [s.text.strip() for s in doc.sents if s.text.strip()]
    parts = re.split(r"(?<=[.!?])\s+", text)
    return [p.strip() for p in parts if p.strip()]


def clean_medical_text(text: str) -> str:
    """Strip page numbers, figure captions, and short boilerplate fragments."""
    text = re.sub(r"\n\s*\d+\s*\n", "\n", text)
    text = re.sub(r"\b(Fig|Figure|Table)\s*\d+[^\n]*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s+", " ", text).strip()
    sentences = [s for s in _split_sentences(text) if len(s) > 20]
    return " ".join(sentences)


def is_valid_section(doc: Document) -> bool:
    """Filter out short index, bibliography, and table-of-contents pages."""
    blacklist = {"references", "bibliography", "index", "contents", "acknowledgements"}
    content_lower = doc.page_content.lower()
    has_noise = any(word in content_lower for word in blacklist)
    if has_noise and len(content_lower) <= 500:
        return False
    return True


def semantic_chunk(text: str, max_words: int = 400, overlap_sents: int = 1) -> List[str]:
    """Group sentences into overlapping chunks capped by word count."""
    sentences = [s for s in _split_sentences(text) if len(s) > 15]
    chunks: List[str] = []
    current: List[str] = []
    current_len = 0

    for sent in sentences:
        sent_len = len(sent.split())
        if current_len + sent_len > max_words and current:
            chunks.append(" ".join(current))
            current = current[-overlap_sents:] if overlap_sents else []
            current_len = sum(len(s.split()) for s in current)
        current.append(sent)
        current_len += sent_len

    if current:
        chunks.append(" ".join(current))
    return chunks


def build_chunks_from_pdfs(data_dir: Path, output_file: Path) -> int:
    """Parse PDFs in data_dir, clean/chunk text, and write JSON chunks to output_file."""
    log.info("Loading radiology PDFs from %s ...", data_dir)
    loader = DirectoryLoader(str(data_dir), glob="**/*.pdf", loader_cls=PyPDFLoader)
    raw_docs = loader.load()

    cleaned_docs: List[Document] = []
    for doc in raw_docs:
        if not is_valid_section(doc):
            continue
        cleaned = clean_medical_text(doc.page_content)
        if len(cleaned) > 100:
            cleaned_docs.append(Document(page_content=cleaned, metadata=doc.metadata))

    final_chunks = []
    for doc in cleaned_docs:
        for chunk_text in semantic_chunk(doc.page_content):
            if len(chunk_text.split()) > 20:
                final_chunks.append({"content": chunk_text, "metadata": doc.metadata})

    output_file.parent.mkdir(parents=True, exist_ok=True)
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(final_chunks, f, ensure_ascii=False, indent=2)

    return len(final_chunks)

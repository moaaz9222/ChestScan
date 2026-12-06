"""Two-stage Medical RAG engine: PubMedBERT + FAISS retrieval, CrossEncoder reranking, and safety gate."""

import json
import logging
import os
import shutil
from pathlib import Path
from typing import Dict, List, Optional

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from sentence_transformers import CrossEncoder
from transformers import logging as hf_logging

from core.config import (
    CHUNKS_JSON_PATH,
    EMBEDDING_MODEL_NAME,
    MEDICAL_SYNONYMS,
    RERANKER_MODEL_NAME,
    VECTOR_INDEX_DIR,
)
from core.llm_client import generate_llm_response

hf_logging.set_verbosity_error()
log = logging.getLogger(__name__)

CANONICAL_REFUSAL = "I do not have further information based on the available context."

_embeddings: Optional[HuggingFaceEmbeddings] = None
_reranker: Optional[CrossEncoder] = None
_vector_store: Optional[FAISS] = None


def get_embeddings() -> HuggingFaceEmbeddings:
    """Return singleton PubMedBERT embeddings configured for cosine similarity."""
    global _embeddings
    if _embeddings is None:
        log.info("Loading embedding model: %s", EMBEDDING_MODEL_NAME)
        _embeddings = HuggingFaceEmbeddings(
            model_name=EMBEDDING_MODEL_NAME,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )
    return _embeddings


def get_reranker() -> CrossEncoder:
    """Return singleton CrossEncoder reranker model."""
    global _reranker
    if _reranker is None:
        log.info("Loading CrossEncoder reranker: %s", RERANKER_MODEL_NAME)
        _reranker = CrossEncoder(RERANKER_MODEL_NAME)
    return _reranker


def build_vector_store(
    chunks_path: Path = CHUNKS_JSON_PATH,
    index_dir: Path = VECTOR_INDEX_DIR,
) -> FAISS:
    """Build and persist a FAISS vector index from pre-chunked radiology JSON."""
    with open(chunks_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    documents = [
        Document(page_content=item["content"], metadata=item.get("metadata", {}))
        for item in data
    ]
    embeddings = get_embeddings()
    if index_dir.is_dir():
        shutil.rmtree(index_dir)
    index_dir.mkdir(parents=True, exist_ok=True)

    store = FAISS.from_documents(documents, embeddings)
    store.save_local(str(index_dir))
    return store


def load_or_build_vector_store(
    index_dir: Path = VECTOR_INDEX_DIR,
    chunks_path: Path = CHUNKS_JSON_PATH,
) -> FAISS:
    """Load the persisted FAISS store, rebuilding automatically if missing or incompatible."""
    global _vector_store
    if _vector_store is not None:
        return _vector_store

    embeddings = get_embeddings()
    if (index_dir / "index.faiss").exists() and (index_dir / "index.pkl").exists():
        try:
            _vector_store = FAISS.load_local(
                str(index_dir),
                embeddings,
                allow_dangerous_deserialization=True,
            )
            return _vector_store
        except Exception as exc:
            log.warning("Existing FAISS index could not be loaded (%s); rebuilding from chunks.json...", exc)

    _vector_store = build_vector_store(chunks_path=chunks_path, index_dir=index_dir)
    return _vector_store


def expand_query(query: str) -> str:
    """Append domain-specific radiology synonyms to improve dense retrieval recall."""
    extras: List[str] = []
    lower = query.lower()
    for term, synonyms in MEDICAL_SYNONYMS.items():
        if term in lower:
            extras.extend(synonyms)
    if "pneumonia" in lower and "viral" not in lower:
        extras.append("viral pneumonia")
    if "opacity" in lower:
        extras.append("lung opacity infiltrates")

    if extras:
        return f"{query} {' '.join(sorted(set(extras)))}"
    return query


def retrieve_and_rank(query: str, vector_store: FAISS, k: int = 10) -> List[Dict]:
    """Retrieve top-k FAISS candidates and score/sort with CrossEncoder."""
    docs = vector_store.similarity_search(query, k=k)
    if not docs:
        return []
    pairs = [[query, d.page_content] for d in docs]
    reranker = get_reranker()
    scores = reranker.predict(pairs)
    ranked = sorted(zip(scores, docs), key=lambda item: float(item[0]), reverse=True)
    return [
        {
            "content": d.page_content,
            "source": d.metadata.get("source", "unknown"),
            "score": float(s),
        }
        for s, d in ranked[:5]
    ]


def answer_medical_query(query: str, vector_store: Optional[FAISS] = None) -> Dict:
    """Execute full RAG pipeline with composite refusal gate and structured citations."""
    store = vector_store if vector_store is not None else load_or_build_vector_store()
    expanded = expand_query(query)
    ranked_chunks = retrieve_and_rank(expanded, store, k=10)

    if not ranked_chunks:
        return {
            "answer": CANONICAL_REFUSAL,
            "expanded_query": expanded,
            "is_refusal": True,
            "safety_status": "refused_low_evidence",
            "top_rerank_score": -99.0,
            "citations": [],
        }

    scores = [c["score"] for c in ranked_chunks]
    top_score = float(scores[0])
    avg_score = float(sum(scores) / len(scores))

    top_chunks = ranked_chunks[:3]
    citations = [
        {
            "source": os.path.basename(str(c["source"])),
            "score": round(float(c["score"]), 3),
            "excerpt": c["content"],
        }
        for c in top_chunks
    ]

    # Composite Safety Refusal Gate on cross-encoder logit scores
    if top_score < -20.0 or (top_score < -15.0 and avg_score < -25.0):
        log.warning("Safety Gate refused query due to weak evidence (top=%.2f, avg=%.2f)", top_score, avg_score)
        return {
            "answer": CANONICAL_REFUSAL,
            "expanded_query": expanded,
            "is_refusal": True,
            "safety_status": "refused_low_evidence",
            "top_rerank_score": round(top_score, 3),
            "citations": citations,
        }

    context = "\n\n".join(
        f"[Source: {os.path.basename(str(c['source']))}]\n{c['content']}"
        for c in top_chunks
    )
    prompt = f"""You are a professional medical AI assistant specialized in thoracic radiology.
Answer the user's question clearly and accurately using ONLY the medical context below.
CRITICAL RULES:
1. Do not hallucinate.
2. If the context does not contain enough information to answer the question (for example, questions outside chest radiology, or treatment/antibiotic/chemotherapy regimens not present in the text), refuse by saying: "{CANONICAL_REFUSAL}"
3. Do not invent or recommend treatments unless they are explicitly stated in the context.

Medical Context:
{context}

Question: {query}
Answer:"""

    answer = generate_llm_response(prompt)
    is_refusal = CANONICAL_REFUSAL.lower() in answer.lower()
    safety_status = "refused_safety_gate" if is_refusal else "grounded"

    return {
        "answer": answer,
        "expanded_query": expanded,
        "is_refusal": is_refusal,
        "safety_status": safety_status,
        "top_rerank_score": round(top_score, 3),
        "citations": citations,
    }

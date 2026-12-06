"""Multimodal orchestrator routing X-ray images to CNN+Grad-CAM+RAG and text queries to RAG."""

import logging
import time
from typing import Dict

from core.rag_engine import answer_medical_query, load_or_build_vector_store
from core.vision import ThoracicClassifier

log = logging.getLogger(__name__)


class ChestScanAgent:
    """Central coordinator unifying thoracic CV diagnostics and literature-grounded RAG."""

    def __init__(self) -> None:
        log.info("Initializing ChestScanAgent...")
        self.classifier = ThoracicClassifier()
        self.vector_store = load_or_build_vector_store()
        log.info("ChestScanAgent initialization complete.")

    def analyze_image(self, image_path: str) -> Dict:
        """Run CNN classification, generate Grad-CAM overlay, and fetch grounded medical context."""
        t0 = time.perf_counter()
        vision_res = self.classifier.analyze(image_path, generate_heatmap=True)
        display_label = vision_res["display_diagnosis"]

        clinical_query = (
            f"Explain {display_label} in the context of a chest X-ray, "
            "including definition, causes, and related imaging characteristics."
        )
        try:
            rag_res = answer_medical_query(clinical_query, vector_store=self.vector_store)
        except Exception as exc:
            log.error("RAG generation failed after CNN inference: %s", exc)
            rag_res = {
                "answer": f"Clinical explanation temporarily unavailable: {exc}",
                "expanded_query": clinical_query,
                "is_refusal": False,
                "safety_status": "provider_error",
                "top_rerank_score": 0.0,
                "citations": [],
            }

        total_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        return {
            **vision_res,
            "explanation": rag_res["answer"],
            "is_refusal": rag_res["is_refusal"],
            "safety_status": rag_res["safety_status"],
            "top_rerank_score": rag_res["top_rerank_score"],
            "citations": rag_res["citations"],
            "total_ms": total_ms,
        }

    def ask_question(self, query: str) -> Dict:
        """Answer a radiology text question via the guarded RAG pipeline."""
        t0 = time.perf_counter()
        rag_res = answer_medical_query(query, vector_store=self.vector_store)
        rag_res["latency_ms"] = round((time.perf_counter() - t0) * 1000.0, 1)
        return rag_res

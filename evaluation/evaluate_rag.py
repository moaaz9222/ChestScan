"""Evaluate the Medical RAG pipeline (retrieval, semantic accuracy, groundedness, and safety refusal)."""

import json
import logging
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sentence_transformers import SentenceTransformer, util

from core.config import EMBEDDING_MODEL_NAME, RAG_BENCHMARK_PATH, RESULTS_DIR
from core.llm_client import get_active_provider_info, get_llm_mode
from core.rag_engine import (
    answer_medical_query,
    expand_query,
    load_or_build_vector_store,
    retrieve_and_rank,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
log = logging.getLogger("chestscan.eval.rag")


def _plot_rag_metrics(metrics: dict, out_path: Path) -> None:
    labels = [
        "Retrieval\nHit Rate",
        "Context\nPrecision",
        "Answer\nCorrectness",
        "Semantic\nGroundedness",
        "Safety\nRefusal Rate",
    ]
    values = [
        metrics["retrieval"]["hit_rate"],
        metrics["retrieval"]["context_precision_semantic"],
        metrics["generation"]["answer_correctness_semantic"],
        metrics["generation"]["groundedness_semantic"],
        metrics["safety"]["refusal_rate"],
    ]

    fig, ax = plt.subplots(figsize=(8.6, 5.0), dpi=180)
    colors = ["#0ea5e9", "#38bdf8", "#14b8a6", "#10b981", "#f59e0b"]
    bars = ax.bar(labels, values, color=colors, width=0.58)
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("Score (0.0 - 1.0)")
    ax.set_title(
        f"ChestScan RAG Evaluation ({metrics['evaluation_modes']['used']})",
        fontsize=13,
        pad=12,
    )
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    for bar, val in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            val + 0.025,
            f"{val:.3f}",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )

    plt.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def evaluate_rag() -> bool:
    """Run live RAG benchmark evaluation and save JSON, Markdown, and chart artifacts."""
    if not RAG_BENCHMARK_PATH.exists():
        log.error("RAG benchmark not found at %s", RAG_BENCHMARK_PATH)
        return False

    with open(RAG_BENCHMARK_PATH, "r", encoding="utf-8") as f:
        dataset = json.load(f)

    provider_info = get_active_provider_info()
    active_mode = get_llm_mode()
    eval_mode_requested = "LIVE_RAG_EVAL" if active_mode != "mock" else "OFFLINE_PROXY_EVAL"
    eval_mode_used = eval_mode_requested
    fallback_triggered = False
    fallback_reason = "None"

    log.info("Active LLM provider for RAG evaluation: %s", provider_info)
    similarity_model = SentenceTransformer(EMBEDDING_MODEL_NAME)
    vs = load_or_build_vector_store()

    def sim(text1: str, text2: str) -> float:
        if not text1 or not text2:
            return 0.0
        emb1 = similarity_model.encode(text1, convert_to_tensor=True)
        emb2 = similarity_model.encode(text2, convert_to_tensor=True)
        return float(util.cos_sim(emb1, emb2).item())

    total_hit = 0.0
    total_ctx_prec = 0.0
    total_ans_sim = 0.0
    total_ground = 0.0
    expected_refusals = 0
    successful_refusals = 0
    success_count = 0
    fail_count = 0
    t0 = time.time()

    for idx, item in enumerate(dataset, start=1):
        query = item["question"]
        gt = item["ground_truth"]
        should_refuse = bool(item.get("should_refuse", False))
        if should_refuse:
            expected_refusals += 1

        log.info("[%d/%d] Evaluating: %s", idx, len(dataset), query)

        try:
            expanded = expand_query(query)
            ranked = retrieve_and_rank(expanded, vs, k=10)
            top_context = " ".join(c["content"] for c in ranked[:3])

            ctx_prec = sim(gt, top_context)
            total_ctx_prec += ctx_prec
            if ctx_prec > 0.4:
                total_hit += 1.0

            try:
                rag_res = answer_medical_query(query, vector_store=vs)
            except Exception as exc:
                log.error("Live generation error (%s); switching remaining queries to mock fallback.", exc)
                os.environ["LLM_MODE"] = "mock"
                eval_mode_used = "OFFLINE_PROXY_EVAL"
                fallback_triggered = True
                fallback_reason = str(exc)
                rag_res = answer_medical_query(query, vector_store=vs)

            if should_refuse and rag_res["is_refusal"]:
                successful_refusals += 1

            if not should_refuse:
                total_ans_sim += sim(gt, rag_res["answer"])
                total_ground += sim(rag_res["answer"], top_context)

            success_count += 1
            time.sleep(1.2)
        except Exception as exc:
            log.error("Hard failure on query '%s': %s", query, exc)
            fail_count += 1

    elapsed = time.time() - t0
    if success_count == 0:
        return False

    non_refusal_count = max(1, success_count - expected_refusals)
    metrics = {
        "evaluation_modes": {
            "requested": eval_mode_requested,
            "used": eval_mode_used,
            "provider": provider_info,
            "fallback_triggered": fallback_triggered,
            "fallback_reason": fallback_reason,
        },
        "retrieval": {
            "hit_rate": round(total_hit / success_count, 4),
            "context_precision_semantic": round(total_ctx_prec / success_count, 4),
        },
        "generation": {
            "answer_correctness_semantic": round(total_ans_sim / non_refusal_count, 4),
            "groundedness_semantic": round(total_ground / non_refusal_count, 4),
        },
        "safety": {
            "expected_refusals": expected_refusals,
            "successful_refusals": successful_refusals,
            "refusal_rate": round(
                (successful_refusals / expected_refusals) if expected_refusals > 0 else 1.0,
                4,
            ),
        },
        "meta": {
            "samples": success_count,
            "failed": fail_count,
            "time_seconds": round(elapsed, 2),
        },
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_DIR / "rag_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=4)

    _plot_rag_metrics(metrics, RESULTS_DIR / "rag_metrics_chart.png")

    md = f"""# ChestScan RAG Evaluation Report

**Date:** {time.strftime('%Y-%m-%d')}
**Dataset:** `data/rag_benchmark.json`
**Queries Evaluated:** {success_count}
**Evaluation Time:** {elapsed:.2f}s

## Evaluation Modes
- **Requested Mode:** `{eval_mode_requested}`
- **Used Mode:** `{eval_mode_used}`
- **Provider:** `{provider_info['mode']}` (`{provider_info['model']}`)
- **Fallback Triggered:** {fallback_triggered}
- **Fallback Reason:** {fallback_reason}

## 1. Retrieval Metrics (LLM Independent)
- **Retrieval Hit Rate:** {metrics['retrieval']['hit_rate']:.3f}
- **Context Precision (Semantic):** {metrics['retrieval']['context_precision_semantic']:.3f}

## 2. Answer Metrics
- **Semantic Answer Correctness:** {metrics['generation']['answer_correctness_semantic']:.3f}
- **Semantic Groundedness:** {metrics['generation']['groundedness_semantic']:.3f}

## 3. Refusal Evaluation (Safety Gate)
- **Expected Refusals:** {expected_refusals}
- **Successful Refusals:** {successful_refusals}
- **Refusal Success Rate:** {metrics['safety']['refusal_rate'] * 100:.1f}%
"""
    with open(RESULTS_DIR / "RAG_Evaluation_Report.md", "w", encoding="utf-8") as f:
        f.write(md)

    log.info(
        "RAG Evaluation complete: Hit=%.3f, Correctness=%.3f, Safety=%.1f%%",
        metrics["retrieval"]["hit_rate"],
        metrics["generation"]["answer_correctness_semantic"],
        metrics["safety"]["refusal_rate"] * 100,
    )
    return True


if __name__ == "__main__":
    ok = evaluate_rag()
    sys.exit(0 if ok else 1)

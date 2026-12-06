# ChestScan RAG Evaluation Report

**Date:** 2026-12-06
**Dataset:** `data/rag_benchmark.json`
**Queries Evaluated:** 18
**Evaluation Time:** 328.97s

## Evaluation Modes
- **Requested Mode:** `LIVE_RAG_EVAL`
- **Used Mode:** `LIVE_RAG_EVAL`
- **Provider:** `groq` (`openai/gpt-oss-120b`)
- **Fallback Triggered:** False
- **Fallback Reason:** None

## 1. Retrieval Metrics (LLM Independent)
- **Retrieval Hit Rate:** 1.000
- **Context Precision (Semantic):** 0.975

## 2. Answer Metrics
- **Semantic Answer Correctness:** 0.980
- **Semantic Groundedness:** 0.991

## 3. Refusal Evaluation (Safety Gate)
- **Expected Refusals:** 3
- **Successful Refusals:** 3
- **Refusal Success Rate:** 100.0%

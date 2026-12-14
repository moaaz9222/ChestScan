"""FastAPI backend and custom clinical web workstation entrypoint for ChestScan."""

import json
import logging
import os
import shutil
import sys
import tempfile
import threading
from pathlib import Path
from typing import List, Optional

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from core.config import (
    CHUNKS_JSON_PATH,
    CLASSES,
    DISPLAY_NAMES,
    ENSEMBLE_METRICS_PATH,
    GRADCAM_DIR,
    MODEL_PATH,
    RESULTS_DIR,
    SAMPLE_XRAYS_DIR,
    VECTOR_INDEX_DIR,
    WEB_DIR,
)
from core.llm_client import get_active_provider_info
from core.orchestrator import ChestScanAgent
from core.vision import detect_available_vision_backend

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
log = logging.getLogger("chestscan.api")

GRADCAM_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI(
    title="ChestScan",
    description="Multimodal Thoracic Radiology Diagnostic & Evidence-Grounded Clinical Assistant",
    version="1.0.0",
)

app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")
app.mount("/samples", StaticFiles(directory=str(SAMPLE_XRAYS_DIR)), name="samples")
app.mount("/results", StaticFiles(directory=str(RESULTS_DIR)), name="results")

_agent_lock = threading.Lock()
_agent: Optional[ChestScanAgent] = None


def get_agent() -> ChestScanAgent:
    """Thread-safe lazy singleton initializer for ChestScanAgent."""
    global _agent
    if _agent is None:
        with _agent_lock:
            if _agent is None:
                _agent = ChestScanAgent()
    return _agent


class ChatRequest(BaseModel):
    query: str


@app.get("/")
async def index() -> FileResponse:
    """Serve the custom clinical workstation UI."""
    return FileResponse(WEB_DIR / "index.html")


@app.get("/api/health")
async def health():
    """Return system readiness, vector corpus metadata, and active LLM provider info."""
    chunk_count = 0
    if CHUNKS_JSON_PATH.exists():
        try:
            with open(CHUNKS_JSON_PATH, "r", encoding="utf-8") as f:
                chunk_count = len(json.load(f))
        except Exception:
            chunk_count = 0

    vision_info = detect_available_vision_backend()
    return {
        "status": "online",
        "app": "ChestScan",
        "cnn_model_ready": vision_info["ready"],
        "vision_backend": vision_info,
        "faiss_index_ready": (VECTOR_INDEX_DIR / "index.faiss").exists(),
        "chunks_count": chunk_count,
        "llm": get_active_provider_info(),
        "agent_loaded": _agent is not None,
    }


@app.get("/api/samples")
async def list_samples():
    """Return 8 curated sample Chest X-rays (2 per class) for 1-click live verification."""
    if not SAMPLE_XRAYS_DIR.exists():
        return {"samples": []}

    all_files = sorted(f.name for f in SAMPLE_XRAYS_DIR.iterdir() if f.suffix.lower() in {".png", ".jpg", ".jpeg"})
    curated: List[dict] = []

    prefixes = {
        "COVID": "COVID-",
        "Lung_Opacity": "Lung_Opacity-",
        "Normal": "Normal-",
        "Viral Pneumonia": "Viral Pneumonia-",
    }

    for cls_name in CLASSES:
        prefix = prefixes[cls_name]
        matches = [name for name in all_files if name.startswith(prefix)][:2]
        for fname in matches:
            curated.append(
                {
                    "filename": fname,
                    "label": cls_name,
                    "display_label": DISPLAY_NAMES.get(cls_name, cls_name),
                    "url": f"/samples/{fname}",
                }
            )

    return {"samples": curated}


@app.post("/api/analyze-xray")
async def analyze_xray(
    file: Optional[UploadFile] = File(None),
    sample_name: Optional[str] = Form(None),
):
    """Classify an uploaded or sample chest X-ray, generate Grad-CAM, and explain via RAG."""
    if sample_name:
        safe_name = Path(sample_name).name
        target_path = SAMPLE_XRAYS_DIR / safe_name
        if not target_path.exists():
            raise HTTPException(status_code=404, detail=f"Sample image '{safe_name}' not found.")

        result = get_agent().analyze_image(str(target_path))
        gradcam_url = (
            f"/static/gradcam_cache/{result['gradcam_filename']}"
            if result.get("gradcam_filename")
            else None
        )
        return {
            **result,
            "original_url": f"/samples/{safe_name}",
            "gradcam_url": gradcam_url,
            "source_name": safe_name,
        }

    if file is None:
        raise HTTPException(status_code=400, detail="Provide either an image file or sample_name.")

    ext = Path(file.filename or "upload.png").suffix.lower()
    if ext not in {".png", ".jpg", ".jpeg", ".webp", ".bmp"}:
        if not (file.content_type and file.content_type.startswith("image/")):
            raise HTTPException(status_code=400, detail="Invalid file type. Please upload a valid image.")
        ext = ".png"

    with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp:
        shutil.copyfileobj(file.file, tmp)
        tmp_path = tmp.name

    try:
        result = get_agent().analyze_image(tmp_path)
        gradcam_url = (
            f"/static/gradcam_cache/{result['gradcam_filename']}"
            if result.get("gradcam_filename")
            else None
        )
        return {
            **result,
            "original_url": None,
            "gradcam_url": gradcam_url,
            "source_name": file.filename or "uploaded_xray.png",
        }
    except Exception as exc:
        log.exception("X-ray analysis failed")
        raise HTTPException(status_code=500, detail=f"X-ray analysis failed: {exc}")
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


@app.post("/api/chat")
async def chat_medical(request: ChatRequest):
    """Answer a thoracic radiology question using the evidence-grounded RAG pipeline."""
    query = request.query.strip()
    if not query:
        raise HTTPException(status_code=400, detail="Query cannot be empty.")

    try:
        return get_agent().ask_question(query)
    except Exception as exc:
        log.exception("Medical chat query failed")
        raise HTTPException(status_code=500, detail=f"Medical chat failed: {exc}")


@app.get("/api/metrics")
async def get_metrics():
    """Return latest saved CNN and RAG evaluation JSON metrics and chart availability."""
    cnn_data = None
    rag_data = None
    ensemble_data = None

    cnn_file = RESULTS_DIR / "cnn_metrics.json"
    rag_file = RESULTS_DIR / "rag_metrics.json"

    if cnn_file.exists():
        with open(cnn_file, "r", encoding="utf-8") as f:
            cnn_data = json.load(f)

    if rag_file.exists():
        with open(rag_file, "r", encoding="utf-8") as f:
            rag_data = json.load(f)

    if ENSEMBLE_METRICS_PATH.exists():
        with open(ENSEMBLE_METRICS_PATH, "r", encoding="utf-8") as f:
            ensemble_data = json.load(f)

    plots = {
        "ensemble_confusion_matrix": "/results/ensemble_confusion_matrix.png"
        if (RESULTS_DIR / "ensemble_confusion_matrix.png").exists()
        else None,
        "ensemble_ablation_roc": "/results/ensemble_ablation_roc.png"
        if (RESULTS_DIR / "ensemble_ablation_roc.png").exists()
        else None,
        "confusion_matrix": "/results/confusion_matrix.png"
        if (RESULTS_DIR / "confusion_matrix.png").exists()
        else None,
        "per_class_metrics": "/results/per_class_metrics.png"
        if (RESULTS_DIR / "per_class_metrics.png").exists()
        else None,
        "rag_metrics_chart": "/results/rag_metrics_chart.png"
        if (RESULTS_DIR / "rag_metrics_chart.png").exists()
        else None,
    }

    return {"cnn": cnn_data, "ensemble": ensemble_data, "rag": rag_data, "plots": plots}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=False)

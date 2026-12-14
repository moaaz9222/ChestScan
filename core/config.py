"""Central configuration, filesystem paths, and model constants for ChestScan."""

import os
from pathlib import Path

# Prevent OpenMP runtime conflicts on Windows when loading PyTorch + FAISS together.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
WEB_DIR = BASE_DIR / "web"

# Use workspace-local HuggingFace cache if present so C: drive stays clean.
LOCAL_HF_CACHE = BASE_DIR.parent / ".hf_cache"
if LOCAL_HF_CACHE.exists():
    os.environ.setdefault("HF_HOME", str(LOCAL_HF_CACHE))

MODEL_PATH = MODELS_DIR / "best_resnet50.pth"
CONVNEXT_MODEL_PATH = MODELS_DIR / "best_convnextv2_base.pth"
DENSENET_MODEL_PATH = MODELS_DIR / "best_densenet201.pth"
ENSEMBLE_METRICS_PATH = BASE_DIR / "evaluation" / "results" / "ensemble_test_metrics.json"
ENSEMBLE_IMG_SIZE = 288
ENSEMBLE_WEIGHTS = {"convnextv2_base": 0.40, "densenet201": 0.60}
ENSEMBLE_TEMPERATURES = {"convnextv2_base": 0.8789, "densenet201": 0.7783}
CHUNKS_JSON_PATH = DATA_DIR / "chunks.json"
VECTOR_INDEX_DIR = DATA_DIR / "vector_index"
SAMPLE_XRAYS_DIR = DATA_DIR / "sample_xrays"
KNOWLEDGE_PDFS_DIR = DATA_DIR / "knowledge_pdfs"
EVAL_DATASET_PATH = DATA_DIR / "evaluation_dataset.json"
RAG_BENCHMARK_PATH = DATA_DIR / "rag_benchmark.json"
GRADCAM_DIR = WEB_DIR / "gradcam_cache"
RESULTS_DIR = BASE_DIR / "evaluation" / "results"

CLASSES = ["COVID", "Lung_Opacity", "Normal", "Viral Pneumonia"]
DISPLAY_NAMES = {
    "COVID": "COVID-19",
    "Lung_Opacity": "Lung Opacity",
    "Normal": "Normal",
    "Viral Pneumonia": "Viral Pneumonia",
}

EMBEDDING_MODEL_NAME = "microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract-fulltext"
RERANKER_MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"

MEDICAL_SYNONYMS = {
    "pneumonia": ["lung infection", "consolidation", "infiltrates"],
    "x-ray": ["radiograph", "chest film", "CXR", "chest radiograph"],
    "covid": ["COVID-19", "SARS-CoV-2", "ground-glass opacities"],
    "opacity": ["lung opacity", "hazy opacity", "infiltrates"],
    "viral pneumonia": ["viral lung infection", "interstitial infiltrates"],
}

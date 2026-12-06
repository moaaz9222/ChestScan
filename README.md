# ChestScan

**Multimodal Thoracic Radiology Diagnostic & Evidence-Grounded Clinical Assistant**

ChestScan combines a fine-tuned **ResNet50** chest X-ray classifier (with **Grad-CAM** spatial explainability) and a two-stage **Retrieval-Augmented Generation (RAG)** pipeline (**PubMedBERT + FAISS + CrossEncoder + Composite Safety Refusal Gate**) inside a custom **FastAPI** clinical workstation UI.

---

## Application Preview

![ChestScan Chest X-Ray Diagnostics & Grad-CAM Workstation](assets/chestscan_diagnostics.png)

---

## Architecture

```mermaid
flowchart LR
    U[Clinician / Web UI] -->|Upload X-Ray or Sample| API[FastAPI Backend]
    U -->|Medical Question| API
    API --> ORCH[ChestScanAgent Orchestrator]
    ORCH -->|Image| CV[ResNet50 Classifier + Grad-CAM]
    CV -->|Diagnosis + Probabilities + Heatmap| ORCH
    ORCH -->|Auto-Query or Direct Question| RET[PubMedBERT + FAISS Top-10]
    RET --> RR[MS-MARCO CrossEncoder Top-3]
    RR --> GATE{Composite Safety Refusal Gate}
    GATE -->|Weak Evidence| REF[Canonical Refusal]
    GATE -->|Grounded Context| LLM[Multi-Provider LLM: Groq / Gemini / HF / Ollama]
    LLM --> UI[Clinical Dashboard + Citations]
    REF --> UI
```

---

## Key Capabilities

1. **Thoracic Chest X-Ray Diagnostics (`core/vision.py`)**
   - Classifies radiographs into **4 clinical categories**: `COVID`, `Lung_Opacity`, `Normal`, and `Viral Pneumonia`.
   - Generates **Grad-CAM** overlays hooked on `layer4[-1].conv3` so clinicians can inspect the exact lung regions driving the prediction.
   - Outputs calibrated softmax probabilities across all 4 classes alongside inference latency.
2. **Evidence-Grounded Medical RAG (`core/rag_engine.py`)**
   - Semantic chunking over curated thoracic radiology textbooks and clinical PDFs (`data/chunks.json`).
   - Dense retrieval using `microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract-fulltext` + `FAISS`, followed by `cross-encoder/ms-marco-MiniLM-L-6-v2` reranking.
   - **Composite Safety Refusal Gate**: Rejects out-of-scope clinical treatment/management queries or low-confidence retrievals with `"I do not have further information based on the available context."` to prevent medical hallucinations.
   - Multi-provider LLM client (`core/llm_client.py`) supporting **Groq** (`openai/gpt-oss-120b` primary with automatic fallback), **Gemini**, **Hugging Face Inference API**, **Ollama**, and **Mock** mode.
3. **Custom Clinical Web Workstation (`app.py` + `web/`)**
   - Side-by-side Original X-Ray & Grad-CAM viewer, 1-click sample test strip, 4-class differential probability bars, expandable source citations, interactive RAG Q&A with a live safety-gate tester, and a Benchmarks dashboard.

---

## Verified Benchmark Results

### Computer Vision — Full Dataset Held-Out Test Set (`notebooks/01_CNN_EDA_and_Training.ipynb`, n = 3,175 of 21,165 radiographs)
| Metric | Score |
|---|---|
| **Test Accuracy** | **93.83%** |
| **Macro Avg F1-Score** | **94.40%** |
| **Weighted Avg F1-Score** | **93.79%** |

### Computer Vision — Standalone Deployment Suite (`evaluation/evaluate_cnn.py`, n = 100 stratified radiographs)
| Metric | Score |
|---|---|
| **Overall Accuracy** | **98.00%** |
| **Weighted Precision** | **98.08%** |
| **Weighted Recall** | **98.00%** |
| **Weighted F1-Score** | **97.98%** |

### Medical RAG (`evaluation/evaluate_rag.py`, `LIVE_RAG_EVAL` via Groq `openai/gpt-oss-120b`, n = 18 queries)
| Metric | Score |
|---|---|
| **Retrieval Hit Rate** | **1.000 (100.0%)** |
| **Context Precision (Semantic)** | **0.975** |
| **Semantic Answer Correctness** | **0.980** |
| **Semantic Groundedness** | **0.991** |
| **Safety Refusal Rate (Out-of-Scope)** | **100.0% (3 / 3)** |

---

## Project Structure

```text
ChestScan/
├── app.py                  # FastAPI server & API endpoints
├── run.bat                 # Windows one-click launcher
├── requirements.txt        # Python 3.10–3.13 dependencies
├── .env.example            # Environment variable template
├── core/
│   ├── config.py           # Paths, class labels, synonyms, model IDs
│   ├── vision.py           # ResNet50 inference & Grad-CAM overlay generation
│   ├── ingestion.py        # PDF cleaning & sentence-aware semantic chunking
│   ├── rag_engine.py       # PubMedBERT + FAISS + CrossEncoder + Safety Gate
│   ├── llm_client.py       # Groq / Gemini / HF / Ollama / Mock client
│   └── orchestrator.py     # Multimodal ChestScanAgent router
├── web/                    # Custom HTML/CSS/JS clinical workstation UI
├── notebooks/
│   ├── 01_CNN_EDA_and_Training.ipynb      # EDA, Augmentation, Fine-Tuning, ROC/AUC & Grad-CAM
│   └── 02_RAG_Pipeline_and_Evaluation.ipynb # Chunking, PCA embeddings, Reranking & Safety eval
├── evaluation/
│   ├── evaluate_cnn.py     # CNN evaluation + confusion matrix & per-class plots
│   ├── evaluate_rag.py     # Live RAG benchmark evaluation + summary chart
│   └── results/            # Saved JSON metrics, Markdown reports, and PNG plots
├── models/
│   └── best_resnet50.pth   # Fine-tuned ResNet50 checkpoint
└── data/
    ├── chunks.json         # Pre-chunked radiology corpus
    ├── vector_index/       # Persisted FAISS index
    ├── sample_xrays/       # Stratified 100-image Chest X-ray subset
    ├── evaluation_dataset.json
    └── rag_benchmark.json
```

---

## Quickstart

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
2. **Configure environment variables:**
   ```bash
   cp .env.example .env
   # Set GROQ_API_KEY in .env (or GEMINI_API_KEY / HF_TOKEN)
   ```
3. **Launch the Clinical Workstation:**
   ```bash
   uvicorn app:app --host 127.0.0.1 --port 8000
   ```
   Open `http://127.0.0.1:8000` in your browser.

4. **Run Evaluations:**
   ```bash
   python evaluation/evaluate_cnn.py
   python evaluation/evaluate_rag.py
   ```

---

## Jupyter Notebooks
- [`notebooks/01_CNN_EDA_and_Training.ipynb`](notebooks/01_CNN_EDA_and_Training.ipynb): Full EDA, augmentation previews, `WeightedRandomSampler`, ResNet50 fine-tuning (`layer4` + `fc`), training curves, confusion matrix, multi-class ROC/AUC, and Grad-CAM panels. Automatically detects Kaggle/Colab full dataset (`COVID-19 Radiography Database`, 21,165 images) or runs locally on the stratified subset.
- [`notebooks/02_RAG_Pipeline_and_Evaluation.ipynb`](notebooks/02_RAG_Pipeline_and_Evaluation.ipynb): Corpus statistics, 2D PCA visualization of PubMedBERT FAISS vectors, CrossEncoder reranking analysis, live safety-gate tests, and quantitative benchmark plots.

---

> **Disclaimer:** ChestScan is an academic decision-support prototype intended for educational and research demonstration only. It must not be used for primary clinical diagnosis without review by a qualified radiologist.

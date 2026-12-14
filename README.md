# ChestScan

**Multimodal Thoracic Radiology Diagnostic & Evidence-Grounded Clinical Assistant**

ChestScan combines a **calibrated heterogeneous dual-backbone ensemble (`ConvNeXtV2-Base` + `DenseNet201`, `288×288` + Mild CLAHE + 2-View TTA + `9×9` Grad-CAM)** and a two-stage **Retrieval-Augmented Generation (RAG)** pipeline (**PubMedBERT + FAISS + CrossEncoder + Composite Safety Refusal Gate**) inside a custom **FastAPI** clinical workstation UI.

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
    ORCH -->|Image| CV[ConvNeXtV2-Base + DenseNet201 Ensemble + Grad-CAM]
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
   - Runs a **temperature-calibrated heterogeneous ensemble** (`0.40 × ConvNeXtV2-Base` + `0.60 × DenseNet201`) at `288×288` resolution with 50/50 mild CLAHE contrast enhancement and 2-view Test-Time Augmentation (TTA), with automatic fallback to baseline `ResNet50` if ensemble weights are absent.
   - Generates **Grad-CAM** overlays hooked on `ConvNeXtV2 stages[-1].blocks[-1]` (`9×9 → 288×288`) so clinicians can inspect the exact lung regions driving the prediction.
2. **Evidence-Grounded Medical RAG (`core/rag_engine.py`)**
   - Semantic chunking over curated thoracic radiology textbooks and clinical PDFs (`data/chunks.json`).
   - Dense retrieval using `microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract-fulltext` + `FAISS`, followed by `cross-encoder/ms-marco-MiniLM-L-6-v2` reranking.
   - **Composite Safety Refusal Gate**: Rejects out-of-scope clinical treatment/management queries or low-confidence retrievals with `"I do not have further information based on the available context."` to prevent medical hallucinations.
   - Multi-provider LLM client (`core/llm_client.py`) supporting **Groq** (`openai/gpt-oss-120b` primary with automatic fallback), **Gemini**, **Hugging Face Inference API**, **Ollama**, and **Mock** mode.
3. **Custom Clinical Web Workstation (`app.py` + `web/`)**
   - Side-by-side Original X-Ray & Grad-CAM viewer, 1-click sample test strip, 4-class differential probability bars, expandable source citations, interactive RAG Q&A with a live safety-gate tester, and a Benchmarks dashboard.

---

## Verified Benchmark Results

### Computer Vision — Full Held-Out Test Set Ablation (`n = 3,175` of `21,165` radiographs, exact same `seed=42` split)
| Architecture | Test Acc | Macro F1 | COVID F1 | **Lung_Opacity Recall** | **Lung_Opacity F1** | Normal F1 | Viral Pneu F1 | Errors / 3,175 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline: `ResNet50` (`layer4+fc`, `224px`) [`01_CNN`] | 93.83% | 94.40% | 96.45% | 87.92% | 91.36% | 94.03% | 95.74% | 196 |
| `DenseNet201` (`288px` + CLAHE + TTA) [`03_Ensemble`] | 95.94% | 96.54% | 98.98% | 91.57% | 93.76% | 95.92% | 97.49% | 129 |
| `ConvNeXtV2-Base` (`288px` + CLAHE + TTA) [`03_Ensemble`] | 96.13% | 96.61% | 98.98% | 92.13% | 94.06% | 96.17% | 97.24% | 123 |
| **Calibrated Ensemble (`0.40 ConvNeXtV2 + 0.60 DenseNet201`)** | **96.13%** | **96.63%** | **99.07%** | **92.13%** | **94.11%** | **96.11%** | **97.24%** | **123** *(-37.2%)* |

> **Per-Class ROC AUC (Calibrated Ensemble, `n = 3,175`):** COVID `0.9992` • Lung_Opacity `0.9927` • Normal `0.9921` • Viral Pneumonia `0.9995`. Zero `Lung_Opacity` or `Viral Pneumonia` radiographs are misclassified as COVID.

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
│   ├── 01_CNN_EDA_and_Training.ipynb           # Baseline EDA, ResNet50 fine-tuning, ROC/AUC & Grad-CAM
│   ├── 02_RAG_Pipeline_and_Evaluation.ipynb    # Chunking, PCA embeddings, Reranking & Safety eval
│   └── 03_Ensemble_ConvNeXtV2_DenseNet201.ipynb # Upgraded 288px CLAHE ConvNeXtV2-Base + DenseNet201 Ensemble & Ablation
├── evaluation/
│   ├── evaluate_cnn.py     # CNN evaluation + confusion matrix & per-class plots
│   ├── evaluate_rag.py     # Live RAG benchmark evaluation + summary chart
│   └── results/            # Saved JSON metrics, Markdown reports, and PNG plots
├── models/
│   ├── best_convnextv2_base.pth # Fine-tuned ConvNeXtV2-Base (288px, local binary)
│   ├── best_densenet201.pth     # Fine-tuned DenseNet201 (288px, local binary)
│   └── best_resnet50.pth        # Baseline ResNet50 checkpoint (local binary)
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
- [`notebooks/01_CNN_EDA_and_Training.ipynb`](notebooks/01_CNN_EDA_and_Training.ipynb): Baseline EDA, augmentation previews, `WeightedRandomSampler`, ResNet50 fine-tuning (`layer4` + `fc`, 93.83% test accuracy), confusion matrix, ROC/AUC, and Grad-CAM panels.
- [`notebooks/02_RAG_Pipeline_and_Evaluation.ipynb`](notebooks/02_RAG_Pipeline_and_Evaluation.ipynb): Corpus statistics, 2D PCA visualization of PubMedBERT FAISS vectors, CrossEncoder reranking analysis, live safety-gate tests, and quantitative benchmark plots.
- [`notebooks/03_Ensemble_ConvNeXtV2_DenseNet201.ipynb`](notebooks/03_Ensemble_ConvNeXtV2_DenseNet201.ipynb): Upgraded `288×288` mild-CLAHE heterogeneous dual-backbone ensemble (`ConvNeXtV2-Base` + `DenseNet201`), 2-stage full fine-tuning with Model EMA, 2-view TTA, validation-only temperature calibration & blending (`96.13%` test accuracy, `96.63%` macro F1, `92.13%` Lung_Opacity recall, `-37.2%` error reduction).

---

> **Disclaimer:** ChestScan is an academic decision-support prototype intended for educational and research demonstration only. It must not be used for primary clinical diagnosis without review by a qualified radiologist.

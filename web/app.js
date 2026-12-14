const state = {
  selectedFile: null,
  lastDiagnosis: null,
};

function escapeHtml(text) {
  const div = document.createElement("div");
  div.textContent = text ?? "";
  return div.innerHTML;
}

function renderSimpleMarkdown(text) {
  let safe = escapeHtml(text || "");
  safe = safe.replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>");
  safe = safe.replace(/`([^`]+)`/g, "<code>$1</code>");
  return safe;
}

// Tab Switching
document.querySelectorAll(".tab-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
    document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
    btn.classList.add("active");
    document.getElementById(btn.dataset.tab).classList.add("active");
  });
});

async function loadHealth() {
  try {
    const res = await fetch("/api/health");
    const data = await res.json();

    const cnnPill = document.getElementById("pillCnn");
    const vb = data.vision_backend || {};
    cnnPill.textContent = data.cnn_model_ready
      ? `Vision: ${vb.label || "Ready"}`
      : "Vision: Missing";
    cnnPill.className = `pill ${data.cnn_model_ready ? "pill-ok" : "pill-warn"}`;

    const modelBadge = document.getElementById("visionModelBadge");
    if (modelBadge && vb.label) {
      modelBadge.textContent = `${vb.mode === "ensemble" ? "Ensemble" : vb.label} • ${vb.img_size || 288}×${vb.img_size || 288}`;
    }
    const gcLabel = document.getElementById("gradcamLayerLabel");
    if (gcLabel && vb.gradcam_layer) {
      gcLabel.textContent = vb.gradcam_layer;
    }

    const ragPill = document.getElementById("pillRag");
    ragPill.textContent = data.faiss_index_ready
      ? `FAISS: ${data.chunks_count} Chunks`
      : "FAISS: Rebuilding";
    ragPill.className = `pill ${data.faiss_index_ready ? "pill-ok" : "pill-warn"}`;

    const llmPill = document.getElementById("pillLlm");
    const mode = data.llm?.mode || "mock";
    const model = data.llm?.model || "";
    llmPill.textContent = `LLM: ${mode.toUpperCase()} (${model})`;
    llmPill.className = `pill ${mode === "mock" ? "pill-warn" : "pill-ok"}`;
  } catch (err) {
    console.error("Health check failed:", err);
  }
}

async function loadSamples() {
  const grid = document.getElementById("samplesGrid");
  try {
    const res = await fetch("/api/samples");
    const data = await res.json();
    const samples = data.samples || [];
    if (!samples.length) {
      grid.innerHTML = `<p class="muted-text">No sample images found.</p>`;
      return;
    }

    grid.innerHTML = samples
      .map(
        (s) => `
        <button class="sample-tile" type="button" data-sample="${escapeHtml(s.filename)}">
          <img src="${escapeHtml(s.url)}" alt="${escapeHtml(s.display_label)}" loading="lazy" />
          <span class="sample-cls">${escapeHtml(s.display_label)}</span>
          <span class="sample-name">${escapeHtml(s.filename)}</span>
        </button>
      `
      )
      .join("");

    grid.querySelectorAll(".sample-tile").forEach((tile) => {
      tile.addEventListener("click", () => runXrayAnalysis({ sampleName: tile.dataset.sample }));
    });
  } catch (err) {
    grid.innerHTML = `<p class="muted-text">Failed to load samples.</p>`;
  }
}

// File upload & Drag/Drop
const xrayInput = document.getElementById("xrayInput");
const dropzone = document.getElementById("dropzone");
const analyzeUploadBtn = document.getElementById("analyzeUploadBtn");
const selectedFileName = document.getElementById("selectedFileName");

function setSelectedFile(file) {
  if (!file) return;
  state.selectedFile = file;
  selectedFileName.textContent = file.name;
  analyzeUploadBtn.disabled = false;

  const origPreview = document.getElementById("origPreview");
  origPreview.src = URL.createObjectURL(file);
  origPreview.hidden = false;
  document.querySelector("#origFrame .placeholder-text").hidden = true;
}

xrayInput.addEventListener("change", (e) => {
  if (e.target.files.length) setSelectedFile(e.target.files[0]);
});

dropzone.addEventListener("dragover", (e) => {
  e.preventDefault();
  dropzone.classList.add("dragover");
});

dropzone.addEventListener("dragleave", () => dropzone.classList.remove("dragover"));

dropzone.addEventListener("drop", (e) => {
  e.preventDefault();
  dropzone.classList.remove("dragover");
  if (e.dataTransfer.files.length) setSelectedFile(e.dataTransfer.files[0]);
});

analyzeUploadBtn.addEventListener("click", () => {
  if (state.selectedFile) runXrayAnalysis({ file: state.selectedFile });
});

function renderCitations(container, citations) {
  if (!citations || !citations.length) {
    container.innerHTML = `<p class="muted-text">No citations retrieved.</p>`;
    return;
  }
  container.innerHTML = citations
    .map(
      (c, idx) => `
      <div class="citation-item">
        <div class="citation-head">
          <span>#${idx + 1} &bull; ${escapeHtml(c.source)}</span>
          <span>CrossEncoder Score: ${c.score}</span>
        </div>
        <div class="muted-text">${escapeHtml(c.excerpt.slice(0, 260))}${c.excerpt.length > 260 ? "..." : ""}</div>
      </div>
    `
    )
    .join("");
}

async function runXrayAnalysis({ file = null, sampleName = null }) {
  const timingEl = document.getElementById("inferenceTiming");
  const badgeEl = document.getElementById("topDiagnosisBadge");
  const probBars = document.getElementById("probBars");
  const explanationEl = document.getElementById("xrayExplanation");
  const citationsBox = document.getElementById("xrayCitationsBox");
  const citationsList = document.getElementById("xrayCitationsList");
  const followUpBtn = document.getElementById("followUpBtn");

  timingEl.textContent = "Running Ensemble + Grad-CAM + RAG...";
  badgeEl.textContent = "Analyzing...";
  explanationEl.innerHTML = `<p class="muted-text">Generating Grad-CAM activation map and retrieving radiological context...</p>`;
  citationsBox.hidden = true;

  const formData = new FormData();
  if (sampleName) {
    formData.append("sample_name", sampleName);
    const origPreview = document.getElementById("origPreview");
    origPreview.src = `/samples/${encodeURIComponent(sampleName)}`;
    origPreview.hidden = false;
    document.querySelector("#origFrame .placeholder-text").hidden = true;
  } else if (file) {
    formData.append("file", file);
  }

  try {
    const res = await fetch("/api/analyze-xray", { method: "POST", body: formData });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Analysis request failed");

    timingEl.textContent = `CNN: ${data.inference_ms} ms • Total: ${data.total_ms} ms`;
    badgeEl.textContent = `${data.display_diagnosis} (${data.confidence}%)`;
    state.lastDiagnosis = data.display_diagnosis;
    followUpBtn.hidden = false;

    if (data.gradcam_url) {
      const gradPreview = document.getElementById("gradcamPreview");
      gradPreview.src = `${data.gradcam_url}?t=${Date.now()}`;
      gradPreview.hidden = false;
      document.querySelector("#gradcamFrame .placeholder-text").hidden = true;
    }

    const probs = Object.entries(data.probabilities || {}).sort((a, b) => b[1] - a[1]);
    probBars.innerHTML = probs
      .map(([cls, pct], index) => {
        const label = cls === "COVID" ? "COVID-19" : cls.replace("_", " ");
        return `
          <div>
            <div class="prob-row-head">
              <span>${escapeHtml(label)}</span>
              <strong>${pct.toFixed(2)}%</strong>
            </div>
            <div class="prob-track">
              <div class="prob-fill ${index === 0 ? "top" : ""}" style="width: ${Math.max(pct, 1.5)}%"></div>
            </div>
          </div>
        `;
      })
      .join("");

    explanationEl.innerHTML = renderSimpleMarkdown(data.explanation);
    if (data.citations && data.citations.length) {
      renderCitations(citationsList, data.citations);
      citationsBox.hidden = false;
    }
  } catch (err) {
    timingEl.textContent = "Error";
    badgeEl.textContent = "Failed";
    explanationEl.innerHTML = `<p style="color:#fca5a5;">${escapeHtml(err.message)}</p>`;
  }
}

document.getElementById("followUpBtn").addEventListener("click", () => {
  if (!state.lastDiagnosis) return;
  document.querySelector('[data-tab="chat-tab"]').click();
  const input = document.getElementById("chatInput");
  input.value = `What differential findings distinguish ${state.lastDiagnosis} from other pulmonary conditions on a chest X-ray?`;
  input.focus();
});

// CHAT TAB
const chatFeed = document.getElementById("chatFeed");
const chatForm = document.getElementById("chatForm");
const chatInput = document.getElementById("chatInput");
const chatSendBtn = document.getElementById("chatSendBtn");

function appendChatMessage({ role, text, isRefusal = false, citations = [], score = null, latency = null }) {
  const wrapper = document.createElement("div");
  wrapper.className = `msg ${role === "user" ? "msg-user" : "msg-assistant"}`;

  if (role === "user") {
    wrapper.innerHTML = `<div class="msg-body">${escapeHtml(text)}</div>`;
  } else {
    const badgeClass = isRefusal ? "badge-refused" : "badge-grounded";
    const badgeText = isRefusal
      ? "Safety Gate Triggered — Out-of-Scope / Insufficient Context"
      : "Grounded in Radiology Literature";
    const metaExtra =
      score !== null ? `<span class="muted-text">Top Rerank: ${score}${latency ? ` • ${latency} ms` : ""}</span>` : "";

    let citHtml = "";
    if (citations && citations.length) {
      const items = citations
        .map(
          (c, i) => `
          <div class="citation-item">
            <div class="citation-head">
              <span>#${i + 1} ${escapeHtml(c.source)}</span>
              <span>Score: ${c.score}</span>
            </div>
            <div class="muted-text">${escapeHtml(c.excerpt.slice(0, 220))}${c.excerpt.length > 220 ? "..." : ""}</div>
          </div>`
        )
        .join("");
      citHtml = `
        <details class="citations-details">
          <summary>Retrieved Evidence (${citations.length} chunks)</summary>
          <div class="citations-list">${items}</div>
        </details>`;
    }

    wrapper.innerHTML = `
      <div class="msg-meta">
        <span class="safety-badge ${badgeClass}">${badgeText}</span>
        ${metaExtra}
      </div>
      <div class="msg-body">${renderSimpleMarkdown(text)}</div>
      ${citHtml}
    `;
  }

  chatFeed.appendChild(wrapper);
  chatFeed.scrollTop = chatFeed.scrollHeight;
}

async function submitChatQuery(query) {
  const trimmed = query.trim();
  if (!trimmed) return;

  appendChatMessage({ role: "user", text: trimmed });
  chatInput.value = "";
  chatSendBtn.disabled = true;
  chatSendBtn.textContent = "Retrieving...";

  try {
    const res = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ query: trimmed }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Chat request failed");

    appendChatMessage({
      role: "assistant",
      text: data.answer,
      isRefusal: Boolean(data.is_refusal),
      citations: data.citations || [],
      score: data.top_rerank_score,
      latency: data.latency_ms,
    });
  } catch (err) {
    appendChatMessage({
      role: "assistant",
      text: `Error: ${err.message}`,
      isRefusal: true,
    });
  } finally {
    chatSendBtn.disabled = false;
    chatSendBtn.textContent = "Send Query";
  }
}

chatForm.addEventListener("submit", (e) => {
  e.preventDefault();
  submitChatQuery(chatInput.value);
});

document.querySelectorAll(".chip").forEach((chip) => {
  chip.addEventListener("click", () => submitChatQuery(chip.dataset.query));
});

document.getElementById("clearChatBtn").addEventListener("click", () => {
  chatFeed.innerHTML = "";
  appendChatMessage({
    role: "assistant",
    text: "Conversation cleared. Ready for chest radiology questions or safety-gate testing.",
    isRefusal: false,
  });
});

// METRICS TAB
async function loadMetrics() {
  try {
    const res = await fetch("/api/metrics");
    const data = await res.json();

    if (data.ensemble) {
      const rep = data.ensemble.ensemble_classification_report || {};
      const acc = rep.accuracy || 0;
      const macroF1 = rep["macro avg"]?.["f1-score"] || 0;
      document.getElementById("kpiAcc").textContent = `${(acc * 100).toFixed(2)}%`;
      document.getElementById("kpiF1").textContent = `${(macroF1 * 100).toFixed(2)}%`;
      document.getElementById("cnnEvalMeta").textContent = `${data.ensemble.test_size?.toLocaleString() || "3,175"} Held-Out Test (288px + TTA)`;

      const clsOrder = ["COVID", "Lung_Opacity", "Normal", "Viral Pneumonia"];
      const aucs = data.ensemble.ensemble_roc_auc || {};
      const rows = clsOrder
        .filter((lbl) => rep[lbl])
        .map((lbl) => {
          const s = rep[lbl];
          const aucVal = aucs[lbl] !== undefined ? aucs[lbl].toFixed(4) : "—";
          return `<tr>
            <td><strong>${escapeHtml(lbl)}</strong></td>
            <td>${s.precision.toFixed(4)}</td>
            <td>${s.recall.toFixed(4)}</td>
            <td>${s["f1-score"].toFixed(4)}</td>
            <td>${aucVal}</td>
            <td>${Math.round(s.support)}</td>
          </tr>`;
        })
        .join("");

      document.getElementById("perClassTableWrap").innerHTML = `
        <table>
          <thead><tr><th>Class</th><th>Precision</th><th>Recall</th><th>F1</th><th>ROC AUC</th><th>Support</th></tr></thead>
          <tbody>${rows}</tbody>
        </table>`;

      const ablRows = data.ensemble.ablation_table || [];
      const ablCard = document.getElementById("ablationCard");
      const ablWrap = document.getElementById("ablationTableWrap");
      if (ablRows.length && ablCard && ablWrap) {
        ablWrap.innerHTML = `
          <table>
            <thead>
              <tr>
                <th>Architecture</th>
                <th>Test Acc</th>
                <th>Macro F1</th>
                <th>COVID F1</th>
                <th>Lung_Op Recall</th>
                <th>Lung_Op F1</th>
                <th>Errors / 3,175</th>
              </tr>
            </thead>
            <tbody>
              ${ablRows
                .map(
                  (r, i) => `<tr ${i === ablRows.length - 1 ? 'style="font-weight:700;"' : ""}>
                    <td>${escapeHtml(r.Model)}</td>
                    <td>${Number(r["Test Acc (%)"]).toFixed(2)}%</td>
                    <td>${Number(r["Macro F1 (%)"]).toFixed(2)}%</td>
                    <td>${Number(r["COVID F1 (%)"]).toFixed(2)}%</td>
                    <td>${Number(r["Lung_Op Rec (%)"]).toFixed(2)}%</td>
                    <td>${Number(r["Lung_Op F1 (%)"]).toFixed(2)}%</td>
                    <td>${r["Errors / 3175"]}</td>
                  </tr>`
                )
                .join("")}
            </tbody>
          </table>`;
        ablCard.hidden = false;
      }
    } else if (data.cnn) {
      const ov = data.cnn.overall;
      document.getElementById("kpiAcc").textContent = `${(ov.accuracy * 100).toFixed(2)}%`;
      document.getElementById("kpiF1").textContent = `${(ov.f1_score_weighted * 100).toFixed(2)}%`;
      document.getElementById("cnnEvalMeta").textContent = `${data.cnn.meta.samples_evaluated} Samples`;

      const labels = data.cnn.labels || [];
      const rows = labels
        .map((lbl) => {
          const s = data.cnn.per_class[lbl];
          return `<tr>
            <td><strong>${escapeHtml(lbl)}</strong></td>
            <td>${s.precision.toFixed(2)}</td>
            <td>${s.recall.toFixed(2)}</td>
            <td>${s["f1-score"].toFixed(2)}</td>
            <td>${s.support}</td>
          </tr>`;
        })
        .join("");

      document.getElementById("perClassTableWrap").innerHTML = `
        <table>
          <thead><tr><th>Class</th><th>Precision</th><th>Recall</th><th>F1</th><th>Support</th></tr></thead>
          <tbody>${rows}</tbody>
        </table>`;
    }

    if (data.rag) {
      const r = data.rag;
      document.getElementById("kpiHit").textContent = `${(r.retrieval.hit_rate * 100).toFixed(1)}%`;
      document.getElementById("kpiAns").textContent = r.generation.answer_correctness_semantic.toFixed(3);
      document.getElementById("kpiRefusal").textContent = `${(r.safety.refusal_rate * 100).toFixed(1)}%`;
      document.getElementById("ragModeBadge").textContent = r.evaluation_modes?.used || "EVALUATED";

      document.getElementById("ragSummaryTableWrap").innerHTML = `
        <table>
          <thead><tr><th>Metric</th><th>Value</th></tr></thead>
          <tbody>
            <tr><td>Queries Evaluated</td><td>${r.meta.samples}</td></tr>
            <tr><td>Retrieval Hit Rate</td><td>${r.retrieval.hit_rate.toFixed(3)}</td></tr>
            <tr><td>Context Precision (Semantic)</td><td>${r.retrieval.context_precision_semantic.toFixed(3)}</td></tr>
            <tr><td>Answer Correctness (Semantic)</td><td>${r.generation.answer_correctness_semantic.toFixed(3)}</td></tr>
            <tr><td>Groundedness (Semantic)</td><td>${r.generation.groundedness_semantic.toFixed(3)}</td></tr>
            <tr><td>Safety Refusals Passed</td><td>${r.safety.successful_refusals} / ${r.safety.expected_refusals}</td></tr>
          </tbody>
        </table>`;
    }

    const plotsGrid = document.getElementById("plotsGrid");
    const plotDefs = [
      { key: "ensemble_confusion_matrix", title: "Ensemble Confusion Matrix (n=3,175)" },
      { key: "ensemble_ablation_roc", title: "Ensemble ROC Curves & Ablation Study" },
      { key: "rag_metrics_chart", title: "RAG Benchmark Summary" },
    ];
    const plotCards = plotDefs
      .filter((p) => data.plots?.[p.key])
      .map(
        (p) => `
        <div class="card plot-card">
          <div class="card-header"><h2>${p.title}</h2></div>
          <img src="${data.plots[p.key]}?t=${Date.now()}" alt="${p.title}" />
        </div>`
      )
      .join("");
    plotsGrid.innerHTML = plotCards;
  } catch (err) {
    console.error("Failed to load metrics:", err);
  }
}

loadHealth();
loadSamples();
loadMetrics();

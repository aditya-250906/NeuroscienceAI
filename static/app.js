const CLASS_LABELS = {
  glioma: "Glioma",
  meningioma: "Meningioma",
  notumor: "No Tumor",
  pituitary: "Pituitary Tumor",
};

const dropZone = document.getElementById("drop-zone");
const fileInput = document.getElementById("file-input");
const dropPlaceholder = document.getElementById("drop-placeholder");
const previewWrap = document.getElementById("preview-wrap");
const previewImg = document.getElementById("preview-img");
const previewMeta = document.getElementById("preview-meta");
const clearBtn = document.getElementById("clear-btn");
const errorBanner = document.getElementById("error-banner");
const samplesGrid = document.getElementById("samples-grid");

const resultEmpty = document.getElementById("result-empty");
const resultLoading = document.getElementById("result-loading");
const resultContent = document.getElementById("result-content");
const latencyBadge = document.getElementById("latency-badge");

const diagnosisBanner = document.getElementById("diagnosis-banner");
const statusTag = document.getElementById("status-tag");
const predictedLabel = document.getElementById("predicted-label");
const confidenceValue = document.getElementById("confidence-value");
const clinicalNote = document.getElementById("clinical-note");
const modelAccVal = document.getElementById("model-acc-val");
const modelAccSub = document.getElementById("model-acc-sub");
const classAccVal = document.getElementById("class-acc-val");
const classAccSub = document.getElementById("class-acc-sub");
const groundTruthBox = document.getElementById("ground-truth-box");
const groundTruthVal = document.getElementById("ground-truth-val");
const groundTruthMatch = document.getElementById("ground-truth-match");
const probsList = document.getElementById("probs-list");

let activePreviewUrl = null;

function formatPct(val) {
  return `${Number(val).toFixed(2)}%`;
}

function showError(message) {
  errorBanner.textContent = message;
  errorBanner.classList.remove("hidden");
}

function clearError() {
  errorBanner.textContent = "";
  errorBanner.classList.add("hidden");
}

function setResultView(mode) {
  resultEmpty.classList.toggle("hidden", mode !== "empty");
  resultLoading.classList.toggle("hidden", mode !== "loading");
  resultContent.classList.toggle("hidden", mode !== "content");
  if (mode !== "content") {
    latencyBadge.classList.add("hidden");
  }
}

function resetUI() {
  clearError();
  if (activePreviewUrl) {
    URL.revokeObjectURL(activePreviewUrl);
    activePreviewUrl = null;
  }
  fileInput.value = "";
  previewImg.removeAttribute("src");
  previewMeta.textContent = "";
  previewWrap.classList.add("hidden");
  dropPlaceholder.classList.remove("hidden");
  clearBtn.classList.add("hidden");
  groundTruthBox.classList.add("hidden");
  setResultView("empty");
}

function showPreview(fileOrBlob, displayName) {
  if (activePreviewUrl) {
    URL.revokeObjectURL(activePreviewUrl);
  }
  activePreviewUrl = URL.createObjectURL(fileOrBlob);
  previewImg.src = activePreviewUrl;
  const sizeKb = (fileOrBlob.size / 1024).toFixed(1);
  previewMeta.textContent = `${displayName} • ${sizeKb} KB`;
  dropPlaceholder.classList.add("hidden");
  previewWrap.classList.remove("hidden");
  clearBtn.classList.remove("hidden");
}

function renderPrediction(data, sampleGroundTruth = null) {
  setResultView("content");
  latencyBadge.textContent = `${data.inference_ms} ms`;
  latencyBadge.classList.remove("hidden");

  diagnosisBanner.classList.remove("tumor", "clear");
  diagnosisBanner.classList.add(data.tumor_detected ? "tumor" : "clear");
  statusTag.textContent = data.tumor_detected ? "TUMOR DETECTED" : "NO TUMOR DETECTED";
  predictedLabel.textContent = data.display_name;
  confidenceValue.textContent = formatPct(data.confidence_pct);
  clinicalNote.textContent = data.clinical_note;

  if (data.image_info) {
    previewMeta.textContent = `${data.image_info.filename} • ${data.image_info.width}×${data.image_info.height}px • ${data.image_info.format}`;
  }

  modelAccVal.textContent = formatPct(data.model_test_accuracy_pct);
  classAccVal.textContent = formatPct(data.class_test_accuracy_pct);
  classAccSub.textContent = `Test accuracy for ${data.display_name}`;

  if (sampleGroundTruth) {
    const matched = sampleGroundTruth === data.predicted_class;
    groundTruthBox.classList.remove("hidden");
    groundTruthVal.textContent = CLASS_LABELS[sampleGroundTruth] || sampleGroundTruth;
    groundTruthMatch.textContent = matched ? "Correctly classified" : "Misclassified";
    groundTruthVal.style.color = matched ? "#34d399" : "#fda4af";
  } else {
    groundTruthBox.classList.add("hidden");
  }

  probsList.innerHTML = "";
  data.probabilities.forEach((item, index) => {
    const row = document.createElement("div");
    const isTop = index === 0;
    const toneClass = data.tumor_detected ? "is-tumor" : "is-clear";
    row.className = `prob-row${isTop ? ` is-top ${toneClass}` : ""}`;

    const topLine = document.createElement("div");
    topLine.className = "prob-row-top";

    const nameSpan = document.createElement("span");
    nameSpan.className = "prob-name";
    nameSpan.textContent = item.display_name;

    const pctSpan = document.createElement("span");
    pctSpan.className = "prob-pct";
    pctSpan.textContent = formatPct(item.probability_pct);

    topLine.appendChild(nameSpan);
    topLine.appendChild(pctSpan);

    const track = document.createElement("div");
    track.className = "prob-track";

    const fill = document.createElement("div");
    fill.className = "prob-fill";
    fill.style.width = `${Math.max(1.5, item.probability_pct)}%`;

    track.appendChild(fill);
    row.appendChild(topLine);
    row.appendChild(track);
    probsList.appendChild(row);
  });
}

async function uploadAndPredict(file, filename, sampleGroundTruth = null) {
  clearError();
  showPreview(file, filename);
  setResultView("loading");

  const formData = new FormData();
  formData.append("file", file, filename);

  try {
    const response = await fetch("/api/predict", {
      method: "POST",
      body: formData,
    });
    const payload = await response.json();
    if (!response.ok) {
      throw new Error(payload.detail || "Failed to classify MRI image.");
    }
    renderPrediction(payload, sampleGroundTruth);
  } catch (err) {
    setResultView("empty");
    showError(err.message || "Unexpected error during prediction.");
  }
}

async function loadMetrics() {
  try {
    const res = await fetch("/api/metrics");
    if (!res.ok) return;
    const m = await res.json();

    const testAccPct = (m.test_accuracy * 100).toFixed(2);
    const macroF1Pct = (m.macro_f1 * 100).toFixed(2);

    document.getElementById("header-accuracy").textContent = `Test Accuracy: ${testAccPct}%`;
    document.getElementById("kpi-test-acc").textContent = `${testAccPct}%`;
    document.getElementById("kpi-test-count").textContent = `${m.test_correct.toLocaleString()} / ${m.test_total.toLocaleString()} correct`;
    document.getElementById("kpi-macro-f1").textContent = `${macroF1Pct}%`;
    document.getElementById("kpi-train-count").textContent = (m.train_split_count + m.val_split_count).toLocaleString();
    document.getElementById("kpi-total-test").textContent = m.test_total.toLocaleString();
    modelAccSub.textContent = `Across ${m.test_total.toLocaleString()} test scans`;

    const tbody = document.getElementById("per-class-tbody");
    tbody.innerHTML = "";
    m.classes.forEach((cls) => {
      const c = m.per_class[cls];
      const tr = document.createElement("tr");
      tr.innerHTML = `
        <td><strong>${CLASS_LABELS[cls] || cls}</strong></td>
        <td class="mono">${(c.accuracy * 100).toFixed(2)}%</td>
        <td class="mono">${(c.precision * 100).toFixed(2)}%</td>
        <td class="mono">${(c.recall * 100).toFixed(2)}%</td>
        <td class="mono">${(c.f1_score * 100).toFixed(2)}%</td>
        <td class="mono">${c.support}</td>
      `;
      tbody.appendChild(tr);
    });

    renderConfusionMatrix(m.classes, m.confusion_matrix);
  } catch (err) {
    console.error("Failed to load metrics:", err);
  }
}

function renderConfusionMatrix(classes, matrix) {
  const wrap = document.getElementById("confusion-matrix");
  const maxVal = Math.max(1, ...matrix.flat());

  const table = document.createElement("table");
  table.className = "cm-table";

  const thead = document.createElement("thead");
  const headRow = document.createElement("tr");
  headRow.innerHTML = `<th>Actual \\ Pred</th>` + classes.map((c) => `<th>${CLASS_LABELS[c] || c}</th>`).join("");
  thead.appendChild(headRow);
  table.appendChild(thead);

  const tbody = document.createElement("tbody");
  matrix.forEach((row, rIdx) => {
    const tr = document.createElement("tr");
    const th = document.createElement("th");
    th.className = "row-head";
    th.textContent = CLASS_LABELS[classes[rIdx]] || classes[rIdx];
    tr.appendChild(th);

    row.forEach((val, cIdx) => {
      const td = document.createElement("td");
      td.className = "cm-cell";
      td.textContent = val;
      const intensity = val / maxVal;
      if (rIdx === cIdx) {
        td.style.background = `rgba(16, 185, 129, ${0.14 + intensity * 0.55})`;
        td.style.color = "#ecfdf5";
      } else if (val > 0) {
        td.style.background = `rgba(244, 63, 94, ${0.12 + intensity * 0.5})`;
        td.style.color = "#ffe4e6";
      } else {
        td.style.background = "rgba(21, 32, 56, 0.55)";
        td.style.color = "#64748b";
      }
      tr.appendChild(td);
    });
    tbody.appendChild(tr);
  });
  table.appendChild(tbody);
  wrap.innerHTML = "";
  wrap.appendChild(table);
}

async function loadSamples() {
  try {
    const res = await fetch("/api/samples");
    if (!res.ok) return;
    const data = await res.json();
    samplesGrid.innerHTML = "";

    data.samples.forEach((sample) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "sample-btn";
      btn.title = `Test with ${sample.display_name} sample (${sample.filename})`;

      const img = document.createElement("img");
      img.src = sample.image_url;
      img.alt = sample.display_name;

      const label = document.createElement("span");
      label.textContent = sample.display_name;

      btn.appendChild(img);
      btn.appendChild(label);
      btn.addEventListener("click", async () => {
        try {
          const imgRes = await fetch(sample.image_url);
          const blob = await imgRes.blob();
          await uploadAndPredict(blob, sample.filename, sample.class);
        } catch {
          showError("Failed to load sample image.");
        }
      });
      samplesGrid.appendChild(btn);
    });
  } catch (err) {
    console.error("Failed to load samples:", err);
  }
}

// Event listeners
dropZone.addEventListener("click", () => fileInput.click());
dropZone.addEventListener("keydown", (e) => {
  if (e.key === "Enter" || e.key === " ") {
    e.preventDefault();
    fileInput.click();
  }
});

fileInput.addEventListener("change", () => {
  const file = fileInput.files && fileInput.files[0];
  if (file) {
    uploadAndPredict(file, file.name);
  }
});

dropZone.addEventListener("dragover", (e) => {
  e.preventDefault();
  dropZone.classList.add("drag-over");
});

dropZone.addEventListener("dragleave", () => {
  dropZone.classList.remove("drag-over");
});

dropZone.addEventListener("drop", (e) => {
  e.preventDefault();
  dropZone.classList.remove("drag-over");
  const file = e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0];
  if (file) {
    uploadAndPredict(file, file.name);
  }
});

clearBtn.addEventListener("click", resetUI);

loadMetrics();
loadSamples();

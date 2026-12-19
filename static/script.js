/* ═══════════════════════════════════════════════════════════════════════════
   OMR-CNN Reader — OMR & HTR Extraction System
   Frontend Logic  (three-flow architecture)
   ═══════════════════════════════════════════════════════════════════════════ */

(() => {
  "use strict";

  // ── State ─────────────────────────────────────────────────────────────────
  const state = {
    sheet1Files: [],
    sheet2Files: [],

    // Three independent jobs
    sheet1JobId: null,
    sheet2JobId: null,
    mergeJobId: null,

    // Poll timers (one per job)
    pollTimers: { sheet1: null, sheet2: null, merge: null },

    // Start times for elapsed display
    startTimes: { sheet1: null, sheet2: null, merge: null },
  };

  const ALLOWED_EXT = new Set(["pdf", "png", "jpg", "jpeg", "tiff", "bmp"]);

  // ── DOM refs ───────────────────────────────────────────────────────────────
  const $ = (id) => document.getElementById(id);

  const dom = {
    // Sheet Set 1 zone
    dropzoneCandidates: $("dropzone-candidates"),
    inputCandidates:    $("input-candidates"),
    filelistCandidates: $("filelist-candidates"),
    countCandidates:    $("count-candidates"),
    clearCandidates:    $("clear-candidates"),
    btnGenCandidates:   $("btn-gen-candidates"),
    miniStatusCand:     $("mini-status-candidates"),
    miniSpinnerCand:    $("mini-spinner-candidates"),
    miniMsgCand:        $("mini-msg-candidates"),
    miniBarCand:        $("mini-bar-candidates"),
    miniResultCand:     $("mini-result-candidates"),
    btnDlCandidates:    $("btn-dl-candidates"),

    // Sheet Set 2 zone
    dropzoneEvaluators: $("dropzone-evaluators"),
    inputEvaluators:    $("input-evaluators"),
    filelistEvaluators: $("filelist-evaluators"),
    countEvaluators:    $("count-evaluators"),
    clearEvaluators:    $("clear-evaluators"),
    btnGenEvaluators:   $("btn-gen-evaluators"),
    miniStatusEval:     $("mini-status-evaluators"),
    miniSpinnerEval:    $("mini-spinner-evaluators"),
    miniMsgEval:        $("mini-msg-evaluators"),
    miniBarEval:        $("mini-bar-evaluators"),
    miniResultEval:     $("mini-result-evaluators"),
    btnDlEvaluators:    $("btn-dl-evaluators"),

    // Merge / main
    btnProcess:    $("btn-process"),
    mergeHint:     $("merge-hint"),
    btnDownload:   $("btn-download"),
    btnNewJob:     $("btn-new-job"),

    // Global status section (used for the merge job)
    statusSection: $("status"),
    statusSpinner: $("status-spinner"),
    statusTitle:   $("status-title"),
    statusMessage: $("status-message"),
    statusBar:     $("status-bar"),
    statusPercent: $("status-percent"),
    statusElapsed: $("status-elapsed"),

    // Results section (for the final merged CSV)
    resultsSection:  $("results"),
    resultsSummary:  $("results-summary"),
    resultsSubtitle: $("results-subtitle"),

    // Nav
    hamburger:   $("hamburger-btn"),
    mainNav:     $("main-nav"),
    headerLinks: document.querySelectorAll(".header__link"),
  };

  // ═══════════════════════════════════════════════════════════════════════════
  // UTILITIES
  // ═══════════════════════════════════════════════════════════════════════════

  function isAllowed(file) {
    return ALLOWED_EXT.has(file.name.split(".").pop().toLowerCase());
  }

  function formatSize(bytes) {
    if (bytes < 1024) return bytes + " B";
    if (bytes < 1048576) return (bytes / 1024).toFixed(1) + " KB";
    return (bytes / 1048576).toFixed(1) + " MB";
  }

  function elapsedStr(ms) {
    const s = Math.floor(ms / 1000);
    const m = Math.floor(s / 60);
    return m > 0 ? `${m}m ${s % 60}s` : `${s}s`;
  }

  function reicons() { if (window.lucide) lucide.createIcons(); }

  // ═══════════════════════════════════════════════════════════════════════════
  // FILE LIST
  // ═══════════════════════════════════════════════════════════════════════════

  function renderFileList(files, container, countEl, clearBtn) {
    container.innerHTML = "";
    files.forEach((file, idx) => {
      const item = document.createElement("div");
      item.className = "upload__file-item";
      item.style.animationDelay = `${idx * 0.04}s`;
      item.innerHTML = `
        <span class="upload__file-item-icon"><i data-lucide="file-text"></i></span>
        <span class="upload__file-item-name" title="${file.name}">${file.name}</span>
        <span class="upload__file-item-size">${formatSize(file.size)}</span>
        <button class="upload__file-item-remove" data-idx="${idx}" title="Remove">
          <i data-lucide="x"></i>
        </button>`;
      container.appendChild(item);
    });
    reicons();
    countEl.textContent = `${files.length} file${files.length !== 1 ? "s" : ""} selected`;
    clearBtn.disabled = files.length === 0;
  }

  function updateGenerateButtons() {
    dom.btnGenCandidates.disabled = state.sheet1Files.length === 0;
    dom.btnGenEvaluators.disabled = state.sheet2Files.length === 0;
  }

  function updateMergeButton() {
    const candDone = state.sheet1JobId && document.getElementById("mini-result-candidates").style.display !== "none";
    const evalDone = state.sheet2JobId && document.getElementById("mini-result-evaluators").style.display !== "none";
    dom.btnProcess.disabled = !(candDone && evalDone);
    if (candDone && evalDone) {
      dom.mergeHint.textContent = "Both CSVs ready — click to merge into one consolidated report";
    }
  }

  // ═══════════════════════════════════════════════════════════════════════════
  // DRAG & DROP / FILE INPUT SETUP
  // ═══════════════════════════════════════════════════════════════════════════

  function setupDropzone(dropzone, fileInput, getFiles, setFiles, container, countEl, clearBtn) {
    dropzone.addEventListener("click", (e) => {
      if (e.target === fileInput) return;
      fileInput.click();
    });

    fileInput.addEventListener("change", () => {
      const incoming = Array.from(fileInput.files).filter(isAllowed);
      setFiles([...getFiles(), ...incoming]);
      renderFileList(getFiles(), container, countEl, clearBtn);
      updateGenerateButtons();
      fileInput.value = "";
    });

    ["dragenter", "dragover"].forEach((evt) =>
      dropzone.addEventListener(evt, (e) => { e.preventDefault(); e.stopPropagation(); dropzone.classList.add("drag-over"); })
    );
    ["dragleave", "drop"].forEach((evt) =>
      dropzone.addEventListener(evt, (e) => { e.preventDefault(); e.stopPropagation(); dropzone.classList.remove("drag-over"); })
    );

    dropzone.addEventListener("drop", (e) => {
      const incoming = Array.from(e.dataTransfer.files).filter(isAllowed);
      setFiles([...getFiles(), ...incoming]);
      renderFileList(getFiles(), container, countEl, clearBtn);
      updateGenerateButtons();
    });

    container.addEventListener("click", (e) => {
      const btn = e.target.closest(".upload__file-item-remove");
      if (!btn) return;
      const arr = getFiles();
      arr.splice(parseInt(btn.dataset.idx, 10), 1);
      setFiles(arr);
      renderFileList(getFiles(), container, countEl, clearBtn);
      updateGenerateButtons();
    });

    clearBtn.addEventListener("click", () => {
      setFiles([]);
      renderFileList(getFiles(), container, countEl, clearBtn);
      updateGenerateButtons();
    });
  }

  // ═══════════════════════════════════════════════════════════════════════════
  // MINI STATUS HELPERS (per card)
  // ═══════════════════════════════════════════════════════════════════════════

  const MINI = {
    sheet1: {
      statusEl:  () => dom.miniStatusCand,
      spinnerEl: () => dom.miniSpinnerCand,
      msgEl:     () => dom.miniMsgCand,
      barEl:     () => dom.miniBarCand,
      resultEl:  () => dom.miniResultCand,
      genBtn:    () => dom.btnGenCandidates,
    },
    sheet2: {
      statusEl:  () => dom.miniStatusEval,
      spinnerEl: () => dom.miniSpinnerEval,
      msgEl:     () => dom.miniMsgEval,
      barEl:     () => dom.miniBarEval,
      resultEl:  () => dom.miniResultEval,
      genBtn:    () => dom.btnGenEvaluators,
    },
  };

  function showMiniProcessing(type, message = "Processing…") {
    const m = MINI[type];
    m.resultEl().style.display = "none";
    m.statusEl().style.display = "block";
    m.msgEl().textContent = message;
    m.barEl().style.width = "10%";
    m.genBtn().disabled = true;
    m.genBtn().innerHTML = `<i data-lucide="loader-2"></i><span>Processing…</span>`;
    reicons();
  }

  function updateMiniProgress(type, job) {
    const m = MINI[type];
    m.msgEl().textContent = job.message || "Processing…";
    m.barEl().style.width = `${job.progress || 0}%`;
  }

  function showMiniDone(type) {
    const m = MINI[type];
    m.statusEl().style.display = "none";
    m.resultEl().style.display = "flex";
    m.genBtn().disabled = false;
    m.genBtn().innerHTML = `<i data-lucide="refresh-cw"></i><span>Re-Generate</span>`;
    reicons();
    updateMergeButton();
  }

  function showMiniError(type, message) {
    const m = MINI[type];
    m.msgEl().textContent = `❌ ${message}`;
    m.barEl().style.width = "0%";
    m.genBtn().disabled = false;
    m.genBtn().innerHTML = type === "sheet1"
      ? `<i data-lucide="file-spreadsheet"></i><span>Generate CSV (Set 1)</span>`
      : `<i data-lucide="file-spreadsheet"></i><span>Generate CSV (Set 2)</span>`;
    reicons();
  }

  // ═══════════════════════════════════════════════════════════════════════════
  // PROCESS INDIVIDUAL (CANDIDATES / EVALUATORS)
  // ═══════════════════════════════════════════════════════════════════════════

  async function processIndividual(type) {
    const files = type === "sheet1" ? state.sheet1Files : state.sheet2Files;
    if (!files.length) return;

    showMiniProcessing(type);
    state.startTimes[type] = Date.now();

    const fd = new FormData();
    files.forEach((f) => fd.append(`${type}[]`, f));

    try {
      const resp = await fetch(`/api/process/${type}`, { method: "POST", body: fd });
      const data = await resp.json();

      if (!resp.ok) {
        showMiniError(type, data.error || "Upload failed");
        return;
      }

      if (type === "sheet1") state.sheet1JobId = data.job_id;
      else state.sheet2JobId = data.job_id;

      pollMiniStatus(type, data.job_id);
    } catch (err) {
      console.error(err);
      showMiniError(type, "Network error — could not reach server.");
    }
  }

  async function pollMiniStatus(type, jobId) {
    if (state.pollTimers[type]) clearTimeout(state.pollTimers[type]);

    try {
      const resp = await fetch(`/api/status/${jobId}`);
      const job = await resp.json();

      updateMiniProgress(type, job);

      if (job.status === "completed") {
        showMiniDone(type);
        return;
      }

      if (job.status === "failed") {
        showMiniError(type, job.message || "Processing failed.");
        return;
      }

      state.pollTimers[type] = setTimeout(() => pollMiniStatus(type, jobId), 1500);
    } catch (err) {
      state.pollTimers[type] = setTimeout(() => pollMiniStatus(type, jobId), 3000);
    }
  }

  // ═══════════════════════════════════════════════════════════════════════════
  // MERGE
  // ═══════════════════════════════════════════════════════════════════════════

  async function startMerge() {
    if (!state.sheet1JobId || !state.sheet2JobId) return;

    dom.btnProcess.disabled = true;
    dom.btnProcess.innerHTML = `<i data-lucide="loader-2"></i><span>Merging…</span>`;
    reicons();

    dom.statusSection.style.display = "block";
    dom.resultsSection.style.display = "none";
    dom.statusTitle.textContent = "Merging Records…";
    dom.statusMessage.textContent = "Combining Sheet Set 1 and Sheet Set 2 data by Barcode…";
    dom.statusBar.style.width = "0%";
    dom.statusPercent.textContent = "0%";
    dom.statusElapsed.textContent = "";
    dom.statusSpinner.classList.remove("done");
    state.startTimes.merge = Date.now();
    dom.statusSection.scrollIntoView({ behavior: "smooth", block: "center" });

    try {
      const resp = await fetch("/api/merge", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          sheet1_job_id: state.sheet1JobId,
          sheet2_job_id: state.sheet2JobId,
        }),
      });
      const data = await resp.json();

      if (!resp.ok) {
        alert(data.error || "Merge failed");
        resetMergeButton();
        return;
      }

      state.mergeJobId = data.job_id;
      pollMergeStatus(data.job_id);
    } catch (err) {
      console.error(err);
      alert("Network error during merge.");
      resetMergeButton();
    }
  }

  async function pollMergeStatus(jobId) {
    if (state.pollTimers.merge) clearTimeout(state.pollTimers.merge);

    try {
      const resp = await fetch(`/api/status/${jobId}`);
      const job = await resp.json();

      dom.statusMessage.textContent = job.message || "";
      dom.statusBar.style.width = `${job.progress || 0}%`;
      dom.statusPercent.textContent = `${job.progress || 0}%`;
      if (state.startTimes.merge) {
        dom.statusElapsed.textContent = `Elapsed: ${elapsedStr(Date.now() - state.startTimes.merge)}`;
      }

      if (job.status === "completed") {
        dom.statusSpinner.classList.add("done");
        dom.statusTitle.textContent = "Merge Complete!";
        showMergeResults(job);
        resetMergeButton();
        return;
      }

      if (job.status === "failed") {
        dom.statusTitle.textContent = "Merge Failed";
        dom.statusMessage.textContent = job.message;
        resetMergeButton();
        return;
      }

      state.pollTimers.merge = setTimeout(() => pollMergeStatus(jobId), 1500);
    } catch (err) {
      state.pollTimers.merge = setTimeout(() => pollMergeStatus(jobId), 3000);
    }
  }

  function showMergeResults(job) {
    dom.resultsSection.style.display = "block";
    dom.resultsSubtitle.textContent = `${job.total_records || 0} consolidated record(s) — download the final CSV below.`;
    dom.resultsSummary.innerHTML = `
      <div class="results__summary-row">
        <span class="results__summary-label">Merge Job ID</span>
        <span class="results__summary-value">${state.mergeJobId}</span>
      </div>
      <div class="results__summary-row">
        <span class="results__summary-label">Sheet Set 1 Job ID</span>
        <span class="results__summary-value">${state.sheet1JobId}</span>
      </div>
      <div class="results__summary-row">
        <span class="results__summary-label">Sheet Set 2 Job ID</span>
        <span class="results__summary-value">${state.sheet2JobId}</span>
      </div>
      <div class="results__summary-row">
        <span class="results__summary-label">Total Merged Records</span>
        <span class="results__summary-value">${job.total_records || 0}</span>
      </div>
      <div class="results__summary-row">
        <span class="results__summary-label">Processing Time</span>
        <span class="results__summary-value">${state.startTimes.merge ? elapsedStr(Date.now() - state.startTimes.merge) : "—"}</span>
      </div>`;
    reicons();
    dom.resultsSection.scrollIntoView({ behavior: "smooth", block: "center" });
  }

  function resetMergeButton() {
    dom.btnProcess.innerHTML = `<i data-lucide="git-merge"></i><span>Merge &amp; Generate Final Report</span>`;
    reicons();
    updateMergeButton(); // re-evaluate whether it should be enabled
  }

  // ═══════════════════════════════════════════════════════════════════════════
  // DOWNLOAD HELPER (fetch + Blob — forces correct filename)
  // ═══════════════════════════════════════════════════════════════════════════

  function downloadJob(jobId, btn) {
    if (!jobId) return;

    const original = btn.innerHTML;
    btn.disabled = true;
    btn.innerHTML = `<i data-lucide="loader-2"></i> Downloading…`;
    reicons();

    fetch(`/api/download/${jobId}`)
      .then((resp) => {
        if (!resp.ok) throw new Error("Download failed");
        const disp = resp.headers.get("Content-Disposition") || "";
        let filename = `${jobId}_results.csv`;
        const m = disp.match(/filename[^;=\n]*=\s*(?:["']?)([^"';\n]+)/i);
        if (m && m[1]) filename = m[1].trim();
        if (!filename.toLowerCase().endsWith(".csv")) filename += ".csv";
        return resp.blob().then((blob) => ({ blob, filename }));
      })
      .then(({ blob, filename }) => {
        const url = URL.createObjectURL(blob);
        const a = document.createElement("a");
        a.href = url;
        a.download = filename;
        document.body.appendChild(a);
        a.click();
        document.body.removeChild(a);
        setTimeout(() => URL.revokeObjectURL(url), 1000);
      })
      .catch((err) => {
        console.error(err);
        alert("Download failed. Please try again.");
      })
      .finally(() => {
        btn.disabled = false;
        btn.innerHTML = original;
        reicons();
      });
  }

  // ═══════════════════════════════════════════════════════════════════════════
  // RESET
  // ═══════════════════════════════════════════════════════════════════════════

  function resetAll() {
    // Cancel any running polls
    Object.keys(state.pollTimers).forEach((k) => {
      if (state.pollTimers[k]) { clearTimeout(state.pollTimers[k]); state.pollTimers[k] = null; }
    });

    state.sheet1Files = [];
    state.sheet2Files = [];
    state.sheet1JobId = null;
    state.sheet2JobId = null;
    state.mergeJobId = null;
    Object.keys(state.startTimes).forEach((k) => { state.startTimes[k] = null; });

    // Reset file lists
    renderFileList([], dom.filelistCandidates, dom.countCandidates, dom.clearCandidates);
    renderFileList([], dom.filelistEvaluators, dom.countEvaluators, dom.clearEvaluators);

    // Reset mini-status areas
    ["sheet1", "sheet2"].forEach((type) => {
      const m = MINI[type];
      m.statusEl().style.display = "none";
      m.resultEl().style.display = "none";
      m.genBtn().disabled = true;
      m.genBtn().innerHTML = type === "sheet1"
        ? `<i data-lucide="file-spreadsheet"></i><span>Generate CSV (Set 1)</span>`
        : `<i data-lucide="file-spreadsheet"></i><span>Generate CSV (Set 2)</span>`;
    });

    // Reset global status/results
    dom.statusSection.style.display = "none";
    dom.resultsSection.style.display = "none";
    dom.statusSpinner.classList.remove("done");
    dom.statusTitle.textContent = "Merging Records…";
    dom.statusBar.style.width = "0%";
    dom.statusPercent.textContent = "0%";
    dom.statusElapsed.textContent = "";
    dom.mergeHint.textContent = "Generate both CSVs above first — then merge them into one consolidated report";

    resetMergeButton();
    reicons();
    document.getElementById("upload").scrollIntoView({ behavior: "smooth" });
  }

  // ═══════════════════════════════════════════════════════════════════════════
  // NAVIGATION
  // ═══════════════════════════════════════════════════════════════════════════

  function setupNav() {
    dom.hamburger.addEventListener("click", () => dom.mainNav.classList.toggle("open"));
    dom.headerLinks.forEach((link) =>
      link.addEventListener("click", () => dom.mainNav.classList.remove("open"))
    );

    const sections = ["hero", "pipeline", "upload", "results"]
      .map((id) => document.getElementById(id))
      .filter(Boolean);

    const observer = new IntersectionObserver(
      (entries) => {
        entries.forEach((entry) => {
          if (entry.isIntersecting) {
            const id = entry.target.id;
            dom.headerLinks.forEach((link) =>
              link.classList.toggle("active", link.getAttribute("href") === `#${id}`)
            );
          }
        });
      },
      { rootMargin: "-40% 0px -40% 0px" }
    );

    sections.forEach((s) => observer.observe(s));
  }

  // ═══════════════════════════════════════════════════════════════════════════
  // SCROLL ANIMATIONS
  // ═══════════════════════════════════════════════════════════════════════════

  function setupScrollAnimations() {
    const els = document.querySelectorAll(".pipeline__card, .upload__card");
    const observer = new IntersectionObserver(
      (entries) => entries.forEach((e) => { if (e.isIntersecting) e.target.classList.add("visible"); }),
      { threshold: 0.15 }
    );
    els.forEach((el) => observer.observe(el));
  }

  // ═══════════════════════════════════════════════════════════════════════════
  // INIT
  // ═══════════════════════════════════════════════════════════════════════════

  function init() {
    reicons();

    // Sheet Set 1 dropzone
    setupDropzone(
      dom.dropzoneCandidates, dom.inputCandidates,
      () => state.sheet1Files, (f) => { state.sheet1Files = f; },
      dom.filelistCandidates, dom.countCandidates, dom.clearCandidates
    );

    // Sheet Set 2 dropzone
    setupDropzone(
      dom.dropzoneEvaluators, dom.inputEvaluators,
      () => state.sheet2Files, (f) => { state.sheet2Files = f; },
      dom.filelistEvaluators, dom.countEvaluators, dom.clearEvaluators
    );

    // Per-card generate buttons
    dom.btnGenCandidates.addEventListener("click", () => processIndividual("sheet1"));
    dom.btnGenEvaluators.addEventListener("click", () => processIndividual("sheet2"));

    // Per-card download buttons
    dom.btnDlCandidates.addEventListener("click", () => downloadJob(state.sheet1JobId, dom.btnDlCandidates));
    dom.btnDlEvaluators.addEventListener("click", () => downloadJob(state.sheet2JobId, dom.btnDlEvaluators));

    // Merge button
    dom.btnProcess.addEventListener("click", startMerge);

    // Final merged CSV download
    dom.btnDownload.addEventListener("click", () => downloadJob(state.mergeJobId, dom.btnDownload));

    // Reset
    dom.btnNewJob.addEventListener("click", resetAll);

    setupNav();
    setupScrollAnimations();
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})();

"use strict";

/**
 * VisionVerify AI — Protected Analysis Dashboard Controller (index.html)
 * Protected by Supabase Auth Guard; uses local preview simulation until Python AI backend is activated.
 */

(function initDashboardPage(VV) {
  const RING_CIRCUMFERENCE = 106.8;
  const SCAN_PHASES = Object.freeze([
    { pct: 24, label: "EXIF & C2PA Taraması..." },
    { pct: 52, label: "ORB / AKAZE Analizi..." },
    { pct: 78, label: "Xception & CNN Çıkarımı..." },
    { pct: 100, label: "Scanning... %100" },
  ]);

  const pageState = {
    authCtx: null,
    currentRecord: null,
    pendingFile: null,
    pendingImageUrl: null,
    pendingDims: { width: 1920, height: 1280 },
    activeLayer: "faces",
    isAnalyzing: false,
  };

  const dom = {};

  function cacheDom() {
    const ids = {
      dropzone: "dropzone",
      fileInput: "file-input",
      fileLabel: "dash-file-label",
      btnAnalyze: "btn-start-analysis",
      btnAnalyzeText: "btn-start-analysis-text",
      btnChange: "btn-change-image",
      recentList: "dash-recent-list",
      resTag: "stage-resolution-tag",
      canvas: "dashboard-canvas",
      scanHud: "stage-scan-hud",
      scanStep: "scan-step-label",
      scanPct: "scan-percent-label",
      scanFill: "scan-progress-fill",
      verdictBox: "dash-verdict-box",
      verdictIcon: "dash-verdict-icon",
      verdictTitle: "dash-verdict-title",
      verdictSub: "dash-verdict-sub",
      classicPill: "dash-classic-pill",
      classicScore: "dash-classic-score",
      classicMatches: "dash-classic-matches",
      sparkLine: "dash-spark-line",
      aiPill: "dash-ai-pill",
      xceptionArc: "dash-xception-arc",
      xceptionVal: "dash-xception-val",
      cnnArc: "dash-cnn-arc",
      cnnVal: "dash-cnn-val",
      metaPill: "dash-meta-pill",
      metaExif: "dash-meta-exif",
      metaAiTag: "dash-meta-aitag",
      peopleTotal: "dash-people-total",
      peopleLines: "dash-people-lines",
      ageBars: "dash-age-bars",
      linkDetail: "link-current-detail",
      btnJson: "btn-dash-json",
      btnPdf: "btn-dash-pdf",
    };
    Object.entries(ids).forEach(([k, id]) => {
      dom[k] = document.getElementById(id);
    });
  }

  function setMiniRing(arcEl, fakePct) {
    const ratio = Math.max(0, Math.min(1, fakePct / 100));
    arcEl.style.strokeDashoffset = String(RING_CIRCUMFERENCE * (1 - ratio));
    arcEl.style.stroke = fakePct >= 50 ? "#EF4444" : fakePct >= 20 ? "#F59E0B" : "#10B981";
  }

  function renderRecentList() {
    dom.recentList.replaceChildren();
    const userId = pageState.authCtx?.user?.id;
    VV.demoStore.getRecords(userId).slice(0, 3).forEach((rec) => {
      const li = document.createElement("li");
      const link = VV.createEl("a", "recent-item");
      link.href = `details.html?id=${encodeURIComponent(rec.id)}`;

      const img = VV.createEl("img", "recent-thumb");
      img.src = rec.imageUrl;
      img.alt = rec.filename;

      const info = VV.createEl("div", "recent-info");
      info.appendChild(VV.createEl("span", "recent-name", rec.filename));
      info.appendChild(
        VV.createEl("span", `recent-status ${rec.verified ? "text-safe" : "text-danger"}`, rec.verified ? "Temiz" : "Risk")
      );

      link.append(img, info, VV.createEl("span", "material-symbols-rounded", "chevron_right"));
      li.appendChild(link);
      dom.recentList.appendChild(li);
    });
  }

  function renderRecord(record) {
    if (!record) {
      return;
    }
    pageState.currentRecord = record;

    dom.fileLabel.textContent = `${record.filename} • ${VV.formatBytes(record.sizeBytes)}`;
    dom.resTag.textContent = `${record.width} × ${record.height} px`;
    dom.linkDetail.href = `details.html?id=${encodeURIComponent(record.id)}`;

    dom.verdictBox.className = `verdict-banner verdict-banner--${record.verified ? "safe" : "warn"}`;
    dom.verdictIcon.textContent = record.verified ? "check_circle" : "warning";
    dom.verdictTitle.textContent = record.verified ? "GÖRSEL DOĞRULANDI" : "ŞÜPHELİ BULGU TESPİT EDİLDİ";
    dom.verdictSub.textContent = record.verified
      ? `Güven Skoru: %${record.trustScore.toFixed(1)} - Herhangi bir manipülasyon veya AI izi bulunmadı`
      : `Güven Skoru: %${record.trustScore.toFixed(1)} - Manipülasyon veya yapay zeka üretim izleri saptandı`;

    dom.classicPill.textContent = record.classic.isForged ? "Şüpheli" : "Temiz";
    dom.classicPill.className = `status-badge status-badge--${record.classic.isForged ? "warn" : "safe"}`;
    dom.classicScore.textContent = `%${record.classic.copyMovePct.toFixed(1)} (${record.classic.riskLabel})`;
    dom.classicScore.className = record.classic.isForged ? "text-warn" : "text-safe";
    dom.classicMatches.textContent = `${record.classic.matches} eşleşme`;
    dom.sparkLine.setAttribute("stroke", record.classic.isForged ? "#F59E0B" : "#10B981");

    dom.aiPill.textContent = record.ai.isAi ? "AI Şüphesi" : "Doğal Görüntü";
    dom.aiPill.className = `status-badge status-badge--${record.ai.isAi ? "danger" : "safe"}`;
    dom.xceptionVal.textContent = `%${record.ai.xceptionFakePct.toFixed(1)} Sahte`;
    dom.cnnVal.textContent = `%${record.ai.cnnFakePct.toFixed(1)} Sahte`;
    setMiniRing(dom.xceptionArc, record.ai.xceptionFakePct);
    setMiniRing(dom.cnnArc, record.ai.cnnFakePct);

    dom.metaPill.textContent = record.metadata.hasAiTag ? "AI Etiketi" : "Doğrulandı";
    dom.metaPill.className = `status-badge status-badge--${record.metadata.hasAiTag ? "warn" : "safe"}`;
    dom.metaExif.textContent = record.metadata.hasExif ? `Bulundu (${record.metadata.camera})` : "Bulunmadı";
    dom.metaAiTag.textContent = record.metadata.hasAiTag ? "Tespit Edildi" : "Bulunmadı";

    dom.peopleTotal.textContent = `${record.persons.length} Kişi`;
    dom.peopleLines.replaceChildren();
    record.persons.forEach((p) => {
      dom.peopleLines.appendChild(VV.createEl("p", "", `Kişi ${p.index}: ~${p.age} Yaş (${p.group})`));
    });

    dom.ageBars.replaceChildren();
    [14, 22, 34, 40, 28, 18, 12].forEach((h, idx) => {
      const bar = VV.createEl("span", "mini-bar");
      bar.style.height = `${record.persons.length > 1 && idx === 3 ? 42 : h}px`;
      dom.ageBars.appendChild(bar);
    });

    renderRecentList();
    VV.renderForensicCanvas(dom.canvas, record, pageState.activeLayer, false);
  }

  function validateFile(file) {
    if (!file) {
      return "Lütfen geçerli bir dosya seçin.";
    }
    const ext = VV.getExtension(file.name);
    const validExt = VV.config.allowedExtensions.includes(ext);
    const validMime = !file.type || VV.config.allowedMimeTypes.includes(file.type.toLowerCase());
    if (!validExt || !validMime) {
      return `Desteklenmeyen dosya formatı (.${ext || "?"}). Yalnızca JPEG, PNG ve GIF kabul edilir.`;
    }
    if (file.size > VV.config.maxUploadBytes) {
      return `Dosya boyutu 15 MB sınırını aşıyor (${VV.formatBytes(file.size)}).`;
    }
    return null;
  }

  function compressForPreview(img) {
    const maxSide = 760;
    const scale = Math.min(1, maxSide / Math.max(img.naturalWidth, img.naturalHeight));
    const c = document.createElement("canvas");
    c.width = Math.round(img.naturalWidth * scale);
    c.height = Math.round(img.naturalHeight * scale);
    c.getContext("2d").drawImage(img, 0, 0, c.width, c.height);
    return c.toDataURL("image/jpeg", 0.82);
  }

  function handleFileSelection(file) {
    const err = validateFile(file);
    if (err) {
      VV.showToast(err, "error");
      return;
    }

    const reader = new FileReader();
    reader.onload = () => {
      const rawUrl = String(reader.result || "");
      const img = new Image();
      img.onload = () => {
        pageState.pendingFile = file;
        pageState.pendingImageUrl = compressForPreview(img);
        pageState.pendingDims = { width: img.naturalWidth, height: img.naturalHeight };

        dom.fileLabel.textContent = `${file.name} • ${VV.formatBytes(file.size)}`;
        dom.resTag.textContent = `${img.naturalWidth} × ${img.naturalHeight} px`;
        dom.canvas.width = img.naturalWidth;
        dom.canvas.height = img.naturalHeight;
        dom.canvas.getContext("2d").drawImage(img, 0, 0);
        VV.showToast(`${file.name} yüklendi. 'Analizi Başlat' ile önizleyebilirsiniz.`, "info");
      };
      img.onerror = () => VV.showToast("Görsel dosyası okunamadı.", "error");
      img.src = rawUrl;
    };
    reader.readAsDataURL(file);
  }

  function buildPreviewRecord(file, imageUrl, dims) {
    const ext = VV.getExtension(file.name).toUpperCase();
    const suspicious = file.name.toLowerCase().includes("ai") || file.name.toLowerCase().includes("fake");
    const userId = pageState.authCtx?.user?.id;
    const count = VV.demoStore.getRecords(userId).length;
    const id = `VV-2026-00${43 + count}`;

    return {
      id,
      imageUrl,
      filename: file.name,
      format: ext === "JPG" ? "JPEG" : ext,
      sizeBytes: file.size,
      width: dims.width,
      height: dims.height,
      dateLabel: VV.formatDateStamp(new Date()),
      daysAgo: 0,
      sha256: VV.makeShortHash(`${file.name}-${file.size}-${Date.now()}`),
      verified: !suspicious,
      trustScore: suspicious ? 46.2 : 94.1,
      classic: {
        isForged: suspicious,
        copyMovePct: suspicious ? 22.8 : 1.7,
        thresholdPct: 15.0,
        matches: suspicious ? 134 : 49,
        riskLabel: suspicious ? "Manipülasyon Şüphesi" : "Çok Düşük Risk",
      },
      ai: {
        isAi: suspicious,
        xceptionFakePct: suspicious ? 76.5 : 2.1,
        cnnFakePct: suspicious ? 69.8 : 2.9,
        verdict: suspicious ? "AI Üretimi / Manipülasyon Şüphesi" : "Doğal / AI Üretimi Değil",
      },
      metadata: {
        hasExif: !suspicious,
        hasAiTag: suspicious,
        shortStatus: suspicious ? "EXIF Yok • AI Manipülasyon İzi" : "EXIF Var • AI İzi Yok",
        camera: suspicious ? "Bilinmiyor" : "Standart Kamera / Mobil Sensör",
        software: suspicious ? "Stable Diffusion / Generative AI" : "Bulunmadı (Müdahale yok)",
        aiTagDetail: suspicious ? "PNG/XMP bloğunda AI üretici parametresi bulundu" : "Tarandı, AI üretici imzası bulunmadı (Doğal)",
        captureDate: VV.formatDateStamp(new Date()),
      },
      persons: [
        { index: 1, label: "Kişi #01", group: "Genç Yetişkin", age: 24, confidence: 95.2, bboxNorm: { x1: 0.24, y1: 0.22, x2: 0.44, y2: 0.56 } },
        { index: 2, label: "Kişi #02", group: "Genç Yetişkin", age: 28, confidence: 91.4, bboxNorm: { x1: 0.54, y1: 0.26, x2: 0.74, y2: 0.58 } },
      ],
      demographics: "Genç Yetişkin Grubu (18-30 Yaş)",
      forensicSummary: "Not: Python AI motoru bir sonraki aşamada bağlanacaktır; şu an önizleme simülasyon sonucu gösterilmektedir.",
    };
  }

  async function runAnalysis() {
    if (pageState.isAnalyzing) {
      return;
    }
    pageState.isAnalyzing = true;
    dom.btnAnalyze.disabled = true;
    dom.btnAnalyzeText.textContent = "Analiz Ediliyor...";
    dom.scanHud.classList.remove("hidden");

    try {
      for (const phase of SCAN_PHASES) {
        dom.scanStep.textContent = phase.label;
        dom.scanPct.textContent = `%${phase.pct}`;
        dom.scanFill.style.width = `${phase.pct}%`;
        await VV.delay(280);
      }

      let record = pageState.currentRecord;
      if (pageState.pendingFile && pageState.pendingImageUrl) {
        record = buildPreviewRecord(pageState.pendingFile, pageState.pendingImageUrl, pageState.pendingDims);
        if (pageState.authCtx?.preferences?.save_history !== false) {
          VV.demoStore.addRecord(pageState.authCtx.user.id, record);
        }
        pageState.pendingFile = null;
        pageState.pendingImageUrl = null;
      }

      setLayer("faces");
      renderRecord(record);
      VV.showToast(`Önizleme analizi tamamlandı: ${record.filename}`, "success");
    } finally {
      pageState.isAnalyzing = false;
      dom.btnAnalyze.disabled = false;
      dom.btnAnalyzeText.textContent = "Analizi Başlat";
      dom.scanHud.classList.add("hidden");
    }
  }

  function setLayer(layerName) {
    pageState.activeLayer = layerName;
    document.querySelectorAll("[data-dash-layer]").forEach((btn) => {
      const active = btn.dataset.dashLayer === layerName;
      btn.classList.toggle("active", active);
      btn.setAttribute("aria-selected", String(active));
    });
  }

  function wireEvents() {
    const stop = (e) => {
      e.preventDefault();
      e.stopPropagation();
    };
    ["dragenter", "dragover"].forEach((evt) => {
      dom.dropzone.addEventListener(evt, (e) => {
        stop(e);
        dom.dropzone.classList.add("is-dragover");
      });
    });
    ["dragleave", "drop"].forEach((evt) => {
      dom.dropzone.addEventListener(evt, (e) => {
        stop(e);
        dom.dropzone.classList.remove("is-dragover");
      });
    });
    dom.dropzone.addEventListener("drop", (e) => {
      const file = e.dataTransfer?.files?.[0];
      if (file) {
        handleFileSelection(file);
      }
    });
    dom.dropzone.addEventListener("click", () => dom.fileInput.click());
    dom.dropzone.addEventListener("keydown", (e) => {
      if (e.key === "Enter" || e.key === " ") {
        e.preventDefault();
        dom.fileInput.click();
      }
    });
    dom.btnChange.addEventListener("click", () => dom.fileInput.click());
    dom.fileInput.addEventListener("change", (e) => {
      const file = e.target.files?.[0];
      if (file) {
        handleFileSelection(file);
      }
    });

    dom.btnAnalyze.addEventListener("click", runAnalysis);
    dom.btnJson.addEventListener("click", () => VV.exportJson(pageState.currentRecord));
    dom.btnPdf.addEventListener("click", () => VV.exportPdf(pageState.currentRecord));

    document.querySelectorAll("[data-dash-layer]").forEach((btn) => {
      btn.addEventListener("click", () => {
        setLayer(btn.dataset.dashLayer);
        VV.renderForensicCanvas(dom.canvas, pageState.currentRecord, pageState.activeLayer, false);
      });
    });
  }

  document.addEventListener("DOMContentLoaded", async () => {
    const authCtx = await VV.auth.requireAuth();
    if (!authCtx) {
      return;
    }
    pageState.authCtx = authCtx;
    cacheDom();
    wireEvents();
    renderRecord(VV.demoStore.getRecords(authCtx.user.id)[0]);
  });
})(window.VV);

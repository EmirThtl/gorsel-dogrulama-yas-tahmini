"use strict";

/**
 * VisionVerify AI — Protected Analysis Dashboard Controller (index.html)
 * Connects live to https://api.emirthtl.me with Supabase Auth Bearer JWT.
 */

(function initDashboardPage(VV) {
  const RING_CIRCUMFERENCE = 106.8;
  const pageState = {
    authCtx: null,
    currentRecord: null,
    pendingFile: null,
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

  function renderRecentList(items) {
    dom.recentList.replaceChildren();
    if (!items || items.length === 0) {
      dom.recentList.appendChild(VV.createEl("li", "recent-status", "Henüz analiz kaydı yok."));
      return;
    }

    items.slice(0, 3).forEach((rec) => {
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

  function renderEmptyState() {
    dom.fileLabel.textContent = "Henüz görsel seçilmedi";
    dom.resTag.textContent = "Bekleniyor";
    dom.verdictTitle.textContent = "ANALİZ BEKLENİYOR";
    dom.verdictSub.textContent = "Sol panelden bir görsel yükleyip 'Analizi Başlat' butonuna basın.";
    dom.classicScore.textContent = "—";
    dom.classicMatches.textContent = "0 eşleşme";
    dom.xceptionVal.textContent = "—";
    dom.cnnVal.textContent = "—";
    dom.metaExif.textContent = "—";
    dom.metaAiTag.textContent = "—";
    dom.peopleTotal.textContent = "0 Kişi";
    dom.peopleLines.replaceChildren();
    VV.drawEmptyCanvas(dom.canvas, "Sol panelden görsel yükleyin ve Analizi Başlat'a tıklayın");
  }

  function renderRecord(record) {
    if (!record) {
      renderEmptyState();
      return;
    }
    pageState.currentRecord = record;

    dom.fileLabel.textContent = `${record.filename} • ${VV.formatBytes(record.sizeBytes)}`;
    dom.resTag.textContent = `${record.width} × ${record.height} px`;
    dom.linkDetail.href = `details.html?id=${encodeURIComponent(record.id)}`;

    const hasExif = Boolean(record.metadata.hasExif);
    dom.verdictBox.className = `verdict-banner verdict-banner--${record.verified ? "safe" : "warn"}`;
    dom.verdictIcon.textContent = record.verified ? "check_circle" : "warning";
    if (!record.verified) {
      dom.verdictTitle.textContent = "AI / MANİPÜLASYON ŞÜPHESİ";
      dom.verdictSub.textContent = `Güven Skoru: %${record.trustScore.toFixed(1)} - Yapay zeka üretimi veya manipülasyon izleri saptandı`;
    } else if (hasExif) {
      dom.verdictTitle.textContent = "GÖRSEL DOĞRULANDI";
      dom.verdictSub.textContent = `Güven Skoru: %${record.trustScore.toFixed(1)} - Kamera EXIF mevcut, manipülasyon veya AI izi bulunmadı`;
    } else {
      dom.verdictTitle.textContent = "DÜŞÜK RİSK (METADATA EKSİK)";
      dom.verdictSub.textContent = `Güven Skoru: %${record.trustScore.toFixed(1)} - Belirgin AI izi yok ancak EXIF/C2PA bulunmadığından nötr değerlendirildi`;
    }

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

    if (record.metadata.hasAiTag) {
      dom.metaPill.textContent = "AI Etiketi";
      dom.metaPill.className = "status-badge status-badge--danger";
    } else if (hasExif) {
      dom.metaPill.textContent = "EXIF Doğrulandı";
      dom.metaPill.className = "status-badge status-badge--safe";
    } else {
      dom.metaPill.textContent = "Belirsiz / Eksik";
      dom.metaPill.className = "status-badge status-badge--neutral";
    }
    dom.metaExif.textContent = hasExif ? `Bulundu (${record.metadata.camera})` : "Bulunmadı (Nötr)";
    dom.metaAiTag.textContent = record.metadata.hasAiTag ? "Tespit Edildi" : "Bulunmadı (Kanıt Yok)";

    dom.peopleTotal.textContent = `${record.persons.length} Kişi`;
    dom.peopleLines.replaceChildren();
    if (record.persons.length === 0) {
      dom.peopleLines.appendChild(VV.createEl("p", "", "Görselde kişi tespit edilmedi."));
    } else {
      record.persons.forEach((p) => {
        const ageText = p.age !== null && p.age !== undefined ? `~${Math.round(p.age)} Yaş` : "Yüz Yok";
        dom.peopleLines.appendChild(VV.createEl("p", "", `Kişi ${p.index}: ${ageText} (${p.group})`));
      });
    }

    dom.ageBars.replaceChildren();
    [14, 22, 34, 40, 28, 18, 12].forEach((h, idx) => {
      const bar = VV.createEl("span", "mini-bar");
      bar.style.height = `${record.persons.length > 0 && idx === 3 ? 42 : h}px`;
      dom.ageBars.appendChild(bar);
    });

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
      return `Desteklenmeyen dosya formatı (.${ext || "?"}). Yalnızca JPEG, PNG, GIF ve WEBP kabul edilir.`;
    }
    if (file.size > VV.config.maxUploadBytes) {
      return `Dosya boyutu 15 MB sınırını aşıyor (${VV.formatBytes(file.size)}).`;
    }
    return null;
  }

  function handleFileSelection(file) {
    const err = validateFile(file);
    if (err) {
      VV.showToast(err, "error");
      return;
    }

    const objectUrl = URL.createObjectURL(file);
    const img = new Image();
    img.onload = () => {
      URL.revokeObjectURL(objectUrl);
      pageState.pendingFile = file;
      dom.fileLabel.textContent = `${file.name} • ${VV.formatBytes(file.size)}`;
      dom.resTag.textContent = `${img.naturalWidth} × ${img.naturalHeight} px`;
      dom.canvas.width = img.naturalWidth;
      dom.canvas.height = img.naturalHeight;
      dom.canvas.getContext("2d").drawImage(img, 0, 0);
      VV.showToast(`${file.name} hazır. 'Analizi Başlat' ile canlı sunucuda analiz edebilirsiniz.`, "info");
    };
    img.onerror = () => {
      URL.revokeObjectURL(objectUrl);
      VV.showToast("Görsel dosyası okunamadı.", "error");
    };
    img.src = objectUrl;
  }

  async function loadInitialFromBackend() {
    try {
      const res = await VV.api.listAnalyses({ page: 1, pageSize: 3 });
      renderRecentList(res.items);
      renderRecord(res.items[0] || null);
    } catch (err) {
      renderRecentList([]);
      renderEmptyState();
      VV.showToast(
        (err && err.message) || "API sunucusuna (api.emirthtl.me) bağlanılamadı.",
        err && err.status === 401 ? "error" : "info"
      );
    }
  }

  async function runAnalysis() {
    if (pageState.isAnalyzing) {
      return;
    }
    if (!pageState.pendingFile) {
      VV.showToast("Lütfen önce sol panelden bir görsel yükleyin.", "info");
      return;
    }

    pageState.isAnalyzing = true;
    dom.btnAnalyze.disabled = true;
    dom.btnAnalyzeText.textContent = "Analiz Ediliyor...";
    dom.scanHud.classList.remove("hidden");
    dom.scanStep.textContent = "api.emirthtl.me sunucusuna gönderiliyor...";
    dom.scanPct.textContent = "%35";
    dom.scanFill.style.width = "35%";

    try {
      const prefs = pageState.authCtx?.preferences || {};
      dom.scanStep.textContent = "ORB/AKAZE, AI & Yaş analizi çalışıyor...";
      dom.scanPct.textContent = "%75";
      dom.scanFill.style.width = "75%";

      const record = await VV.api.analyzeImage(
        pageState.pendingFile,
        prefs.default_analysis_mode || "standard",
        prefs.save_history !== false
      );

      dom.scanStep.textContent = "Supabase Storage & DB kaydı tamamlandı";
      dom.scanPct.textContent = "%100";
      dom.scanFill.style.width = "100%";

      pageState.pendingFile = null;
      setLayer("faces");
      renderRecord(record);

      const history = await VV.api.listAnalyses({ page: 1, pageSize: 3 });
      renderRecentList(history.items);
      VV.showToast(`Canlı analiz tamamlandı ve kaydedildi: #${record.id}`, "success");
    } catch (err) {
      VV.showToast(err.message || "Analiz sunucusuna ulaşılamadı.", "error");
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
    await loadInitialFromBackend();
  });
})(window.VV);

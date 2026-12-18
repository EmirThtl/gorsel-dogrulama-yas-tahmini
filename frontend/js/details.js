"use strict";

/**
 * VisionVerify AI — Protected Forensic Analysis Details Controller (details.html)
 * Connects live to GET https://api.emirthtl.me/api/analyses/{report_code}.
 */

(function initDetailsPage(VV) {
  let activeLayer = "faces";
  let currentRecord = null;
  const dom = {};

  function cacheDom() {
    const ids = {
      breadcrumbId: "detail-breadcrumb-id",
      heading: "detail-heading",
      metaLine: "detail-meta-line",
      btnPdf: "btn-detail-pdf",
      btnJson: "btn-detail-json",
      canvas: "detail-canvas",
      specStrip: "detail-spec-strip",
      summaryBox: "detail-summary-box",
      summaryBadge: "detail-summary-badge",
      summaryText: "detail-summary-text",
      classicRate: "detail-classic-rate",
      classicPoints: "detail-classic-points",
      xceptionLabel: "detail-xception-label",
      xceptionBar: "detail-xception-bar",
      cnnLabel: "detail-cnn-label",
      cnnBar: "detail-cnn-bar",
      aiVerdict: "detail-ai-verdict",
      metaGrid: "detail-meta-grid",
      peopleCards: "detail-people-cards",
      demographics: "detail-demographics",
    };
    Object.entries(ids).forEach(([k, id]) => {
      dom[k] = document.getElementById(id);
    });
  }

  function renderDetails(rec) {
    if (!rec) {
      return;
    }
    currentRecord = rec;

    dom.breadcrumbId.textContent = `Detaylı Rapor: #${rec.id}`;
    dom.heading.textContent = `Analiz Detayları • #${rec.id}`;
    const statusText = rec.verified
      ? `Doğrulandı (%${rec.trustScore.toFixed(1)} Güven)`
      : `Şüpheli (%${rec.trustScore.toFixed(1)} Güven)`;
    dom.metaLine.textContent =
      `Dosya: ${rec.filename} (${VV.formatBytes(rec.sizeBytes)}) • Tarih: ${rec.dateLabel} • SHA-256 Hash: ${rec.sha256} • Durum: ${statusText}`;

    const facesFound = rec.persons.filter((p) => p.faceDetected !== false).length;
    dom.specStrip.replaceChildren();
    [
      ["Görüntü Boyutu:", `${rec.width}x${rec.height} px`],
      ["YOLOv8 İnsan Tespiti:", String(rec.persons.length)],
      ["Algılanan Yüz:", String(facesFound)],
    ].forEach(([label, value]) => {
      const item = document.createElement("span");
      item.append(document.createTextNode(`${label} `), VV.createEl("strong", "", value));
      dom.specStrip.appendChild(item);
    });

    dom.summaryBox.className = `forensic-summary forensic-summary--${rec.verified ? "safe" : "warn"}`;
    dom.summaryBadge.className = `status-badge status-badge--${rec.verified ? "safe" : "warn"}`;
    dom.summaryBadge.textContent = rec.verified
      ? "✓ MANİPÜLASYON TESPİT EDİLMEDİ (DOĞAL GÖRSEL)"
      : "⚠ MANİPÜLASYON / AI İZİ ŞÜPHESİ";
    dom.summaryText.textContent = rec.forensicSummary;

    dom.classicRate.textContent =
      `%${rec.classic.copyMovePct.toFixed(1)} (Eşik Değeri: %${rec.classic.thresholdPct.toFixed(1)} - ${rec.classic.isForged ? "Riskli" : "Güvenli"})`;
    dom.classicPoints.textContent = `${rec.classic.matches} eşleşen nokta`;

    const xNatural = (100 - rec.ai.xceptionFakePct).toFixed(1);
    const cNatural = (100 - rec.ai.cnnFakePct).toFixed(1);
    dom.xceptionLabel.textContent = `%${rec.ai.xceptionFakePct.toFixed(1)} Sahtelik / %${xNatural} Doğal`;
    dom.cnnLabel.textContent = `%${rec.ai.cnnFakePct.toFixed(1)} Sahtelik / %${cNatural} Doğal`;
    dom.xceptionBar.style.width = `${rec.ai.isAi ? rec.ai.xceptionFakePct : xNatural}%`;
    dom.xceptionBar.style.backgroundColor = rec.ai.isAi ? "#EF4444" : "#10B981";
    dom.cnnBar.style.width = `${rec.ai.isAi ? rec.ai.cnnFakePct : cNatural}%`;
    dom.cnnBar.style.backgroundColor = rec.ai.isAi ? "#F59E0B" : "#10B981";
    dom.aiVerdict.textContent = rec.ai.verdict;

    dom.metaGrid.replaceChildren();
    [
      ["Kamera / Cihaz:", rec.metadata.camera],
      ["Yazılım İzleri:", rec.metadata.software],
      ["AI Tag / C2PA / XMP:", rec.metadata.aiTagDetail],
      ["Orijinal Çekim Tarihi:", rec.metadata.captureDate],
    ].forEach(([k, v]) => {
      const box = VV.createEl("div", "meta-kv-item");
      box.append(VV.createEl("dt", "", k), VV.createEl("dd", "", v));
      dom.metaGrid.appendChild(box);
    });

    dom.peopleCards.replaceChildren();
    if (rec.persons.length === 0) {
      dom.peopleCards.appendChild(VV.createEl("p", "demographics-note", "Görselde kişi tespit edilmedi."));
    } else {
      rec.persons.forEach((p) => {
        const card = VV.createEl("div", "detail-person-card");
        const thumb = VV.createEl("img", "detail-person-thumb");
        thumb.src = rec.imageUrl;
        thumb.alt = p.label;

        const ageText = p.age !== null && p.age !== undefined ? `~${Math.round(p.age)}` : "Yüz Yok";
        const info = VV.createEl("div", "detail-person-info");
        info.append(
          VV.createEl("strong", "", `${p.label}: ${p.group}`),
          VV.createEl("span", "", `Tahmini Yaş: ${ageText} (Güven: %${Number(p.confidence).toFixed(1)})`)
        );
        card.append(thumb, info);
        dom.peopleCards.appendChild(card);
      });
    }
    dom.demographics.textContent = `Demographics: ${rec.demographics}`;

    VV.renderForensicCanvas(dom.canvas, rec, activeLayer, true);
  }

  async function loadRecord() {
    const params = new URLSearchParams(window.location.search);
    const requestedId = params.get("id");
    try {
      let record = null;
      if (requestedId) {
        record = await VV.api.getAnalysisDetail(requestedId);
      } else {
        const list = await VV.api.listAnalyses({ page: 1, pageSize: 1 });
        record = list.items[0] || null;
      }

      if (!record) {
        dom.summaryText.textContent = "Veritabanında görüntülenecek analiz kaydı bulunamadı.";
        VV.drawEmptyCanvas(dom.canvas, "Henüz analiz kaydı yok");
        return;
      }
      renderDetails(record);
    } catch (err) {
      dom.summaryText.textContent = err.message || "Analiz detayı sunucudan alınamadı.";
      VV.drawEmptyCanvas(dom.canvas, "API sunucusuna (api.emirthtl.me) bağlanılamadı");
    }
  }

  document.addEventListener("DOMContentLoaded", async () => {
    const authCtx = await VV.auth.requireAuth();
    if (!authCtx) {
      return;
    }

    cacheDom();
    await loadRecord();

    dom.btnJson.addEventListener("click", () => VV.exportJson(currentRecord));
    dom.btnPdf.addEventListener("click", () => VV.exportPdf(currentRecord));

    document.querySelectorAll("[data-detail-layer]").forEach((btn) => {
      btn.addEventListener("click", () => {
        activeLayer = btn.dataset.detailLayer;
        document.querySelectorAll("[data-detail-layer]").forEach((b) => {
          b.classList.toggle("active", b === btn);
        });
        VV.renderForensicCanvas(dom.canvas, currentRecord, activeLayer, true);
      });
    });
  });
})(window.VV);

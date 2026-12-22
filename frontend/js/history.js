"use strict";

/**
 * VisionVerify AI — Korumalı Analiz Geçmişi ve Arşiv Denetleyicisi (history.html)
 * Supabase Auth JWT ile GET https://api.emirthtl.me/api/analyses uç noktasına canlı bağlanır.
 */

(function initHistoryPage(VV) {
  let currentPage = 1;
  const filters = { q: "", date: "all", status: "all", people: "all" };
  const dom = {};

  function cacheDom() {
    const ids = {
      kpiTotal: "hist-kpi-total",
      kpiSafe: "hist-kpi-safe",
      kpiRisk: "hist-kpi-risk",
      search: "hist-search",
      filterDate: "hist-filter-date",
      filterStatus: "hist-filter-status",
      filterPeople: "hist-filter-people",
      btnClear: "btn-hist-clear",
      tbody: "history-table-body",
      emptyMsg: "history-empty-msg",
      pageInfo: "hist-pagination-info",
      pageControls: "hist-pagination-controls",
    };
    Object.entries(ids).forEach(([k, id]) => {
      dom[k] = document.getElementById(id);
    });
  }

  function formatAges(persons) {
    if (!persons || persons.length === 0) {
      return ["—"];
    }
    if (persons.length <= 2) {
      return persons.map((p) => `Kişi ${p.index}: ${VV.formatAgeRange(p, false)}`);
    }
    const valid = persons.filter((p) => p.faceDetected !== false && p.age !== null && p.age !== undefined);
    if (valid.length === 0) {
      return ["—"];
    }
    if (valid.length <= 4) {
      return [`${valid.map((p) => VV.formatAgeRange(p, true)).join(", ")} Yaş`];
    }
    const mins = valid.map((p) => (p.ageMin !== null && p.ageMin !== undefined ? p.ageMin : Math.max(1, Math.round(p.age) - 3)));
    const maxs = valid.map((p) => (p.ageMax !== null && p.ageMax !== undefined ? p.ageMax : Math.round(p.age) + 3));
    return [`${Math.min(...mins)} - ${Math.max(...maxs)} Yaş (${valid.length} yüz)`];
  }

  function renderPagination(totalItems, totalPages, pageSize) {
    dom.pageControls.replaceChildren();
    const start = totalItems === 0 ? 0 : (currentPage - 1) * pageSize + 1;
    const end = Math.min(totalItems, currentPage * pageSize);
    dom.pageInfo.textContent = `${totalItems} kayıttan ${start}-${end} arası gösteriliyor`;

    const prev = VV.createEl("button", "page-btn", "< Önceki");
    prev.disabled = currentPage <= 1;
    prev.addEventListener("click", () => {
      currentPage -= 1;
      fetchAndRender();
    });
    dom.pageControls.appendChild(prev);

    for (let p = 1; p <= totalPages; p += 1) {
      const btn = VV.createEl("button", `page-btn ${p === currentPage ? "active" : ""}`, String(p));
      btn.addEventListener("click", () => {
        currentPage = p;
        fetchAndRender();
      });
      dom.pageControls.appendChild(btn);
    }

    const next = VV.createEl("button", "page-btn", "Sonraki >");
    next.disabled = currentPage >= totalPages;
    next.addEventListener("click", () => {
      currentPage += 1;
      fetchAndRender();
    });
    dom.pageControls.appendChild(next);
  }

  async function fetchAndRender() {
    try {
      const data = await VV.api.listAnalyses({
        ...filters,
        page: currentPage,
        pageSize: VV.config.pageSize,
      });

      dom.kpiTotal.textContent = String(data.kpi.total);
      dom.kpiSafe.textContent = String(data.kpi.verified);
      dom.kpiRisk.textContent = String(data.kpi.risk);

      dom.tbody.replaceChildren();
      const hasActiveFilters =
        Boolean(filters.q.trim()) ||
        filters.date !== "all" ||
        filters.status !== "all" ||
        filters.people !== "all";
      dom.emptyMsg.textContent = hasActiveFilters
        ? "Seçili filtrelere uygun analiz kaydı bulunamadı."
        : "Bu hesaba ait henüz analiz kaydı bulunmuyor.";
      dom.emptyMsg.classList.toggle("hidden", data.items.length > 0);

      data.items.forEach((rec) => {
        const tr = document.createElement("tr");

        const tdImg = document.createElement("td");
        const thumb = VV.createEl("img", "table-thumb");
        thumb.src = rec.imageUrl;
        thumb.alt = rec.filename;
        tdImg.appendChild(thumb);

        const tdFile = document.createElement("td");
        tdFile.appendChild(VV.createEl("span", "file-cell-name", rec.filename));
        tdFile.appendChild(VV.createEl("span", "file-cell-sub", `${VV.formatBytes(rec.sizeBytes)}, ${rec.format}`));

        const tdDate = VV.createEl("td", "mono", rec.dateLabel);
        const tdCount = VV.createEl("td", "", `${rec.persons.length} Kişi`);

        const tdAges = document.createElement("td");
        formatAges(rec.persons).forEach((line) => tdAges.appendChild(VV.createEl("div", "", line)));

        const tdMeta = VV.createEl("td", rec.verified ? "" : "text-warn", rec.metadata.shortStatus);

        const tdScore = document.createElement("td");
        const pill = VV.createEl("span", `score-pill score-pill--${rec.verified ? "safe" : "warn"}`);
        pill.appendChild(VV.createEl("span", "", `${rec.verified ? "✓" : "⚠"} %${rec.trustScore.toFixed(1)}`));
        pill.appendChild(VV.createEl("span", "", rec.verified ? "Doğrulandı" : "Şüpheli / Risk"));
        tdScore.appendChild(pill);

        const tdAct = document.createElement("td");
        const actions = VV.createEl("div", "row-actions");

        const detailLink = VV.createEl("a", "btn btn-outline btn-sm");
        detailLink.href = `details.html?id=${encodeURIComponent(rec.id)}`;
        detailLink.append(VV.createEl("span", "material-symbols-rounded", "visibility"), VV.createEl("span", "", "Detaylar"));

        const pdfBtn = VV.createEl("button", "btn btn-outline btn-sm");
        pdfBtn.type = "button";
        pdfBtn.append(VV.createEl("span", "material-symbols-rounded", "download"), VV.createEl("span", "", "PDF Rapor"));
        pdfBtn.addEventListener("click", () => VV.exportPdf(rec));

        actions.append(detailLink, pdfBtn);
        tdAct.appendChild(actions);

        tr.append(tdImg, tdFile, tdDate, tdCount, tdAges, tdMeta, tdScore, tdAct);
        dom.tbody.appendChild(tr);
      });

      renderPagination(data.total_filtered, data.total_pages, data.page_size);
    } catch (err) {
      dom.tbody.replaceChildren();
      if (err && err.status === 401) {
        dom.emptyMsg.textContent = "Oturum süreniz dolmuş olabilir. Lütfen çıkış yapıp tekrar giriş yapın.";
      } else {
        dom.emptyMsg.textContent = VV.translateRuntimeError(
          err,
          "Analiz geçmişi yüklenemedi. Lütfen sayfayı yenileyip tekrar deneyin."
        );
      }
      dom.emptyMsg.classList.remove("hidden");
    }
  }

  function applyFilters() {
    filters.q = dom.search.value;
    filters.date = dom.filterDate.value;
    filters.status = dom.filterStatus.value;
    filters.people = dom.filterPeople.value;
    currentPage = 1;
    fetchAndRender();
  }

  document.addEventListener("DOMContentLoaded", async () => {
    const authCtx = await VV.auth.requireAuth();
    if (!authCtx) {
      return;
    }

    cacheDom();
    dom.search.addEventListener("input", applyFilters);
    dom.filterDate.addEventListener("change", applyFilters);
    dom.filterStatus.addEventListener("change", applyFilters);
    dom.filterPeople.addEventListener("change", applyFilters);
    dom.btnClear.addEventListener("click", () => {
      dom.search.value = "";
      dom.filterDate.value = "all";
      dom.filterStatus.value = "all";
      dom.filterPeople.value = "all";
      applyFilters();
    });

    await fetchAndRender();
  });
})(window.VV);

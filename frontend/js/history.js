"use strict";

/**
 * VisionVerify AI — Protected History & Archive Controller (history.html)
 */

(function initHistoryPage(VV) {
  let authCtx = null;
  let currentPage = 1;
  const filters = { query: "", date: "all", status: "all", people: "all" };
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
      return persons.map((p) => `Kişi ${p.index}: ~${p.age} Yaş`);
    }
    return [`${persons.map((p) => `~${p.age}`).join(", ")} Yaş`];
  }

  function getFilteredRecords(allRecords) {
    const q = filters.query.trim().toLowerCase();
    return allRecords.filter((rec) => {
      const okQuery = !q || rec.filename.toLowerCase().includes(q) || rec.dateLabel.toLowerCase().includes(q);
      const okStatus =
        filters.status === "all" ||
        (filters.status === "verified" && rec.verified) ||
        (filters.status === "risk" && !rec.verified);
      const okPeople =
        filters.people === "all" ||
        (filters.people === "1" && rec.persons.length === 1) ||
        (filters.people === "2+" && rec.persons.length >= 2);
      const okDate =
        filters.date === "all" ||
        (filters.date === "today" && rec.daysAgo === 0) ||
        (filters.date === "week" && rec.daysAgo <= 7) ||
        (filters.date === "month" && rec.daysAgo <= 30);
      return okQuery && okStatus && okPeople && okDate;
    });
  }

  function renderPagination(totalItems, totalPages) {
    dom.pageControls.replaceChildren();
    const start = totalItems === 0 ? 0 : (currentPage - 1) * VV.config.pageSize + 1;
    const end = Math.min(totalItems, currentPage * VV.config.pageSize);
    dom.pageInfo.textContent = `${totalItems} kayıttan ${start}-${end} arası gösteriliyor`;

    const prev = VV.createEl("button", "page-btn", "< Önceki");
    prev.disabled = currentPage <= 1;
    prev.addEventListener("click", () => {
      currentPage -= 1;
      renderTable();
    });
    dom.pageControls.appendChild(prev);

    for (let p = 1; p <= totalPages; p += 1) {
      const btn = VV.createEl("button", `page-btn ${p === currentPage ? "active" : ""}`, String(p));
      btn.addEventListener("click", () => {
        currentPage = p;
        renderTable();
      });
      dom.pageControls.appendChild(btn);
    }

    const next = VV.createEl("button", "page-btn", "Sonraki >");
    next.disabled = currentPage >= totalPages;
    next.addEventListener("click", () => {
      currentPage += 1;
      renderTable();
    });
    dom.pageControls.appendChild(next);
  }

  function renderTable() {
    const allRecords = VV.demoStore.getRecords(authCtx.user.id);
    const safeCount = allRecords.filter((r) => r.verified).length;
    dom.kpiTotal.textContent = String(allRecords.length);
    dom.kpiSafe.textContent = String(safeCount);
    dom.kpiRisk.textContent = String(allRecords.length - safeCount);

    const filtered = getFilteredRecords(allRecords);
    const totalPages = Math.max(1, Math.ceil(filtered.length / VV.config.pageSize));
    currentPage = Math.min(currentPage, totalPages);

    const startIdx = (currentPage - 1) * VV.config.pageSize;
    const slice = filtered.slice(startIdx, startIdx + VV.config.pageSize);

    dom.tbody.replaceChildren();
    dom.emptyMsg.classList.toggle("hidden", slice.length > 0);

    slice.forEach((rec) => {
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

    renderPagination(filtered.length, totalPages);
  }

  function applyFilters() {
    filters.query = dom.search.value;
    filters.date = dom.filterDate.value;
    filters.status = dom.filterStatus.value;
    filters.people = dom.filterPeople.value;
    currentPage = 1;
    renderTable();
  }

  document.addEventListener("DOMContentLoaded", async () => {
    authCtx = await VV.auth.requireAuth();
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

    renderTable();
  });
})(window.VV);

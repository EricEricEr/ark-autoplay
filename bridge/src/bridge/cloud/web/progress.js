"use strict";
let latest = null;
let selected = "prescribed";
let loading = false;
let currentPage = 1;
const pageSize = 100;
const el = id => document.getElementById(id);
const count = value => Number(value || 0).toLocaleString("zh-CN");
function appendStage(tr, row, rightSide) {
  if (!row) {
    for (let index = 0; index < 5; index++) {
      const cell = document.createElement("td");
      cell.className = "stage-blank";
      cell.setAttribute("aria-hidden", "true");
      tr.append(cell);
    }
    return;
  }
  const name = document.createElement("td");
  name.className = "stage-name" + (rightSide ? " stage-group-start" : "");
  const code = document.createElement("span");
  code.className = "stage-code";
  code.textContent = row.display_code || row.code;
  code.title = row.name || row.display_code || row.code;
  const mode = document.createElement("span");
  mode.className = "stage-mode mode-" + row.mode;
  mode.textContent = row.mode_label;
  name.append(code, mode);
  const captionText = row.category === "campaign" ? row.group_name + " · " + row.code : row.category === "main" ? "" : row.group_name;
  if (captionText) {
    const caption = document.createElement("span");
    caption.className = "stage-caption";
    caption.textContent = captionText;
    caption.title = captionText;
    name.append(caption);
  }
  tr.append(name);
  for (const key of ["accepted", "attempted", "won", "in_flight"]) {
    const cell = document.createElement("td");
    cell.textContent = count(row[key]);
    if (key === "accepted") cell.className = "number-accepted";
    if (key === "in_flight" && row[key]) cell.className = "number-flight";
    tr.append(cell);
  }
}
function render() {
  if (!latest) return;
  const group = latest.datasets[selected];
  const totals = group.totals;
  for (const key of ["accepted", "attempted", "in_flight", "review"]) el(key).textContent = count(totals[key]);
  el("covered").textContent = count(totals.covered_stages);
  el("catalog").textContent = count(latest.catalog_stages);
  const percentage = latest.catalog_stages ? Math.min(100, 100 * totals.covered_stages / latest.catalog_stages) : 0;
  el("coverage-fill").style.width = percentage + "%";
  document.querySelector(".coverage-track").setAttribute("aria-valuenow", percentage.toFixed(1));
  const search = el("search").value.trim().toLocaleLowerCase();
  const rows = group.stages.filter(row => [row.code, row.display_code, row.name, row.group_name, row.mode_label].filter(Boolean).join(" ").toLocaleLowerCase().includes(search));
  const fragment = document.createDocumentFragment();
  const pageCount = Math.max(1, Math.ceil(rows.length / pageSize));
  currentPage = Math.max(1, Math.min(currentPage, pageCount));
  const start = (currentPage - 1) * pageSize;
  const visibleRows = rows.slice(start, start + pageSize);
  for (let index = 0; index < visibleRows.length; index += 2) {
    const tr = document.createElement("tr");
    appendStage(tr, visibleRows[index], false);
    appendStage(tr, visibleRows[index + 1], true);
    fragment.append(tr);
  }
  el("stages").replaceChildren(fragment);
  el("empty").hidden = rows.length > 0;
  el("empty").textContent = group.stages.length ? "没有匹配的关卡，试试其他代码。" : "暂时没有关卡资料。维护者导入关卡目录后会在这里显示。";
  el("shown").textContent = rows.length ? "第 " + count(start + 1) + "–" + count(start + visibleRows.length) + " 条，共 " + count(rows.length) + " 条" : "共0条";
  for (const picker of document.querySelectorAll(".page-select")) {
    picker.replaceChildren(...Array.from({length: pageCount}, (_, index) => {
      const option = document.createElement("option");
      option.value = String(index + 1);
      option.textContent = "第 " + (index + 1) + " / " + pageCount + " 页";
      return option;
    }));
    picker.value = String(currentPage);
    picker.disabled = rows.length === 0;
  }
  for (const button of document.querySelectorAll("[data-page-action]")) button.disabled = button.dataset.pageAction === "previous" ? currentPage <= 1 : currentPage >= pageCount;
  el("updated").textContent = "更新于 " + new Date(latest.updated_at).toLocaleTimeString("zh-CN", {hour12: false});
}
async function refresh() {
  if (loading) return;
  loading = true;
  el("refresh").disabled = true;
  try {
    const response = await fetch("/progress/data", {cache: "no-store", credentials: "omit"});
    if (!response.ok) throw new Error("Unavailable");
    const data = await response.json();
    if (data.schema !== "collector_progress/1") throw new Error("Version mismatch");
    latest = data;
    render();
    el("connection").textContent = "数据已同步";
  } catch (_) {
    el("connection").textContent = "暂时无法更新";
    if (!latest) {
      el("empty").hidden = false;
      el("empty").textContent = "暂时无法取得进度，请稍后刷新。";
    }
  } finally {
    loading = false;
    el("refresh").disabled = false;
  }
}
for (const tab of document.querySelectorAll(".tab")) tab.addEventListener("click", () => {
  selected = tab.dataset.dataset;
  currentPage = 1;
  for (const item of document.querySelectorAll(".tab")) {
    const active = item === tab;
    item.classList.toggle("active", active);
    item.setAttribute("aria-pressed", String(active));
  }
  render();
});
el("search").addEventListener("input", () => { currentPage = 1; render(); });
for (const button of document.querySelectorAll("[data-page-action]")) button.addEventListener("click", () => {
  currentPage += button.dataset.pageAction === "previous" ? -1 : 1;
  render();
});
for (const picker of document.querySelectorAll(".page-select")) picker.addEventListener("change", () => {
  currentPage = Number(picker.value);
  render();
});
el("refresh").addEventListener("click", refresh);
refresh();
setInterval(refresh, 30000);

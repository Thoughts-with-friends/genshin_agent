"use strict";
// Genshin Agent Web UI: plain JS, talks to train/web_ui/server.py.

const $ = (s) => document.querySelector(s);
let dict = {};
let state = { status: null, runs: [], jobId: null, logOffset: 0, logText: "", configText: "" };

// ---------------------------------------------------------------- i18n
function t(key, vars = {}) {
  let s = dict[key] || key;
  for (const [k, v] of Object.entries(vars)) s = s.replace(`{${k}}`, v);
  return s;
}
async function setLang(lang) {
  try { dict = await (await fetch(`/translations/${lang}.json`)).json(); } catch { dict = {}; }
  localStorage.setItem("lang", lang);
  document.documentElement.lang = lang;
  $("#lang").value = lang;
  document.querySelectorAll("[data-i18n]").forEach((el) => {
    const k = el.dataset.i18n;
    if (!el.dataset.en) el.dataset.en = el.textContent;
    el.textContent = dict[k] || el.dataset.en;
  });
  refreshAll();
}

// ---------------------------------------------------------------- helpers
async function api(path, body) {
  const opt = body === undefined ? {} : { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) };
  const r = await fetch(`/api/${path}`, opt);
  const data = await r.json();
  if (!r.ok) throw new Error(data.error || r.statusText);
  return data;
}
function toast(msg, error = false) {
  const el = $("#toast");
  el.textContent = msg;
  el.className = error ? "error" : "";
  clearTimeout(toast.timer);
  toast.timer = setTimeout(() => el.classList.add("hidden"), 6000);
}
async function guarded(fn) {
  try { await fn(); } catch (e) { toast(e.message, true); }
}
function esc(s) {
  return String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
}
function fill(select, items, keep = true) {
  const old = select.value;
  select.innerHTML = items.map(([v, label]) => `<option value="${esc(v)}">${esc(label)}</option>`).join("");
  if (keep && items.some(([v]) => v === old)) select.value = old;
}
function ago(ts) {
  return new Date(ts * 1000).toLocaleString();
}
async function startJob(kind, args) {
  const job = await api("jobs", { kind, args });
  toast(t("msg.started", { title: job.title }));
  state.jobId = job.id;
  state.logOffset = 0;
  state.logText = "";
  showTab("jobs");
}

// ---------------------------------------------------------------- tabs
function showTab(name) {
  document.querySelectorAll(".tab").forEach((s) => s.classList.toggle("active", s.id === name));
  document.querySelectorAll("#tabs button").forEach((b) => b.classList.toggle("active", b.dataset.tab === name));
  location.hash = name;
  refreshTab(name);
}
function refreshTab(name) {
  const f = { datasets: loadDatasets, distill: loadDistill, train: loadTrain, export: loadExport, jobs: loadJobs }[name];
  if (f) guarded(f);
}
function refreshAll() {
  guarded(loadStatus);
  refreshTab((location.hash || "#datasets").slice(1));
}

// ---------------------------------------------------------------- status
async function loadStatus() {
  const s = await api("status");
  state.status = s;
  $("#gpu").textContent = s.gpu ? `${s.gpu.name}  ${(s.gpu.used_mb / 1024).toFixed(1)} / ${(s.gpu.total_mb / 1024).toFixed(1)} GB` : t("status.nogpu");
  $("#gpujob").textContent = s.gpu_job ? `▶ ${s.gpu_job.title}` : "";
}

// ---------------------------------------------------------------- datasets
async function loadDatasets() {
  const [d, labels] = await Promise.all([api("dataset"), api("labels")]);
  const rows = Object.entries(d.splits).map(([k, v]) => `<tr><td>${k}</td><td>${v.shards} ${t("ds.shards")}</td><td>${v.rows.toLocaleString()} ${t("ds.frames")}</td></tr>`);
  $("#ds-summary").innerHTML = d.data_dir_set ? `<table>${rows.join("")}</table>` : `<p class="bad">${t("ds.missing")}</p>`;
  fill($("#ds-labels"), [["", "—"], ...labels.map((l) => [l.path, `${l.path} (${l.valid}/${l.count})`])]);
  await loadFrames();
}
async function loadFrames() {
  const split = $("#ds-split").value, shard = $("#ds-shard").value, start = $("#ds-start").value;
  const labels = $("#ds-labels").value;
  const d = await api(`frames?split=${split}&shard=${shard}&start=${start}&count=24&labels=${encodeURIComponent(labels)}`);
  $("#ds-grid").innerHTML = d.items.map((it) => `
    <div class="frame" data-row="${it.row}">
      <img loading="lazy" src="/api/frame?split=${split}&shard=${shard}&row=${it.row}&thumb=1">
      <div>${esc(it.session)} #${it.frame_index}</div>
      <div class="${it.valid ? "" : "bad"}">${esc(it.action)}</div>
      ${it.teacher !== null ? `<div class="teacher ${it.teacher_valid ? "" : "bad"}">T: ${esc(it.teacher)}</div>` : ""}
    </div>`).join("") || `<p>${t("ds.empty")}</p>`;
  $("#ds-grid").querySelectorAll(".frame").forEach((el) => {
    const it = d.items.find((x) => x.row === +el.dataset.row);
    el.onclick = () => openViewer(split, shard, it);
  });
}
function parseAction(s) {
  // "<|action_start|>dX dY dZ ; K1 ; ... ; K6<|action_end|>" or "<use_absolute> X Y ..."
  const body = s.replace("<|action_start|>", "").replace("<|action_end|>", "").trim();
  const parts = body.split(";").map((p) => p.trim());
  const head = parts[0].split(/\s+/);
  const abs = head[0] === "<use_absolute>";
  const nums = (abs ? head.slice(1) : head).map(Number);
  return { abs, x: nums[0] || 0, y: nums[1] || 0, z: nums[2] || 0, keys: parts.slice(1) };
}
function openViewer(split, shard, it) {
  const img = new Image();
  img.onload = () => {
    const c = $("#viewer-canvas"), g = c.getContext("2d");
    c.width = img.width; c.height = img.height;
    g.drawImage(img, 0, 0);
    const a = parseAction(it.action), sx = img.width / 1280, sy = img.height / 720;
    g.lineWidth = 3;
    g.strokeStyle = g.fillStyle = "#4cbf7a";
    if (a.abs) {
      g.beginPath(); g.arc(a.x * sx, a.y * sy, 10, 0, 7); g.stroke();
    } else if (a.x || a.y) {
      const cx = img.width / 2, cy = img.height / 2;
      g.beginPath(); g.moveTo(cx, cy); g.lineTo(cx + a.x * sx, cy + a.y * sy); g.stroke();
      g.beginPath(); g.arc(cx + a.x * sx, cy + a.y * sy, 5, 0, 7); g.fill();
    }
    g.font = "16px Consolas, monospace";
    g.fillStyle = "#000a"; g.fillRect(0, img.height - 26, img.width, 26);
    g.fillStyle = "#fff"; g.fillText(a.keys.join(" | "), 8, img.height - 8);
    $("#viewer-text").textContent = `${it.session} #${it.frame_index}\nGT: ${it.action}` + (it.teacher !== null ? `\nTeacher: ${it.teacher}` : "");
    $("#viewer").classList.remove("hidden");
  };
  img.src = `/api/frame?split=${split}&shard=${shard}&row=${it.row}`;
}

// ---------------------------------------------------------------- distill
async function loadDistill() {
  const [labels, runs] = await Promise.all([api("labels"), api("runs")]);
  state.runs = runs;
  const s = state.status || (await api("status"));
  fill($("#di-teacher"), s.teachers.map((x) => [x.name, `${x.name}${x.downloaded ? "" : " (" + t("di.notdl") + ")"}`]));
  const teacher = $("#di-teacher").value;
  const adapters = runs.filter((r) => r.model === teacher).flatMap((r) => r.adapters.map((a) => [`${r.run}/${a}`, `${r.run}/${a}`]));
  fill($("#di-adapter"), [["", t("di.original")], ...adapters]);
  $("#di-files").innerHTML = `<tr><th>${t("common.file")}</th><th>${t("di.count")}</th><th>${t("di.valid")}</th></tr>` +
    labels.map((l) => `<tr><td>outputs/distill/${esc(l.path)}</td><td>${l.count}</td><td>${l.count ? ((100 * l.valid) / l.count).toFixed(1) : 0}%</td></tr>`).join("");
}

// ---------------------------------------------------------------- train
async function loadTrain() {
  const [configs, runs] = await Promise.all([api("configs"), api("runs")]);
  state.runs = runs;
  const before = $("#tr-config").value;
  fill($("#tr-config"), configs.filter((c) => !c.name.startsWith(".")).map((c) => [`${c.source}:${c.name}`, `${c.name} (${t("tr." + c.source)})`]));
  if ($("#tr-config").value !== before || !$("#tr-text").value) await loadConfig();
  const adapters = runs.flatMap((r) => r.adapters.map((a) => [`${r.run}/${a}`, `${r.run}/${a} [${r.model}]`]));
  fill($("#tr-resume"), [["", "—"], ...adapters]);
  fill($("#tr-run"), runs.map((r) => [r.run, `${r.run} [${r.model || "?"}]  ${ago(r.modified)}`]));
  await loadMetrics();
}
async function loadConfig() {
  const [source, name] = $("#tr-config").value.split(":");
  if (!name) return;
  const c = await api(`config?name=${encodeURIComponent(name)}&source=${source}`);
  $("#tr-text").value = state.configText = c.text;
  $("#tr-saveas").value = name.replace(/\.yaml$/, "") + "_edit.yaml";
  $("#tr-validate-out").textContent = "";
}
async function saveConfig() {
  const name = $("#tr-saveas").value.trim();
  const r = await api("config/save", { name, text: $("#tr-text").value });
  state.configText = $("#tr-text").value;
  toast(t("msg.saved", { name: `outputs/web_ui/configs/${r.name}` }));
  const configs = await api("configs");
  fill($("#tr-config"), configs.filter((c) => !c.name.startsWith(".")).map((c) => [`${c.source}:${c.name}`, `${c.name} (${t("tr." + c.source)})`]), false);
  $("#tr-config").value = `user:${r.name}`;
}
async function startTraining() {
  if ($("#tr-text").value !== state.configText) await saveConfig();
  const [source, config] = $("#tr-config").value.split(":");
  await startJob("train", { config, source, resume_adapter: $("#tr-resume").value, overrides: $("#tr-overrides").value });
}
const COLORS = ["#4c9be8", "#e05a5a", "#4cbf7a", "#d6b45c", "#b07ce0", "#5ad6d0"];
async function loadMetrics() {
  const run = $("#tr-run").value;
  const c = $("#tr-chart"), g = c.getContext("2d");
  c.width = c.clientWidth; c.height = c.clientHeight;
  g.clearRect(0, 0, c.width, c.height);
  $("#tr-legend").innerHTML = "";
  if (!run) return;
  const m = await api(`metrics?run=${encodeURIComponent(run)}`);
  const keys = Object.keys(m.series).filter((k) => /loss|acc/.test(k));
  const all = keys.flatMap((k) => m.series[k]);
  if (!all.length) return;
  const pad = 40, W = c.width - pad - 10, H = c.height - 30;
  const x0 = Math.min(...all.map((p) => p[0])), x1 = Math.max(...all.map((p) => p[0])) || 1;
  // Each series is scaled to its own range; the legend shows the last value.
  g.strokeStyle = "#2c303a"; g.strokeRect(pad, 10, W, H);
  g.fillStyle = "#9aa0aa"; g.font = "11px sans-serif";
  g.fillText(`${x0}`, pad, c.height - 6); g.fillText(`${x1} steps`, pad + W - 60, c.height - 6);
  keys.forEach((k, i) => {
    const pts = m.series[k], ys = pts.map((p) => p[1]);
    const lo = Math.min(...ys), hi = Math.max(...ys), span = hi - lo || 1;
    g.strokeStyle = COLORS[i % COLORS.length]; g.lineWidth = 1.5; g.beginPath();
    pts.forEach(([x, y], j) => {
      const px = pad + ((x - x0) / (x1 - x0 || 1)) * W, py = 10 + H - ((y - lo) / span) * H;
      j ? g.lineTo(px, py) : g.moveTo(px, py);
    });
    g.stroke();
  });
  $("#tr-legend").innerHTML = keys.map((k, i) => {
    const pts = m.series[k];
    return `<span style="color:${COLORS[i % COLORS.length]}">■ ${esc(k)} ${pts[pts.length - 1][1].toFixed(4)}</span>`;
  }).join("");
}

// ---------------------------------------------------------------- export
async function loadExport() {
  const [runs, ckpts] = await Promise.all([api("runs"), api("checkpoints")]);
  const s = state.status || (await api("status"));
  const exportable = new Set(s.models.filter((m) => m.exportable).map((m) => m.name));
  fill($("#ex-run"), runs.filter((r) => exportable.has(r.model)).flatMap((r) => r.adapters.map((a) => [`${r.run}/${a}`, `${r.run}/${a} [${r.model}]`])));
  $("#ex-list").innerHTML = `<tr><th>${t("ex.name")}</th><th>${t("ex.model")}</th><th>${t("ex.quant")}</th><th>${t("ex.frames")}</th><th>${t("ex.tokens")}</th></tr>` +
    ckpts.map((c) => {
      const m = c.manifest, ids = m.action_token_ids || {};
      return `<tr><td>${esc(c.name)}</td><td>${esc(m.model)}</td><td>${esc(m.quant)}</td><td>${esc(m.frames)}</td><td>${Object.keys(ids).length}</td></tr>`;
    }).join("");
}

// ---------------------------------------------------------------- jobs
async function loadJobs() {
  const jobs = await api("jobs");
  if (!state.jobId && jobs.length) state.jobId = jobs[0].id;
  $("#jo-list").innerHTML = `<tr><th>${t("jo.job")}</th><th>${t("jo.status")}</th><th>${t("jo.started")}</th></tr>` +
    jobs.map((j) => `<tr class="click ${j.id === state.jobId ? "sel" : ""}" data-id="${j.id}"><td>${esc(j.title)}</td>
      <td><span class="badge ${j.status}">${t("job." + j.status)}</span> ${j.steps > 1 ? `${j.step + 1}/${j.steps}` : ""}</td><td>${ago(j.started)}</td></tr>`).join("");
  $("#jo-list").querySelectorAll("tr.click").forEach((tr) => (tr.onclick = () => {
    state.jobId = tr.dataset.id; state.logOffset = 0; state.logText = ""; loadJobs();
  }));
  await pollLog();
}
function renderLog(text) {
  // tqdm rewrites a line with "\r"; show only the latest state of each line.
  return text.split("\n").map((l) => { const p = l.split("\r").filter((x) => x); return p[p.length - 1] || ""; }).join("\n");
}
async function pollLog() {
  if (!state.jobId || state.polling) return;
  state.polling = true;
  let r;
  try {
    const id = state.jobId;
    r = await api(`log?id=${id}&offset=${state.logOffset}`);
    if (id !== state.jobId) return; // switched jobs while waiting
  } finally { state.polling = false; }
  state.logOffset = r.offset;
  state.logText = (state.logText + r.text).slice(-400000);
  const el = $("#jo-log"), atEnd = el.scrollTop + el.clientHeight >= el.scrollHeight - 30;
  el.textContent = renderLog(state.logText);
  if (atEnd) el.scrollTop = el.scrollHeight;
  $("#jo-current").textContent = `${r.job.title} — ${t("job." + r.job.status)}`;
  const running = r.job.status === "running";
  $("#jo-stop").disabled = $("#jo-kill").disabled = !running;
}

// ---------------------------------------------------------------- wiring
document.querySelectorAll("#tabs button").forEach((b) => (b.onclick = () => showTab(b.dataset.tab)));
$("#lang").onchange = (e) => setLang(e.target.value);
$("#ds-download").onclick = () => guarded(() => startJob("download_dataset", {}));
["#ds-split", "#ds-shard", "#ds-start", "#ds-labels"].forEach((s) => ($(s).onchange = () => guarded(loadFrames)));
$("#ds-prev").onclick = () => { $("#ds-start").value = Math.max(0, +$("#ds-start").value - 24); guarded(loadFrames); };
$("#ds-next").onclick = () => { $("#ds-start").value = +$("#ds-start").value + 24; guarded(loadFrames); };
$("#viewer-close").onclick = () => $("#viewer").classList.add("hidden");
$("#di-teacher").onchange = () => guarded(loadDistill);
$("#di-start").onclick = () => guarded(() => startJob("distill", {
  teacher: $("#di-teacher").value, split: $("#di-split").value, limit: +$("#di-limit").value,
  fetch: $("#di-fetch").checked, adapter: $("#di-adapter").value,
}));
$("#di-reshard").onclick = () => guarded(() => startJob("reshard", { teacher: $("#di-teacher").value }));
$("#tr-config").onchange = () => guarded(loadConfig);
$("#tr-validate").onclick = () => guarded(async () => {
  $("#tr-validate-out").textContent = t("tr.validating");
  const r = await api("config/validate", { text: $("#tr-text").value });
  $("#tr-validate-out").innerHTML = `<span class="${r.ok ? "ok" : "bad"}">${r.ok ? "OK" : "ERROR"}</span>\n${esc(r.output)}`;
});
$("#tr-save").onclick = () => guarded(saveConfig);
$("#tr-start").onclick = () => guarded(startTraining);
$("#tr-run").onchange = () => guarded(loadMetrics);
$("#tr-refresh").onclick = () => guarded(loadTrain);
$("#ex-start").onclick = () => guarded(() => startJob("export", {
  run: $("#ex-run").value, name: $("#ex-name").value, quant: $("#ex-quant").value, frames: +$("#ex-frames").value,
}));
$("#jo-stop").onclick = () => guarded(async () => { await api("jobs/stop", { id: state.jobId }); toast(t("msg.stopping")); });
$("#jo-kill").onclick = () => guarded(async () => {
  if (confirm(t("msg.confirmkill"))) await api("jobs/kill", { id: state.jobId });
});

setInterval(() => guarded(loadStatus), 3000);
setInterval(() => { if ($("#jobs").classList.contains("active")) guarded(loadJobs); }, 1500);
showTab((location.hash || "#datasets").slice(1));
setLang(localStorage.getItem("lang") || "en");

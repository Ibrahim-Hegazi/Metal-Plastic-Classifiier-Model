"use strict";

const MAX_MB = 10;
const MIN_LOADER_MS = 700;      // keeps the loading screen from flashing when the models answer instantly
const ALLOWED = ["image/jpeg", "image/png", "image/webp", "image/bmp"];

const $ = (id) => document.getElementById(id);
const dropzone = $("dropzone"), fileInput = $("file-input"), preview = $("preview");
const classifyBtn = $("classify-btn"), resetBtn = $("reset-btn"), errorBox = $("error");
const loader = $("loader"), results = $("results");

let selectedFile = null;

// Build elements with textContent only (nothing from the server is ever inserted as HTML).
function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}
const pct = (x) => (x * 100).toFixed(1) + "%";
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

function showError(message) {
  errorBox.textContent = message;
  errorBox.hidden = !message;
}

function chooseFile(file) {
  showError("");
  if (!file) return;
  if (!ALLOWED.includes(file.type)) return showError("Please choose a JPG, PNG, WEBP or BMP image.");
  if (file.size > MAX_MB * 1024 * 1024) return showError(`That image is larger than ${MAX_MB} MB.`);
  selectedFile = file;
  if (preview.src) URL.revokeObjectURL(preview.src);
  preview.src = URL.createObjectURL(file);
  preview.hidden = false;
  $("dropzone-hint").hidden = true;
  classifyBtn.disabled = false;
  resetBtn.hidden = false;
  results.hidden = true;
}

function reset() {
  selectedFile = null;
  fileInput.value = "";
  if (preview.src) URL.revokeObjectURL(preview.src);
  preview.removeAttribute("src");
  preview.hidden = true;
  $("dropzone-hint").hidden = false;
  classifyBtn.disabled = true;
  resetBtn.hidden = true;
  results.hidden = true;
  showError("");
}

fileInput.addEventListener("change", () => chooseFile(fileInput.files[0]));
resetBtn.addEventListener("click", reset);
dropzone.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); fileInput.click(); } });
["dragenter", "dragover"].forEach((t) => dropzone.addEventListener(t, (e) => { e.preventDefault(); dropzone.classList.add("drag"); }));
["dragleave", "drop"].forEach((t) => dropzone.addEventListener(t, (e) => { e.preventDefault(); dropzone.classList.remove("drag"); }));
dropzone.addEventListener("drop", (e) => chooseFile(e.dataTransfer.files[0]));

// ---- loading screen --------------------------------------------------------------------------
let modelNames = [];
async function loadModelNames() {
  try {
    const health = await (await fetch("/api/health")).json();
    modelNames = health.models;
  } catch { modelNames = []; }
}

function showLoader() {
  const list = $("loader-models");
  list.replaceChildren(...modelNames.map((name) => el("li", "", name)));
  $("loader-step").textContent = "Running the models on your image...";
  loader.hidden = false;
}
async function markModelsDone() {            // the server answers all models at once; tick them off when it does
  $("loader-step").textContent = "Counting the votes...";
  for (const li of $("loader-models").children) { li.classList.add("done"); await sleep(120); }
  await sleep(150);
}

// ---- classify + render -----------------------------------------------------------------------
async function classify() {
  if (!selectedFile) return;
  showError("");
  classifyBtn.disabled = true;
  showLoader();
  const started = performance.now();
  try {
    const body = new FormData();
    body.append("file", selectedFile);
    const response = await fetch("/api/predict", { method: "POST", body });
    if (!response.ok) {
      let detail = "Something went wrong. Please try again.";
      try { detail = (await response.json()).detail || detail; } catch { /* keep default */ }
      throw new Error(detail);
    }
    const data = await response.json();
    const wait = MIN_LOADER_MS - (performance.now() - started);
    if (wait > 0) await sleep(wait);
    await markModelsDone();
    render(data);
  } catch (err) {
    showError(err instanceof TypeError ? "Could not reach the server. Is it still running?" : err.message);
  } finally {
    loader.hidden = true;
    classifyBtn.disabled = false;
  }
}
classifyBtn.addEventListener("click", classify);

function badge(label, big) {
  return el("span", `badge ${label}${big ? " big" : ""}`, label);
}

function render(data) {
  const vote = data.vote;
  const verdictBadge = $("verdict-badge");
  verdictBadge.replaceWith(Object.assign(badge(vote.label, true), { id: "verdict-badge" }));
  $("verdict-detail").textContent =
    `${vote.agreeing_models} of ${vote.total_models} models agree. Average confidence in "${vote.label}": ${pct(vote.average_confidence)}.`;
  const note = $("uncertain-note");
  note.textContent = data.uncertain_note || "";
  note.hidden = !data.uncertain_note;

  $("models").replaceChildren(...data.models.map((m) => {
    const card = el("div", "model-card");
    card.append(el("h3", "", m.model), badge(m.label, false));
    const bar = el("div", `bar ${m.label}`);
    const fill = el("div");
    bar.append(fill);
    card.append(bar, el("div", "meta", `${pct(m.confidence)} confident · ${m.time_ms} ms on ${data.device.toUpperCase()}`));
    setTimeout(() => { fill.style.width = pct(m.confidence); }, 30);   // next tick, so the bar animates from 0 (also works in background tabs)
    return card;
  }));

  const advice = data.advice;
  $("advice-title").textContent = advice.title;
  $("advice-summary").textContent = advice.summary;
  $("advice-tips").replaceChildren(...advice.tips.map((t) => el("li", "", t)));
  $("advice-fact").textContent = advice.did_you_know;

  results.hidden = false;
  results.scrollIntoView({ behavior: "smooth", block: "start" });
}

loadModelNames();

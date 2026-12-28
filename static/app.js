"use strict";
/* Pano-KDS arayüzü: film görüntüleyici, katmanlar, odontogram, bulgu tablosu, hekim değerlendirmesi. */

const $ = (s) => document.querySelector(s);
const SVGNS = "http://www.w3.org/2000/svg";
const STAGE = [
  { name: "Sağlıklı", c: "#2E9E5B" },
  { name: "Evre I", c: "#D9A400" },
  { name: "Evre II", c: "#E36A1F" },
  { name: "Evre III/IV", c: "#D33A3A" },
];
const NO_STAGE = "#9AA9B6";
const LESION = {
  caries: { name: "Çürük", c: "#D6336C" },
  filling: { name: "Dolgu", c: "#12A3C2" },
  root_canal: { name: "Kanal dolgusu", c: "#3D6EE0" },
  crown: { name: "Kron", c: "#8A5CF0" },
  implant: { name: "İmplant", c: "#6B7785" },
};
// Model listesinde görünen sade ad ve tek cümlelik açıklama (teknik not, açıklamanın üzerine gelince görünür)
const MODEL_AD = {
  teeth: {
    maskrcnn: ["Mask R-CNN", "Dişleri tek tek bulup FDI numarası verir. Hiç görmediği röntgenlerde de dişlerin %93'ünü doğru numaraladı."],
    swinunet: ["Swin-Unet", "Dişleri piksel piksel ayırıp numaralar."],
    nnunet: ["nnU-Net", "Dişleri piksel piksel ayırıp numaralar; en yavaş seçenek."],
    demo: ["Demo", "Yalnızca örnek vakalarda çalışır; eğitilmiş bir model değildir."],
  },
  lesions: {
    dis: ["Diş diş değerlendirme", "Her dişi ayrı inceleyip çürük olup olmadığına karar verir. Türkiye dahil dört kaynaktan röntgenle eğitildi."],
    nnunet: ["nnU-Net (piksel)", "Çürüğü piksel piksel arar. Tek kaynakla eğitildi; başka kliniklerin röntgenlerinde zayıf kaldı."],
    swinunet: ["Swin-Unet (piksel)", "Çürüğü piksel piksel arar. Tek kaynakla eğitildi; başka kliniklerin röntgenlerinde zayıf kaldı."],
    topluluk: ["nnU-Net + Swin-Unet", "İki piksel modelinin ortalaması."],
    classic: ["Klasik görüntü işleme", "Eğitimsiz parlaklık eşiği; yalnızca karşılaştırma için. Çürük bulmaz."],
  },
};
const UPPER = [18, 17, 16, 15, 14, 13, 12, 11, 21, 22, 23, 24, 25, 26, 27, 28];
const LOWER = [48, 47, 46, 45, 44, 43, 42, 41, 31, 32, 33, 34, 35, 36, 37, 38];
const NAMES = { 1: "santral kesici", 2: "lateral kesici", 3: "kanin", 4: "1. küçük azı", 5: "2. küçük azı",
  6: "1. büyük azı", 7: "2. büyük azı", 8: "3. büyük azı" };
const QUAD = { 1: "sağ üst", 2: "sol üst", 3: "sol alt", 4: "sağ alt" };

const state = {
  models: null, samples: [], sample: null, file: null, previewUrl: null,
  result: null, review: null, sel: null, shared: false,
  W: 0, H: 0, view: { s: 1, x: 0, y: 0 },
};

const fmt = (v, d = 1) => (v == null ? "–" : Number(v).toLocaleString("tr-TR", { maximumFractionDigits: d, minimumFractionDigits: d }));
const stageColor = (t) => (t && t.bone ? STAGE[t.bone.stage].c : NO_STAGE);
const toothName = (fdi) => `${QUAD[Math.floor(fdi / 10)]} ${NAMES[fdi % 10]}`;
const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

function el(tag, attrs = {}, parent) {
  const e = document.createElementNS(SVGNS, tag);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
  if (parent) parent.appendChild(e);
  return e;
}

/* ------------------------------------------------------------------ başlangıç */
async function init() {
  bindViewer();
  bindInputs();
  drawOdontogram(null);
  try {
    const [models, samples, cfg] = await Promise.all([fetch("/api/models").then((r) => r.json()), fetch("/api/samples").then((r) => r.json()),
      fetch("/api/config").then((r) => r.json()).catch(() => ({}))]);
    state.shareBase = cfg.share_base || location.origin;
    state.models = models;
    state.samples = samples;
    fillModels();
    fillSamples();
  } catch (e) {
    showError("Sunucuya bağlanılamadı. Uygulamanın çalıştığını kontrol edin (python app.py).");
  }
  const m = location.pathname.match(/^\/case\/([a-f0-9]{12})$/);
  if (m) loadCase(m[1]);
}

function modelAdi(task, m) {
  return (MODEL_AD[task][m.id] || [m.method])[0];
}

function fillModels() {
  // Açılışta seçili model: değerlendirmede en iyi çıkan ve eğitilmiş ağırlığı bulunan ilk model
  const tercih = {
    teeth: ["maskrcnn", "swinunet", "nnunet", "demo"],
    lesions: ["dis", "nnunet", "topluluk", "swinunet", "classic"],  // dis: diş düzeyinde sınıflandırıcı (varsa)
  };
  const onerilen = {};
  for (const [task, selId, noteId] of [["teeth", "#tooth-model", "#tooth-note"], ["lesions", "#lesion-model", "#lesion-note"]]) {
    const def = tercih[task].find((id) => state.models[task].some((m) => m.id === id && m.available)) || tercih[task].at(-1);
    onerilen[task] = def;
    const sel = $(selId);
    sel.innerHTML = "";
    const sirali = [...state.models[task]].sort((a, b) => (a.id === def ? -1 : b.id === def ? 1 : 0));
    for (const m of sirali) {
      const o = document.createElement("option");
      o.value = m.id;
      o.textContent = modelAdi(task, m) + (m.id === def ? " (önerilen)" : m.available ? "" : " (ağırlık yok)");
      o.disabled = !m.available;
      sel.appendChild(o);
    }
    if (task === "lesions") {
      const o = document.createElement("option");
      o.value = "none";
      o.textContent = "Kullanma";
      sel.appendChild(o);
    }
    sel.value = def;
    const upd = () => {
      const m = state.models[task].find((x) => x.id === sel.value);
      const ad = m && MODEL_AD[task][m.id];
      $(noteId).textContent = m ? (ad ? ad[1] : m.note) : "";
      $(noteId).title = m && ad ? m.note : "";
      modelOzeti(onerilen);
      updateAnalyzeState();
    };
    sel.addEventListener("change", upd);
    upd();
  }
}

function modelOzeti(onerilen) {
  const ad = (task, selId) => {
    const m = state.models[task].find((x) => x.id === $(selId).value);
    return m ? modelAdi(task, m) : "kullanılmıyor";
  };
  const varsayilan = $("#tooth-model").value === onerilen.teeth && $("#lesion-model").value === onerilen.lesions;
  $("#model-ozet").textContent = (varsayilan ? "Önerilen modeller kullanılır. " : "Kendi seçiminiz kullanılır. ")
    + `Dişler: ${ad("teeth", "#tooth-model")}. Çürük: ${ad("lesions", "#lesion-model")}.`;
}

function fillSamples() {
  const box = $("#samples");
  box.innerHTML = "";
  for (const s of state.samples) {
    const b = document.createElement("button");
    b.className = "sample";
    b.type = "button";
    b.setAttribute("role", "listitem");
    b.setAttribute("aria-pressed", "false");
    b.setAttribute("aria-label", `${s.title}, ${s.severity_tr} kemik kaybı`);
    b.innerHTML = `<img src="${s.thumb_url}" alt=""><span>${esc(s.severity_tr)}</span>`;
    b.addEventListener("click", () => chooseSample(s));
    box.appendChild(b);
  }
}

/* ------------------------------------------------------------------ girdiler */
function bindInputs() {
  const file = $("#file"), drop = $("#drop");
  file.addEventListener("change", () => file.files[0] && chooseFile(file.files[0]));
  ["dragenter", "dragover"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.add("over"); }));
  ["dragleave", "drop"].forEach((ev) => drop.addEventListener(ev, () => drop.classList.remove("over")));
  drop.addEventListener("drop", (e) => { e.preventDefault(); if (e.dataTransfer.files[0]) chooseFile(e.dataTransfer.files[0]); });
  $("#analyze").addEventListener("click", runAnalysis);
  document.querySelectorAll("#layers input").forEach((cb) => cb.addEventListener("change", applyLayers));
  $("#zoom-in").addEventListener("click", () => zoomBy(1.25));
  $("#zoom-out").addEventListener("click", () => zoomBy(1 / 1.25));
  $("#zoom-fit").addEventListener("click", fit);
  $("#rv-save").addEventListener("click", saveReview);
  $("#share-copy").addEventListener("click", copyShare);
  $("#json").addEventListener("click", downloadJson);
  $("#delete").addEventListener("click", deleteCase);
  window.addEventListener("resize", () => state.W && fit());
}

function chooseSample(s) {
  state.sample = s.id;
  state.file = null;
  $("#file").value = "";
  $("#file-chip").hidden = true;
  document.querySelectorAll(".sample").forEach((b, i) => b.setAttribute("aria-pressed", String(state.samples[i].id === s.id)));
  clearResult();
  setImage(s.image_url);
  updateAnalyzeState();
}

function chooseFile(f) {
  state.file = f;
  state.sample = null;
  document.querySelectorAll(".sample").forEach((b) => b.setAttribute("aria-pressed", "false"));
  const chip = $("#file-chip");
  chip.textContent = f.name;
  chip.hidden = false;
  clearResult();
  if (state.previewUrl) URL.revokeObjectURL(state.previewUrl);
  if (/\.(png|jpe?g|bmp)$/i.test(f.name)) {
    state.previewUrl = URL.createObjectURL(f);
    setImage(state.previewUrl);
  } else {
    hideImage();
  }
  updateAnalyzeState();
}

function updateAnalyzeState() {
  const btn = $("#analyze");
  const tooth = $("#tooth-model").value;
  hideError();
  btn.disabled = !(state.sample || state.file);
  if (state.file && tooth === "demo") {
    showError("Demo modeli yalnızca örnek vakalarda çalışır. Kendi röntgeniniz için eğitilmiş bir diş modeli seçin; modeller models/ klasörüne eklendiğinde listede etkinleşir.");
    btn.disabled = true;
  }
}

async function runAnalysis() {
  hideError();
  const fd = new FormData();
  fd.append("tooth_model", $("#tooth-model").value);
  fd.append("lesion_model", $("#lesion-model").value);
  const px = $("#px-per-mm").value.trim();
  if (px) fd.append("px_per_mm", px);
  if (state.sample) fd.append("sample", state.sample);
  else if (state.file) fd.append("file", state.file);
  else return;
  setBusy(true);
  try {
    const r = await fetch("/api/analyze", { method: "POST", body: fd });
    const data = await r.json();
    if (!r.ok) throw new Error(data.error || "Analiz tamamlanamadı.");
    state.review = null;
    showResult(data, true);
    history.replaceState(null, "", "/");
  } catch (e) {
    showError(e.message);
  } finally {
    setBusy(false);
  }
}

async function loadCase(id) {
  state.shared = true;
  $("#input-blocks").hidden = true;
  $("#shared-banner").hidden = false;
  setBusy(true);
  try {
    const r = await fetch(`/api/cases/${id}`);
    if (!r.ok) throw new Error("Vaka bulunamadı. Bağlantı yanlış olabilir ya da vaka silinmiş olabilir.");
    const data = await r.json();
    state.review = data.review;
    showResult(data.result, true);
  } catch (e) {
    $("#viewer-empty").querySelector(".empty-title").textContent = "Vaka açılamadı";
    $("#viewer-empty").querySelector("p:last-child").textContent = e.message;
  } finally {
    setBusy(false);
  }
}

/* ------------------------------------------------------------------ sonuç */
function showResult(res, animate) {
  state.result = res;
  state.sel = null;
  setImage(res.image_url, () => drawOverlay(res));
  drawOdontogram(res, animate);
  fillSummary(res);
  fillTable(res);
  fillReview(res);
  $("#legend").hidden = false;
  if (res.lesion_error) showError(res.lesion_error);
}

function clearResult() {
  state.result = null;
  state.sel = null;
  $("#overlay").innerHTML = "";
  $("#legend").hidden = true;
  drawOdontogram(null);
  fillSummary(null);
  fillTable(null);
  $("#review-block").hidden = true;
}

function fillSummary(res) {
  const set = (id, v) => ($(id).textContent = v);
  const st = $("#st-stage");
  st.className = "";
  if (!res) {
    ["#st-teeth", "#st-missing", "#st-lesion", "#st-stage"].forEach((i) => set(i, "–"));
    $("#summary-text").textContent = "Analizden sonra burada genel değerlendirme görünecek.";
    $("#image-note").hidden = true;
    return;
  }
  const s = res.summary;
  set("#st-teeth", s.n_teeth);
  set("#st-missing", s.missing.length);
  $("#st-missing").parentElement.title = s.missing.length ? `Eksik: ${s.missing.join(", ")}` : "";
  set("#st-lesion", res.teeth.filter((t) => Object.keys(t.findings).length).length);
  set("#st-stage", s.max_stage_name || "–");
  if (s.max_stage != null) st.className = `s${s.max_stage}`;
  $("#summary-text").textContent = s.text;
  $("#image-note").textContent = res.image_note || "";
  $("#image-note").hidden = !res.image_note;
}

function fillTable(res) {
  const tb = $("#findings tbody");
  tb.innerHTML = "";
  if (!res) {
    tb.innerHTML = `<tr class="placeholder"><td colspan="4">Sonuç yok</td></tr>`;
    return;
  }
  for (const t of res.teeth) {
    const tr = document.createElement("tr");
    tr.dataset.fdi = t.fdi;
    tr.tabIndex = 0;
    const chips = Object.keys(t.findings).map((k) => `<span class="chip" style="--c:${LESION[k].c}">${LESION[k].name}</span>`).join("");
    const b = t.bone;
    const bar = b
      ? `<div class="bar" title="Mezial %${fmt(b.mesial)}, distal %${fmt(b.distal)}">
           <div class="bar-track"><div class="bar-fill" style="width:${Math.min(100, b.max)}%;--c:${STAGE[b.stage].c}"></div></div>
           <span class="bar-val">%${Math.round(b.max)}</span></div>`
      : `<span class="none" title="${esc(t.bone_note || "")}">ölçülemedi</span>`;
    const stg = b ? `<span class="stage-cell" style="--c:${STAGE[b.stage].c}"><i></i>${b.stage === 0 ? "Sağlıklı" : b.stage_name.replace("Evre ", "")}</span>` : "–";
    tr.innerHTML = `<td><span class="fdi">${t.fdi}</span></td><td>${chips || '<span class="none">yok</span>'}</td><td>${bar}</td><td>${stg}</td>`;
    tr.addEventListener("click", () => selectTooth(t.fdi));
    tr.addEventListener("keydown", (e) => e.key === "Enter" && selectTooth(t.fdi));
    tb.appendChild(tr);
  }
  if (res.summary.missing.length) {
    const tr = document.createElement("tr");
    tr.className = "placeholder";
    tr.innerHTML = `<td colspan="4">Eksik görünen dişler: ${res.summary.missing.join(", ")}</td>`;
    tb.appendChild(tr);
  }
}

function fillReview(res) {
  $("#review-block").hidden = false;
  const r = state.review || {};
  $("#rv-name").value = r.reviewer || "";
  $("#rv-decision").value = r.decision || "pending";
  $("#rv-note").value = r.note || "";
  $("#rv-saved").textContent = r.updated_at ? `Son kayıt: ${r.updated_at}` : "";
  $("#share-url").value = `${state.shareBase || location.origin}/case/${res.case_id}`;
  $("#pdf").href = `/api/cases/${res.case_id}/report.pdf`;
  const tm = res.models.teeth.method, lm = res.models.lesions ? res.models.lesions.method : "kullanılmadı";
  const s = res.summary;
  $("#meta").textContent = `Diş modeli: ${tm}. Lezyon modeli: ${lm}. Süre: ${fmt(res.timings.toplam, 2)} sn. ` +
    (s.px_per_mm ? `Ölçek: ${fmt(s.px_per_mm, 2)} px/mm (${s.scale_source}). ` : "") +
    (res.source && res.source.synthetic ? "Görüntü sentetiktir." : "");
}

/* ------------------------------------------------------------------ görüntüleyici */
function setImage(url, after) {
  const img = $("#xray");
  img.onload = () => {
    state.W = img.naturalWidth;
    state.H = img.naturalHeight;
    const st = $("#stage");
    st.style.width = state.W + "px";
    st.style.height = state.H + "px";
    const svg = $("#overlay");
    svg.setAttribute("width", state.W);
    svg.setAttribute("height", state.H);
    svg.setAttribute("viewBox", `0 0 ${state.W} ${state.H}`);
    $("#viewer-empty").hidden = true;
    $("#stage").hidden = false;
    fit();
    if (after) after();
  };
  if (img.src.endsWith(url) && img.complete && img.naturalWidth) img.onload();
  else img.src = url;
}

function hideImage() {
  $("#stage").hidden = true;
  $("#viewer-empty").hidden = false;
  $("#viewer-empty").querySelector(".empty-title").textContent = "Önizleme yok";
  $("#viewer-empty").querySelector("p:last-child").textContent = "Bu dosya türü tarayıcıda önizlenemiyor. Analizden sonra görüntü burada açılır.";
}

function applyView() {
  const v = state.view;
  $("#stage").style.transform = `translate(${v.x}px, ${v.y}px) scale(${v.s})`;
}

function fit() {
  const vw = $("#viewer").clientWidth, vh = $("#viewer").clientHeight;
  if (!state.W) return;
  const s = Math.min(vw / state.W, vh / state.H) * 0.97;
  state.view = { s, x: (vw - state.W * s) / 2, y: (vh - state.H * s) / 2 };
  applyView();
}

function zoomAt(px, py, f) {
  const v = state.view;
  const ns = Math.min(12, Math.max(0.1, v.s * f));
  v.x = px - (px - v.x) * (ns / v.s);
  v.y = py - (py - v.y) * (ns / v.s);
  v.s = ns;
  applyView();
}

function zoomBy(f) {
  const vw = $("#viewer").clientWidth, vh = $("#viewer").clientHeight;
  zoomAt(vw / 2, vh / 2, f);
}

function bindViewer() {
  const v = $("#viewer");
  v.addEventListener("wheel", (e) => {
    if (!state.W) return;
    e.preventDefault();
    const r = v.getBoundingClientRect();
    zoomAt(e.clientX - r.left, e.clientY - r.top, e.deltaY < 0 ? 1.15 : 1 / 1.15);
  }, { passive: false });
  let drag = null;
  v.addEventListener("pointerdown", (e) => {
    if (!state.W || e.button !== 0) return;
    drag = { x: e.clientX, y: e.clientY, vx: state.view.x, vy: state.view.y, moved: false };
    v.setPointerCapture(e.pointerId);
  });
  v.addEventListener("pointermove", (e) => {
    if (drag) {
      const dx = e.clientX - drag.x, dy = e.clientY - drag.y;
      if (Math.abs(dx) + Math.abs(dy) > 3) { drag.moved = true; v.classList.add("dragging"); hideTip(); }
      if (drag.moved) { state.view.x = drag.vx + dx; state.view.y = drag.vy + dy; applyView(); }
      return;
    }
    hoverAt(e);
  });
  v.addEventListener("pointerup", (e) => {
    if (drag && !drag.moved) {
      const t = toothAt(e.clientX, e.clientY);
      if (t) selectTooth(t);
    }
    drag = null;
    v.classList.remove("dragging");
  });
  v.addEventListener("pointerleave", hideTip);
}

function toothAt(cx, cy) {
  const els = document.elementsFromPoint(cx, cy);
  const p = els.find((e) => e.classList && e.classList.contains("t-poly"));
  return p ? Number(p.dataset.fdi) : null;
}

function hoverAt(e) {
  if (!state.result) return;
  const fdi = toothAt(e.clientX, e.clientY);
  document.querySelectorAll(".t-poly.hot").forEach((p) => p.classList.remove("hot"));
  if (!fdi) return hideTip();
  document.querySelectorAll(`.t-poly[data-fdi="${fdi}"]`).forEach((p) => p.classList.add("hot"));
  const t = state.result.teeth.find((x) => x.fdi === fdi);
  const tip = $("#tip");
  const f = Object.keys(t.findings).map((k) => LESION[k].name).join(", ") || "bulgu yok";
  const b = t.bone;
  tip.innerHTML = `<b>${t.fdi}</b>${esc(toothName(t.fdi))}<br>Bulgu: ${esc(f)}<br>` +
    (b ? `<span class="tip-stage" style="background:${STAGE[b.stage].c}"></span>${b.stage_name}: mezial %${fmt(b.mesial)}, distal %${fmt(b.distal)}`
       : `Kemik seviyesi ölçülemedi${t.bone_note ? " (" + esc(t.bone_note) + ")" : ""}`) +
    `<br><span style="color:#6B7C8B">Güven ${fmt(t.confidence, 2)}</span>`;
  const r = $("#viewer").getBoundingClientRect();
  let x = e.clientX - r.left + 14, y = e.clientY - r.top + 14;
  tip.hidden = false;
  if (x + tip.offsetWidth > r.width - 8) x = e.clientX - r.left - tip.offsetWidth - 14;
  if (y + tip.offsetHeight > r.height - 8) y = e.clientY - r.top - tip.offsetHeight - 14;
  tip.style.left = x + "px";
  tip.style.top = y + "px";
}

function hideTip() {
  $("#tip").hidden = true;
  document.querySelectorAll(".t-poly.hot").forEach((p) => p.classList.remove("hot"));
}

/* ------------------------------------------------------------------ katmanlar */
function drawOverlay(res) {
  const svg = $("#overlay");
  svg.innerHTML = "";
  const H = state.H;
  const gL = el("g", { "data-layer": "lesion" }, svg);
  const gT = el("g", { "data-layer": "teeth" }, svg);
  const gB = el("g", { "data-layer": "bone" }, svg);
  const gN = el("g", { "data-layer": "num" }, svg);
  const pts = (poly) => poly.map((p) => p.join(",")).join(" ");
  for (const les of res.lesions) {
    for (const poly of les.polygon) el("polygon", { class: "les", points: pts(poly), fill: LESION[les.type].c, stroke: LESION[les.type].c }, gL);
  }
  const r = Math.max(2.5, H / 230), fs = Math.max(11, H / 44);
  for (const t of res.teeth) {
    for (const poly of t.polygon) el("polygon", { class: "t-poly", points: pts(poly), stroke: stageColor(t), "data-fdi": t.fdi }, gT);
    if (t.bone) {
      const k = t.bone.keypoints;
      for (const side of ["mesial", "distal"]) {
        if (!k[`cej_${side}`]) continue;
        const [x1, y1] = k[`cej_${side}`], [x2, y2] = k[`crest_${side}`];
        el("line", { class: "bone-line", x1, y1, x2, y2 }, gB);
        el("circle", { class: "kp-cej", cx: x1, cy: y1, r }, gB);
        el("circle", { class: "kp-crest", cx: x2, cy: y2, r }, gB);
      }
    }
    const [x0, y0, x1, y1] = t.bbox;
    const up = t.fdi < 30;
    const txt = el("text", { class: "num", x: (x0 + x1) / 2, y: up ? y0 - fs * 0.45 : y1 + fs * 1.05, "font-size": fs, "text-anchor": "middle", "stroke-width": fs / 4 }, gN);
    txt.textContent = t.fdi;
  }
  applyLayers();
}

function applyLayers() {
  document.querySelectorAll("#layers input").forEach((cb) => {
    const g = document.querySelector(`#overlay g[data-layer="${cb.dataset.layer}"]`);
    if (g) g.style.display = cb.checked ? "" : "none";
  });
}

/* ------------------------------------------------------------------ odontogram */
const OG = { cell: 46, gap: 14, occUp: 97, occLow: 105, height: 204 };

function glyphGeom(fdi) {
  const i = fdi % 10;
  if (i >= 6) return { cw: 33, rl: 40, roots: 2 };
  if (i >= 4) return { cw: 26, rl: 43, roots: 1 };
  if (i === 3) return { cw: 25, rl: 49, roots: 1 };
  return { cw: 22, rl: 42, roots: 1 };
}

function drawOdontogram(res, animate) {
  const svg = $("#odontogram");
  svg.innerHTML = "";
  const W = OG.cell * 16 + OG.gap;
  svg.setAttribute("viewBox", `0 0 ${W} ${OG.height}`);
  const by = {};
  if (res) for (const t of res.teeth) by[t.fdi] = t;
  const defs = el("defs", {}, svg);
  el("line", { class: "og-mid", x1: W / 2, y1: 4, x2: W / 2, y2: OG.height - 4 }, svg);
  el("line", { class: "og-mid", x1: 0, y1: 101, x2: W, y2: 101 }, svg);
  [[UPPER, true], [LOWER, false]].forEach(([row, up]) => {
    row.forEach((fdi, k) => {
      const cx = k * OG.cell + OG.cell / 2 + (k >= 8 ? OG.gap : 0);
      drawGlyph(svg, defs, fdi, cx, up, res ? by[fdi] || "missing" : null, animate);
    });
  });
}

function drawGlyph(svg, defs, fdi, cx, up, t, animate) {
  const g = el("g", { class: "og-tooth", "data-fdi": fdi }, svg);
  const { cw, rl, roots } = glyphGeom(fdi);
  const ch = 23, dir = up ? -1 : 1;
  const occ = up ? OG.occUp : OG.occLow;
  const cej = occ + dir * ch;
  const apex = cej + dir * rl;
  const missing = t === "missing";
  const implant = (t && !missing && t.findings && t.findings.implant)
    || (missing && ((state.result && state.result.summary.implant_fdi) || []).includes(fdi));
  if (missing) g.classList.add("og-missing");
  if (implant) g.classList.add("og-implant");
  if (t === null) g.classList.add("og-empty");

  el("rect", { class: "og-frame", x: cx - OG.cell / 2 + 2, y: up ? 2 : 102, width: OG.cell - 4, height: 100, rx: 5 }, g);

  // kök şekilleri
  const rootPaths = [];
  const hc = cw * 0.36;
  if (roots === 1) {
    rootPaths.push(`M${cx - hc},${cej} C${cx - hc},${cej + dir * rl * 0.6} ${cx - 3},${apex} ${cx},${apex} C${cx + 3},${apex} ${cx + hc},${cej + dir * rl * 0.6} ${cx + hc},${cej} Z`);
  } else {
    for (const s of [-1, 1]) {
      const a = cx + s * hc * 0.95, b = cx + s * 0.06 * cw;
      const tip = cx + s * hc * 0.75;
      rootPaths.push(`M${a},${cej} C${a},${cej + dir * rl * 0.6} ${tip + s * 2},${apex} ${tip},${apex} C${tip - s * 3},${apex} ${b},${cej + dir * rl * 0.5} ${b},${cej + dir * 6} L${cx},${cej} Z`);
    }
  }
  const clipId = `clip-${fdi}`;
  const clip = el("clipPath", { id: clipId }, defs);
  rootPaths.forEach((d) => el("path", { d }, clip));

  // kemik (iki yarı: görüntünün solu / sağı)
  if (t && !missing && t.bone) {
    const q = Math.floor(fdi / 10);
    const leftIsMesial = q === 2 || q === 3;
    const yuzde = (v) => (v == null ? null : v / 100);
    const lv = yuzde(leftIsMesial ? t.bone.raw_mesial : t.bone.raw_distal);
    const rv = yuzde(leftIsMesial ? t.bone.raw_distal : t.bone.raw_mesial);
    for (const [frac, x0] of [[lv, cx - cw / 2 - 3], [rv, cx]]) {
      if (frac == null || Number.isNaN(frac)) continue;  // bu taraf ölçülemedi
      const crest = cej + dir * rl * Math.min(1, Math.max(0, frac));
      const y = up ? apex - 4 : crest, h = Math.abs(apex - crest) + 4;
      const r = el("rect", { class: `og-bone${animate ? " grow " + (up ? "up" : "down") : ""}`, x: x0, y, width: cw / 2 + 3, height: Math.max(0, h) }, g);
      if (animate) r.style.animationDelay = `${(Math.abs(cx - 380) / 380) * 0.25}s`;
    }
  }
  rootPaths.forEach((d) => el("path", { class: "og-root", d }, g));
  // açıkta kalan kök (CEJ -> kret) evre rengiyle
  if (t && !missing && t.bone) {
    const ex = el("g", { "clip-path": `url(#${clipId})` }, g);
    const q = Math.floor(fdi / 10);
    const leftIsMesial = q === 2 || q === 3;
    const sides = [[leftIsMesial ? t.bone.raw_mesial : t.bone.raw_distal, cx - cw / 2], [leftIsMesial ? t.bone.raw_distal : t.bone.raw_mesial, cx]];
    for (const [pct, x0] of sides) {
      if (pct == null) continue;
      const crest = cej + dir * rl * Math.min(1, pct / 100);
      el("rect", { x: x0, y: Math.min(cej, crest), width: cw / 2, height: Math.abs(crest - cej), fill: STAGE[t.bone.stage].c, opacity: 0.55 }, ex);
    }
  }
  // kuron
  const cy0 = Math.min(occ, cej);
  const crown = el("rect", { class: "og-crown", x: cx - cw / 2, y: cy0, width: cw, height: ch, rx: up ? 6 : 6 }, g);
  if (t && !missing) {
    const f = t.findings;
    if (f.root_canal) {
      if (roots === 1) el("line", { x1: cx, y1: cej, x2: cx, y2: apex - dir * 5, stroke: LESION.root_canal.c, "stroke-width": 3, "stroke-linecap": "round" }, g);
      else for (const s of [-1, 1]) el("line", { x1: cx + s * 3, y1: cej, x2: cx + s * hc * 0.75, y2: apex - dir * 5, stroke: LESION.root_canal.c, "stroke-width": 2.5, "stroke-linecap": "round" }, g);
    }
    if (f.crown) Object.assign(crown.style, { fill: LESION.crown.c, fillOpacity: "0.45", stroke: LESION.crown.c, strokeWidth: "2" });
    if (f.filling) el("rect", { x: cx - cw * 0.2, y: cy0 + ch * 0.32, width: cw * 0.4, height: ch * 0.36, rx: 2, fill: LESION.filling.c }, g);
    if (f.caries) el("circle", { cx: cx + cw * 0.28, cy: up ? cy0 + ch * 0.72 : cy0 + ch * 0.28, r: 4.2, fill: LESION.caries.c, stroke: "#fff", "stroke-width": 1 }, g);
  }
  if (implant) {  // vida: kök bölgesinde gri gövde ve diş çizgileri
    const y0 = Math.min(cej, apex - dir * 6), h = Math.abs(apex - cej) - 6;
    el("rect", { x: cx - 4.5, y: y0, width: 9, height: h, rx: 3, fill: LESION.implant.c }, g);
    for (let k = 1; k < 6; k++) {
      const yy = y0 + (h * k) / 6;
      el("line", { x1: cx - 6.5, y1: yy, x2: cx + 6.5, y2: yy - 2, stroke: "#fff", "stroke-width": 1.1 }, g);
    }
  }
  if (missing && !implant) {
    el("line", { x1: cx - 7, y1: cy0 + 5, x2: cx + 7, y2: cy0 + ch - 5, stroke: "#9AA9B6", "stroke-width": 1.5 }, g);
    el("line", { x1: cx + 7, y1: cy0 + 5, x2: cx - 7, y2: cy0 + ch - 5, stroke: "#9AA9B6", "stroke-width": 1.5 }, g);
  }
  // numara ve yüzde
  const nt = el("text", { class: "og-num", x: cx, y: up ? 13 : OG.height - 4 }, g);
  nt.textContent = fdi;
  if (t && !missing && t.bone) {
    const pt = el("text", { class: "og-pct", x: cx, y: up ? 25 : OG.height - 17 }, g);
    pt.textContent = `%${Math.round(t.bone.max)}`;
  }
  if (t && !missing) {
    g.setAttribute("tabindex", "0");
    g.setAttribute("role", "button");
    g.setAttribute("aria-label", `${fdi}, ${toothName(fdi)}${t.bone ? ", " + t.bone.stage_name : ""}`);
    g.addEventListener("click", () => selectTooth(fdi));
    g.addEventListener("keydown", (e) => (e.key === "Enter" || e.key === " ") && (e.preventDefault(), selectTooth(fdi)));
  } else if (missing) {
    el("title", {}, g).textContent = `${fdi}: eksik ya da tespit edilemedi`;
  }
}

/* ------------------------------------------------------------------ seçim */
function selectTooth(fdi) {
  state.sel = state.sel === fdi ? null : fdi;
  document.querySelectorAll(".t-poly").forEach((p) => p.classList.toggle("sel", Number(p.dataset.fdi) === state.sel));
  document.querySelectorAll(".og-tooth").forEach((g) => g.classList.toggle("sel", Number(g.dataset.fdi) === state.sel));
  document.querySelectorAll("#findings tbody tr").forEach((tr) => {
    const on = Number(tr.dataset.fdi) === state.sel;
    tr.classList.toggle("sel", on);
    if (on) tr.scrollIntoView({ block: "nearest" });
  });
}

/* ------------------------------------------------------------------ değerlendirme ve dışa aktarma */
async function saveReview() {
  const res = state.result;
  if (!res) return;
  const body = { reviewer: $("#rv-name").value.trim(), decision: $("#rv-decision").value, note: $("#rv-note").value };
  const r = await fetch(`/api/cases/${res.case_id}/review`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  const data = await r.json();
  if (!r.ok) return showError(data.error || "Değerlendirme kaydedilemedi.");
  state.review = data;
  $("#rv-saved").textContent = `Kaydedildi: ${data.updated_at}`;
}

async function copyShare() {
  const inp = $("#share-url");
  try { await navigator.clipboard.writeText(inp.value); } catch { inp.select(); document.execCommand("copy"); }
  $("#share-copy").textContent = "Kopyalandı";
  setTimeout(() => ($("#share-copy").textContent = "Bağlantıyı kopyala"), 1600);
}

function downloadJson() {
  const res = state.result;
  if (!res) return;
  const blob = new Blob([JSON.stringify({ result: res, review: state.review }, null, 2)], { type: "application/json" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = `pano-kds-${res.case_id}.json`;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
}

async function deleteCase() {
  const res = state.result;
  if (!res || !confirm("Bu vaka, görüntüsü ve değerlendirmesiyle birlikte sunucudan silinecek. Paylaşılan bağlantı da çalışmayacak. Silinsin mi?")) return;
  const r = await fetch(`/api/cases/${res.case_id}`, { method: "DELETE" });
  if (r.ok) location.href = "/";
}

/* ------------------------------------------------------------------ yardımcılar */
function setBusy(on) {
  $("#busy").hidden = !on;
  $("#analyze").disabled = on || !(state.sample || state.file);
}
function showError(msg) { const e = $("#error"); e.textContent = msg; e.hidden = false; }
function hideError() { $("#error").hidden = true; }

init();

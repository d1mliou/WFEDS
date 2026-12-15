/* WFEDS web UI. Vanilla JS + Leaflet, same-origin API (cookies flow freely).
   Colors mirror the existing outputs: sim fire #e34948, routes #2a78d6.
   Interface language (Greek / English): see i18n.js. */

"use strict";

/* ---------- language ---------- */

let LANG = new URLSearchParams(location.search).get("lang") ||
           localStorage.getItem("wfeds_lang") || "el";
if (!I18N[LANG]) LANG = "el";
const t = (key, ...args) => wfedsT(LANG, key, ...args);
const srv = (s) => wfedsServerText(LANG, s);

/* ---------- map ---------- */

const map = L.map("map", { zoomControl: true }).setView([38.90, 23.30], 10);

const baseLight = L.tileLayer("https://{s}.basemaps.cartocdn.com/light_all/{z}/{x}/{y}{r}.png", {
  attribution: '&copy; <a href="https://www.openstreetmap.org/copyright">OSM</a> &copy; <a href="https://carto.com/">CARTO</a>',
  maxZoom: 18,
});
const baseSat = L.tileLayer(
  "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}", {
  attribution: "Tiles &copy; Esri &middot; Source: Esri, Maxar, Earthstar Geographics",
  maxZoom: 18,
}).addTo(map);

/* The simulated fire has its own pane, under the routes and the settlements. */
map.createPane("firePane");
map.getPane("firePane").style.zIndex = 390;

/* The layers control is rebuilt when the language changes. */
let layersCtl = null, studyLyr = null, fuelLyr = null;
function buildLayersControl() {
  if (layersCtl) map.removeControl(layersCtl);
  const base = {}, over = {};
  base[t("baseSat")] = baseSat;
  base[t("baseMap")] = baseLight;
  if (studyLyr) over[t("studyArea")] = studyLyr;
  if (fuelLyr) over[t("fuel")] = fuelLyr;
  layersCtl = L.control.layers(base, over, { collapsed: true }).addTo(map);
}

/* Study-area boundary: on by default. Fuel: registered in the control but
   NOT added to the map (off by default). Both non-interactive so map clicks
   still drop pins through them. */
fetch("/api/layers/study-area", { credentials: "include" })
  .then((r) => r.json())
  .then((gj) => {
    studyLyr = L.geoJSON(gj, {
      interactive: false,
      style: { color: "#f2f0ea", weight: 1, opacity: 0.8, dashArray: "4 4", fill: false },
    }).addTo(map);
    buildLayersControl();
  })
  .catch(() => {});

const fuelLegend = document.createElement("div");
fuelLegend.className = "fuel-legend";
fuelLegend.hidden = true;
document.getElementById("map").appendChild(fuelLegend);
function buildFuelLegend() {
  /* hexes mirror api.py's _FUEL_RGBA - keep in sync */
  fuelLegend.innerHTML =
    "<b>" + t("fuelTitle") + "</b>" +
    '<span><i style="background:#2d6a2f"></i>' + t("fuel0") + "</span>" +
    '<span><i style="background:#6fae4e"></i>' + t("fuel1") + "</span>" +
    '<span><i style="background:#b5d178"></i>' + t("fuel2") + "</span>" +
    '<span><i style="background:#8a9a5b"></i>' + t("fuel3") + "</span>" +
    '<span><i style="background:#d9d4c8"></i>' + t("fuel4") + "</span>";
}

fetch("/api/layers/fuel", { credentials: "include" })
  .then((r) => r.json())
  .then((meta) => {
    fuelLyr = L.imageOverlay(meta.url, meta.bounds, { opacity: 0.75, interactive: false });
    buildLayersControl();
    map.on("overlayadd", (e) => { if (e.layer === fuelLyr) fuelLegend.hidden = false; });
    map.on("overlayremove", (e) => { if (e.layer === fuelLyr) fuelLegend.hidden = true; });
  })
  .catch(() => {});

/* Legend of the run overlay (shown together with the hourly playback). */
const mapLegend = document.createElement("div");
mapLegend.className = "map-legend";
mapLegend.hidden = true;
document.getElementById("map").appendChild(mapLegend);
function buildMapLegend() {
  const maxH = overlay ? overlay.periods[overlay.periods.length - 1] : 24;
  const ticks = [0, 0.25, 0.5, 0.75, 1].map((f) => "<span>" + Math.round(f * maxH) + "</span>").join("");
  mapLegend.innerHTML =
    "<b>" + t("lgFire") + "</b>" +
    '<div class="ramp"></div><div class="ramp-lbl">' + ticks + "</div>" +
    "<b>" + t("lgSettlements") + "</b>" +
    '<span><i class="dot" style="background:#2a78d6"></i>' + t("lgOk") + "</span>" +
    '<span><i class="dot" style="background:#d03b3b"></i>' + t("lgCut") + "</span>" +
    '<span><i class="dot" style="background:#0b0b0b"></i>' + t("lgImp") + "</span>" +
    '<span><i class="dest"></i>' + t("lgDest") + "</span>" +
    '<span><i class="ln"></i>' + t("lgRoute") + "</span>" +
    '<span><i class="bd"></i>' + t("lgStudy") + "</span>";
}

const pinLayer = L.layerGroup().addTo(map);     // committed pins
const polyLayer = L.layerGroup().addTo(map);    // committed polygons
const draftLayer = L.layerGroup().addTo(map);   // in-progress polygon draft
const resultLayer = L.layerGroup().addTo(map);  // per-run overlay (fire, routes, settlements)

const PIN_STYLE = { radius: 7, color: "#ffffff", weight: 1.5, fillColor: "#e34948", fillOpacity: 0.95 };
const POLY_STYLE = { color: "#e34948", weight: 2, fillColor: "#e34948", fillOpacity: 0.18 };
const DRAFT_STYLE = { color: "#e34948", weight: 2, dashArray: "6 4", fill: false };

/* ---------- state ---------- */

let mode = "pin";          // "pin" | "poly"
let draft = [];            // polygon-in-progress vertices [[lat, lon], ...]
let busy = false;          // a chat run is in flight

const $ = (id) => document.getElementById(id);
const geomStatus = $("geomStatus"), chatLog = $("chatLog"), chatText = $("chatText");

/* ---------- helpers ---------- */

function escapeHtml(s) {
  return s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
}

/* **bold** -> <b>, newlines -> <br>; input is escaped first */
function renderText(s) {
  return escapeHtml(s).replace(/\*\*([^*]+)\*\*/g, "<b>$1</b>").replace(/\n/g, "<br>");
}

function setGeomStatus(message, warning) {
  geomStatus.classList.remove("idle", "warn");
  let html = escapeHtml(srv(message || ""));
  if (warning) {
    geomStatus.classList.add("warn");
    html += ' <span class="w">' + escapeHtml(srv(warning)) + "</span>";
  }
  geomStatus.innerHTML = html;
}

function resetGeomStatus() {
  geomStatus.classList.add("idle");
  geomStatus.classList.remove("warn");
  geomStatus.textContent = t("idle");
}

function addMsg(cls, html) {
  const div = document.createElement("div");
  div.className = "msg " + cls;
  div.innerHTML = html;
  chatLog.appendChild(div);
  chatLog.scrollTop = chatLog.scrollHeight;
  return div;
}

async function api(path, body) {
  const opts = { method: body === undefined ? "GET" : "POST", credentials: "include" };
  if (body !== undefined) {
    opts.headers = { "Content-Type": "application/json; charset=utf-8" };
    opts.body = JSON.stringify(body);
  }
  const r = await fetch(path, opts);
  let data = null;
  try { data = await r.json(); } catch (_) { /* non-json error body */ }
  if (!r.ok) {
    const detail = (data && data.detail) ? data.detail : ("HTTP " + r.status);
    const err = new Error(detail);
    err.status = r.status;
    throw err;
  }
  return data;
}

/* ---------- geometry input ---------- */

function setMode(m) {
  if (busy && m !== mode) return;
  mode = m;
  $("modePin").classList.toggle("active", m === "pin");
  $("modePoly").classList.toggle("active", m === "poly");
  const drafting = m === "poly";
  $("btnFinishPoly").hidden = !drafting;
  $("btnCancelPoly").hidden = !drafting;
  if (!drafting) cancelDraft();
}

function drawDraft() {
  draftLayer.clearLayers();
  draft.forEach((v) => L.circleMarker(v, { ...PIN_STYLE, radius: 4 }).addTo(draftLayer));
  if (draft.length >= 2) L.polyline(draft, DRAFT_STYLE).addTo(draftLayer);
}

function cancelDraft() {
  draft = [];
  draftLayer.clearLayers();
}

async function commitPin(latlng) {
  try {
    const d = await api("/api/pins", { lat: latlng.lat, lon: latlng.lng });
    L.circleMarker(latlng, PIN_STYLE).addTo(pinLayer);
    setGeomStatus(d.message, d.warning);
  } catch (e) {
    setGeomStatus(t("error") + srv(e.message));
  }
}

async function commitPolygon() {
  if (draft.length < 3) {
    setGeomStatus(t("polyMin"));
    return;
  }
  try {
    const d = await api("/api/polygon", { vertices: draft });
    L.polygon(draft, POLY_STYLE).addTo(polyLayer);
    cancelDraft();
    setGeomStatus(d.message, d.warning);
  } catch (e) {
    setGeomStatus(t("error") + srv(e.message));   // e.g. self-intersecting or oversized
  }
}

map.on("click", (ev) => {
  if (busy) return;
  if (mode === "pin") {
    commitPin(ev.latlng);
  } else {
    draft.push([+ev.latlng.lat.toFixed(5), +ev.latlng.lng.toFixed(5)]);
    drawDraft();
    setGeomStatus(t("polyDraft", draft.length) + (draft.length >= 3 ? t("polyReady") : t("polyMore")));
  }
});

$("modePin").addEventListener("click", () => setMode("pin"));
$("modePoly").addEventListener("click", () => setMode("poly"));
$("btnFinishPoly").addEventListener("click", commitPolygon);
$("btnCancelPoly").addEventListener("click", () => { cancelDraft(); resetGeomStatus(); });

$("btnClear").addEventListener("click", async () => {
  if (busy) return;
  try {
    const d = await api("/api/clear", {});
    pinLayer.clearLayers();
    polyLayer.clearLayers();
    cancelDraft();
    clearRunOverlay();
    resetGeomStatus();
    addMsg("agent", renderText(srv(d.message)));
  } catch (e) {
    addMsg("error", renderText(t("error") + srv(e.message)));
  }
});

/* ---------- chat ---------- */

function setBusy(b) {
  busy = b;
  chatText.disabled = b;
  $("btnSend").disabled = b;
}

/* ---------- in-map hourly playback (the dashboard, on the main map) ---------- */

const STATUS_COL = { ok: "#2a78d6", cut_off: "#d03b3b", impacted: "#0b0b0b" };
const STATUS_KEY = { ok: "stOk", cut_off: "stCut", impacted: "stImp" };

let overlay = null;       // fetched run data
let overlayHour = 0;
let playTimer = null;

const hourCtl = document.createElement("div");
hourCtl.className = "hour-ctl";
hourCtl.hidden = true;
hourCtl.innerHTML =
  '<button id="ovPlay">▶</button>' +
  '<input id="ovSlider" type="range" min="0" max="0" value="0" step="1">' +
  '<span id="ovLabel"></span>' +
  '<button id="ovClose">✕</button>';
document.getElementById("map").appendChild(hourCtl);
/* Slider drags must not fall through to the map (pin drops mid-scrub). */
L.DomEvent.disableClickPropagation(hourCtl);
L.DomEvent.disableClickPropagation(mapLegend);

function rampColor(v) {
  /* light salmon (early) -> dark red (late); same ramp as snapshot/dashboard */
  const a = [254, 224, 210], b = [103, 0, 13];
  return "rgb(" + a.map((x, i) => Math.round(x + (b[i] - x) * v)).join(",") + ")";
}

/* All vertices of a (Multi)LineString as a flat list of [lon, lat]. */
function flatCoords(c, out) {
  if (typeof c[0] === "number") out.push(c); else c.forEach((x) => flatCoords(x, out));
  return out;
}

function renderHour(h) {
  overlayHour = h;
  resultLayer.clearLayers();
  if (!overlay) return;
  const N = Math.max(1, overlay.periods[overlay.periods.length - 1]);

  /* Hourly extents are cumulative: drawn largest first, each one covers the
     later ones, so the map reads as bands by hour of arrival. */
  overlay.perimeters.features
    .filter((f) => f.properties.period <= h)
    .sort((a, b) => b.properties.period - a.properties.period)
    .forEach((f) => {
      const front = f.properties.period === h;
      L.geoJSON(f, { interactive: false, pane: "firePane", style: {
        color: front ? "#67000d" : "#ffffff",
        weight: front ? 1.4 : 0.25,
        opacity: front ? 1 : 0.5,
        fillColor: rampColor(f.properties.period / N),
        fillOpacity: 0.88,
      } }).addTo(resultLayer);
    });

  const routes = overlay.routes ? overlay.routes.features.filter((f) => f.properties.period === h) : [];
  const atRisk = overlay.at_risk ? overlay.at_risk.features.filter((f) => f.properties.period === h) : [];

  routes.forEach((f) => {
    L.geoJSON(f, { interactive: false,
      style: { color: "#ffffff", weight: 3.6, opacity: 0.9 } }).addTo(resultLayer);
    L.geoJSON(f, { style: { color: "#2a78d6", weight: 1.8, opacity: 0.95 } })
      .bindTooltip(f.properties.origin + " → " + f.properties.refuge + " (" +
                   (f.properties.length_m / 1000).toFixed(1) + " km)")
      .addTo(resultLayer);
  });

  /* Destination of each route: the route vertex farthest from its origin. */
  const seen = new Set();
  routes.forEach((f) => {
    if (seen.has(f.properties.refuge)) return;
    const o = atRisk.find((g) => g.properties.NAME_OIK === f.properties.origin);
    const pts = flatCoords(f.geometry.coordinates, []);
    if (!o || !pts.length) return;
    const [ox, oy] = o.geometry.coordinates;
    let best = pts[0], bd = -1;
    pts.forEach((q) => {
      const d = (q[0] - ox) ** 2 + (q[1] - oy) ** 2;
      if (d > bd) { bd = d; best = q; }
    });
    seen.add(f.properties.refuge);
    L.circleMarker([best[1], best[0]], {
      radius: 5, color: "#1b7837", weight: 2.4, fillColor: "#ffffff", fillOpacity: 1,
    }).bindTooltip(f.properties.refuge).addTo(resultLayer);
  });

  atRisk.forEach((f) => {
    const [lon, lat] = f.geometry.coordinates;
    L.circleMarker([lat, lon], {
      radius: 3.6, color: "#ffffff", weight: 1,
      fillColor: STATUS_COL[f.properties.status] || "#8a897f", fillOpacity: 0.95,
    }).bindTooltip(f.properties.NAME_OIK + " (" + (f.properties.census2021 ?? t("noCensus")) +
                   ") · " + (STATUS_KEY[f.properties.status] ? t(STATUS_KEY[f.properties.status]) : f.properties.status))
      .addTo(resultLayer);
  });

  const s = (overlay.summary || [])[h];
  $("ovLabel").textContent = s
    ? t("hourLabel", h, s.fire_km2, s.at_risk, s.routed, s.cut_off, s.impacted)
    : t("hourShort", h);
  $("ovSlider").value = h;
}

function stopPlay() {
  if (playTimer) { clearInterval(playTimer); playTimer = null; $("ovPlay").textContent = "▶"; }
}

async function showRunOverlay(runId) {
  try {
    const d = await api("/api/runs/" + runId + "/overlay");
    overlay = d;
    overlay.periods = d.perimeters.features.map((f) => f.properties.period)
      .sort((a, b) => a - b);
    const maxP = overlay.periods[overlay.periods.length - 1];
    $("ovSlider").max = maxP;
    hourCtl.hidden = false;
    buildMapLegend();
    mapLegend.hidden = false;
    renderHour(maxP);                       // land on the final hour, like the PNG
    const b = L.geoJSON(d.perimeters).getBounds();
    if (b.isValid()) map.fitBounds(b.pad(0.25));
  } catch (e) {
    /* overlay is a nicety - the cards/files already carry the result */
  }
}

function clearRunOverlay() {
  stopPlay();
  overlay = null;
  resultLayer.clearLayers();
  hourCtl.hidden = true;
  mapLegend.hidden = true;
}

$("ovSlider").addEventListener("input", (ev) => { stopPlay(); renderHour(+ev.target.value); });
$("ovClose").addEventListener("click", clearRunOverlay);
$("ovPlay").addEventListener("click", () => {
  if (playTimer) { stopPlay(); return; }
  $("ovPlay").textContent = "⏸";
  playTimer = setInterval(() => {
    const next = overlayHour + 1;
    if (!overlay || next > +$("ovSlider").max) { stopPlay(); return; }
    renderHour(next);
  }, 800);
});

/* The reply always ends with an advisory/limits statement, usually after
   a "---" separator; style that tail as a muted disclaimer. */
function replyHtml(text) {
  const parts = text.split(/\n-{3,}\n/);
  let html = renderText(parts[0]);
  if (parts.length > 1) {
    html += '<div class="disclaimer">' + renderText(parts.slice(1).join("\n")) + "</div>";
  }
  return html;
}

/* Display-only translation (see docker/translate.py). The agent always
   works and answers in Greek; in English mode its reply is translated for
   display and a request typed in English is translated before it is sent. */
const HAS_GREEK = /[\u0370-\u03ff\u1f00-\u1fff]/;

async function translateText(text, target) {
  const d = await api("/api/translate", { text, target });
  return d.text;
}

async function showReply(div) {
  const raw = div.dataset.reply;
  if (LANG !== "en") { div.innerHTML = replyHtml(raw); return; }
  if (div.dataset.replyEn) { div.innerHTML = replyHtml(div.dataset.replyEn); return; }
  if (div.dataset.translating) return;
  div.dataset.translating = "1";
  div.innerHTML = replyHtml(raw) + '<div class="disclaimer">' + escapeHtml(t("translating")) + "</div>";
  try {
    div.dataset.replyEn = await translateText(raw, "en");
  } catch (_) {
    delete div.dataset.translating;
    if (LANG === "en") {
      div.innerHTML = replyHtml(raw) + '<div class="disclaimer">' + escapeHtml(t("translateFailed")) + "</div>";
    }
    return;
  }
  delete div.dataset.translating;
  showReply(div);                           // the language may have changed meanwhile
}

function renderDone(data) {
  (data.cards || []).forEach((c) => {
    const div = document.createElement("div");
    div.className = "card";
    div.dataset.raw = c;                    // kept so a language switch can re-render it
    div.textContent = srv(c);
    chatLog.appendChild(div);
  });

  if (data.reply) {
    const div = addMsg("agent", replyHtml(data.reply));
    div.dataset.reply = data.reply;         // the agent's own (Greek) text, kept as written
    showReply(div);
  }

  if (data.files && data.files.length) {
    const wrap = document.createElement("div");
    wrap.className = "msg agent files";
    data.files.forEach((url) => {
      if (url.endsWith("map.png")) {
        const img = document.createElement("img");
        img.src = url; img.dataset.i18nAlt = "finalMap"; img.alt = t("finalMap"); img.loading = "lazy";
        wrap.appendChild(img);
      } else if (url.endsWith("map.mp4")) {
        const v = document.createElement("video");
        v.src = url; v.controls = true; v.muted = true; v.playsInline = true;
        wrap.appendChild(v);
      } else if (url.endsWith("fire_timesteps.html")) {
        const a = document.createElement("a");
        a.className = "dash"; a.href = url; a.target = "_blank"; a.rel = "noopener";
        a.dataset.i18n = "dashboard"; a.textContent = t("dashboard");
        wrap.appendChild(a);
      }
    });
    chatLog.appendChild(wrap);

    /* The interactive result lives ON the main map now: hourly playback of
       fire, routes and settlement states. run_id comes from the file URLs
       (/files/<run_id>/...) - if several runs happened in one chat turn,
       show the last one. */
    const runIds = [...new Set(data.files.map((u) => u.split("/")[2]))];
    if (runIds.length) {
      const rid = runIds[runIds.length - 1];
      showRunOverlay(rid);

      /* GIS downloads: GeoJSON, EPSG:2100 (first click generates them). */
      const gis = document.createElement("div");
      gis.className = "msg agent gis";
      const title = document.createElement("b");
      title.dataset.i18n = "gisTitle"; title.textContent = t("gisTitle");
      gis.appendChild(title);
      [["isochrones_polygons", "gis1"],
       ["isochrones_lines", "gis2"],
       ["settlements_evacuation", "gis3"],
       ["evacuation_routes", "gis4"],
      ].forEach(([name, key]) => {
        const a = document.createElement("a");
        a.href = "/api/runs/" + rid + "/export/" + name;
        a.dataset.i18n = key; a.textContent = t(key);
        gis.appendChild(a);
      });
      chatLog.appendChild(gis);
    }
  }
  chatLog.scrollTop = chatLog.scrollHeight;
}

$("chatForm").addEventListener("submit", async (ev) => {
  ev.preventDefault();
  const text = chatText.value.trim();
  if (!text || busy) return;

  addMsg("user", renderText(text));
  chatText.value = "";
  setBusy(true);
  const progress = addMsg("progress", '<span class="spinner"></span><span>' + escapeHtml(t("sending")) + "</span>");

  /* English mode: the agent is given the request in Greek. If the translation
     step fails, the request is sent as typed. */
  let outgoing = text;
  if (LANG === "en" && !HAS_GREEK.test(text)) {
    try { outgoing = await translateText(text, "el"); } catch (_) { outgoing = text; }
  }

  let streamId;
  try {
    const d = await api("/api/chat", { text: outgoing });
    streamId = d.stream_id;
  } catch (e) {
    progress.remove();
    setBusy(false);
    addMsg("error", renderText(e.status === 409 ? t("busy") : t("error") + srv(e.message)));
    return;
  }

  const es = new EventSource("/api/chat/" + streamId + "/stream");

  es.addEventListener("progress", (ev2) => {
    const msg = JSON.parse(ev2.data);
    progress.innerHTML = '<span class="spinner"></span><span>' + renderText(srv(msg)) + "</span>";
  });

  es.addEventListener("done", (ev2) => {
    es.close();                       // IMPORTANT: otherwise EventSource auto-reconnects
    progress.remove();
    setBusy(false);
    renderDone(JSON.parse(ev2.data));
  });

  /* One handler for BOTH cases: the server's own `event: error` (has .data)
     AND the browser's native connection-error event (no .data) dispatch with
     the same event type "error" - keep a single listener to avoid double
     handling. There is no stream replay server-side, so any drop is final. */
  es.addEventListener("error", (ev2) => {
    es.close();
    if (!progress.isConnected) return;   // already finalized by "done"
    progress.remove();
    setBusy(false);
    const detail = ev2.data ? srv(JSON.parse(ev2.data)) : t("streamLost");
    addMsg("error", renderText(t("error") + detail));
  });
});

/* Enter sends, Shift+Enter = newline */
chatText.addEventListener("keydown", (ev) => {
  if (ev.key === "Enter" && !ev.shiftKey) {
    ev.preventDefault();
    $("chatForm").requestSubmit();
  }
});

/* ---------- language switch ---------- */

function applyLang() {
  document.documentElement.lang = LANG;
  $("langEl").classList.toggle("active", LANG === "el");
  $("langEn").classList.toggle("active", LANG === "en");
  document.querySelectorAll("[data-i18n]").forEach((el) => { el.textContent = t(el.dataset.i18n); });
  document.querySelectorAll("[data-i18n-title]").forEach((el) => { el.title = t(el.dataset.i18nTitle); });
  document.querySelectorAll("[data-i18n-aria]").forEach((el) => { el.setAttribute("aria-label", t(el.dataset.i18nAria)); });
  document.querySelectorAll("[data-i18n-placeholder]").forEach((el) => { el.placeholder = t(el.dataset.i18nPlaceholder); });
  document.querySelectorAll("[data-i18n-alt]").forEach((el) => { el.alt = t(el.dataset.i18nAlt); });
  document.querySelectorAll(".card[data-raw]").forEach((el) => { el.textContent = srv(el.dataset.raw); });
  document.querySelectorAll(".msg.agent[data-reply]").forEach((el) => { showReply(el); });
  $("welcome").innerHTML = t("welcome");
  $("ovPlay").title = t("play");
  $("ovClose").title = t("closeResults");
  if (geomStatus.classList.contains("idle")) geomStatus.textContent = t("idle");
  buildLayersControl();
  buildFuelLegend();
  buildMapLegend();
  if (overlay) renderHour(overlayHour);
}

function setLang(l) {
  LANG = l;
  try { localStorage.setItem("wfeds_lang", l); } catch (_) { /* private mode */ }
  applyLang();
}

$("langEl").addEventListener("click", () => setLang("el"));
$("langEn").addEventListener("click", () => setLang("en"));
applyLang();

/* ---------- restore session on load ---------- */

(async function restore() {
  try {
    const s = await api("/api/state");
    (s.pins || []).forEach(([lat, lon]) => L.circleMarker([lat, lon], PIN_STYLE).addTo(pinLayer));
    (s.polygons || []).forEach((p) => L.polygon(p.vertices, POLY_STYLE).addTo(polyLayer));
    const n = (s.pins || []).length, k = (s.polygons || []).length;
    if (n || k) {
      setGeomStatus(t("restored", n, k));
    }
    if (s.busy) {
      setBusy(true);
      addMsg("progress", '<span class="spinner"></span><span>' + escapeHtml(t("running")) + "</span>");
    }
  } catch (_) { /* first visit, nothing to restore */ }
})();

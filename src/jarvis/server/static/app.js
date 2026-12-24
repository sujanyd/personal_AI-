// JARVIS HUD: live event stream, voice in/out with wake word and barge-in, screen vision,
// approval gate, memory and reminder drawers. No framework, no build step.

const $ = (sel) => document.querySelector(sel);
const params = new URLSearchParams(location.search);
const TOKEN = params.get("token") || localStorage.getItem("jarvis.token") || "";
if (params.get("token")) localStorage.setItem("jarvis.token", TOKEN);
// One conversation per computer, kept in Jarvis's database, so closing the window, switching
// between the app and the browser, or restarting never loses it. ?session=x opens another one.
const SESSION = params.get("session") || "me";

const state = {
  ws: null, retry: 0, mode: "offline", bubble: null, bubbleText: "", runs: new Map(),
  approvals: [], speaking: false, listening: false, level: 0, attachments: [], screen: null,
  coreState: "STANDBY",
};

// ------------------------------------------------------------------ helpers
const api = async (path, opts = {}) => {
  const headers = { "Content-Type": "application/json", ...(TOKEN ? { Authorization: `Bearer ${TOKEN}` } : {}) };
  const res = await fetch(path, { ...opts, headers: { ...headers, ...(opts.headers || {}) } });
  if (!res.ok) throw new Error(`${res.status} ${(await res.text()).slice(0, 200)}`);
  return res.json();
};
const el = (tag, cls, text) => { const n = document.createElement(tag); if (cls) n.className = cls; if (text != null) n.textContent = text; return n; };
const scroll = (node) => { node.scrollTop = node.scrollHeight; };
const ICON = { ok: "i-check", warn: "i-bolt", memory: "i-memory", reminder: "i-bell", "": "i-wave" };
function icon(name) {
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  svg.setAttribute("class", "ic");
  const use = document.createElementNS("http://www.w3.org/2000/svg", "use");
  use.setAttribute("href", `#${name}`);
  svg.append(use);
  return svg;
}
function toast(text, kind = "", iconName = null) {
  const t = el("div", `toast ${kind}`);
  t.append(icon(iconName || ICON[kind] || ICON[""]), el("span", "", text));
  $("#toasts").append(t);
  setTimeout(() => t.remove(), 6000);
}
const STATE_WORDS = {
  STANDBY: "ready", LISTENING: "listening", PROCESSING: "thinking", SPEAKING: "speaking",
  "AWAITING PERMISSION": "your call", "YES, SIR?": "yes?",
};
function setCore(s) {
  state.coreState = s;
  $("#coreState").textContent = STATE_WORDS[s] || s.toLowerCase();
  document.body.dataset.state = s;
}
function addMsg(role, text, imgs = []) {
  const m = el("div", `msg ${role}`, text);
  imgs.forEach((src) => { const i = el("img"); i.src = src; i.alt = "attachment"; m.append(i); });
  $("#log").append(m); scroll($("#log"));
  return m;
}

// ------------------------------------------------------------------ websocket
function connect() {
  const proto = location.protocol === "https:" ? "wss" : "ws";
  const ws = new WebSocket(`${proto}://${location.host}/ws?session_id=${SESSION}&token=${encodeURIComponent(TOKEN)}`);
  state.ws = ws;
  ws.onopen = () => { state.retry = 0; };
  ws.onmessage = (e) => handle(JSON.parse(e.data));
  ws.onclose = (e) => {
    $("#mode").textContent = e.code === 4401 ? "bad token" : "reconnecting…";
    $("#mode").className = "pill";
    const wait = Math.min(10000, 500 * 2 ** state.retry++);
    setTimeout(connect, wait);
  };
}

function handle(ev) {
  const d = ev.data || {};
  switch (ev.type) {
    case "hello":
      setMode(d.mode, d.model);
      state.keyName = d.key_name || "GOOGLE_API_KEY";
      state.provider = d.provider || "gemini";
      if (d.needs_key && !sessionStorage.getItem("jarvis.keySkipped")) openKeySetup();
      (d.pending || []).forEach(queueApproval);
      break;
    case "mode.changed":
      setMode(d.mode, d.model);
      break;
    case "run.started":
      setCore("PROCESSING");
      $("#ops").replaceChildren();
      $("#ops").append(el("p", "empty", "Working on it…"));
      $("#thoughts").textContent = state.mode === "online" ? "" : "Offline brain: deterministic intent routing, no LLM reasoning.";
      state.bubbleText = ""; state.thinking = false;
      state.bubble = addMsg("jarvis", "");
      state.bubble.classList.add("typing");
      break;
    case "text.delta":
      if (!state.bubble) state.bubble = addMsg("jarvis", "");
      state.bubbleText += d.delta;
      state.bubble.textContent = state.bubbleText;
      state.bubble.classList.add("typing");
      scroll($("#log"));
      break;
    case "thinking":
      if (!state.thinking) { $("#thoughts").textContent = ""; state.thinking = true; }
      $("#thoughts").textContent += d.delta; scroll($("#thoughts"));
      break;
    case "tool.started": {
      $("#ops").querySelector(".empty")?.remove();
      const card = el("div", "op running");
      const head = el("div", "op-head");
      head.append(el("span", "op-name", d.name), el("span", `badge ${d.risk}`, d.risk));
      card.append(head, el("div", "op-out", JSON.stringify(d.args)));
      card.dataset.name = d.name;
      $("#ops").append(card); scroll($("#ops"));
      break;
    }
    case "tool.finished": {
      const cards = [...document.querySelectorAll(`.op.running[data-name="${CSS.escape(d.name)}"]`)];
      const card = cards[0];
      if (card) {
        card.classList.remove("running");
        if (!d.ok) card.classList.add("fail");
        card.querySelector(".op-out").textContent = `${d.decision !== "auto" ? `[${d.decision}] ` : ""}${d.output}`;
        card.querySelector(".op-head").append(el("span", "muted", `${Math.round(d.ms)} ms`));
      }
      break;
    }
    case "approval.requested": queueApproval(d); break;
    case "approval.resolved":
      state.approvals = state.approvals.filter((a) => a.id !== d.id);
      showNextApproval();
      break;
    case "run.finished": finishRun(d, ev.run_id); break;
    case "run.failed":
      finishRun({ text: d.text, error: d.error }, ev.run_id); break;
    case "reminder.fired": {
      const msg = d.result ? d.result : `Reminder: ${d.text}`;
      addMsg("system", `Reminder: ${d.text}`);
      if (d.result) addMsg("jarvis", d.result);
      toast(d.text, "", "i-bell");
      speak(msg);
      refreshStatus();
      break;
    }
    case "memory.saved": toast(`Remembered: ${d.text}`, "", "i-memory"); refreshStatus(); break;
    case "notice": addMsg("system", d.message); break;
    case "error": addMsg("system", d.message); break;
  }
}

function finishRun(d, runId) {
  if (!state.bubble) state.bubble = addMsg("jarvis", "");
  state.bubble.classList.remove("typing");
  state.bubble.textContent = d.text || state.bubbleText;
  const tools = (d.tool_calls || []).map((t) => t.name.replaceAll("_", " ")).join(", ");
  const secs = (d.ms || 0) >= 1000 ? `${((d.ms || 0) / 1000).toFixed(1)} s` : `${Math.round(d.ms || 0)} ms`;
  const meta = el("span", "meta", `${secs}${tools ? `, used ${tools}` : ""}${d.mode === "offline" || d.mode === "offline-fallback" ? ", offline" : ""}`);
  state.bubble.append(meta);
  $("#runInfo").textContent = runId ? `run ${runId}` : "";
  speak(d.text);
  state.bubble = null;
  setCore(state.listening ? "LISTENING" : "STANDBY");
  refreshStatus();
}

// ------------------------------------------------------------------ sending
async function send(text) {
  text = text.trim();
  const images = [...state.attachments];
  if (state.screen) { const frame = grabFrame(); if (frame) images.push(frame); }
  if (!text && !images.length) return;
  stopSpeaking();
  addMsg("user", text || "(image)", images.map((i) => `data:${i.media_type};base64,${i.data}`));
  state.attachments = []; $("#attachments").replaceChildren();
  if (state.ws && state.ws.readyState === WebSocket.OPEN) {
    state.ws.send(JSON.stringify({ type: "chat", text, images }));
  } else {
    try { const r = await api("/api/chat", { method: "POST", body: JSON.stringify({ message: text, session_id: SESSION, images }) }); finishRun(r, r.run_id); }
    catch (e) { addMsg("system", `Couldn't reach Jarvis: ${e.message}`); }
  }
}
$("#composer").addEventListener("submit", (e) => { e.preventDefault(); const v = $("#input").value; $("#input").value = ""; send(v); });

// ------------------------------------------------------------------ approvals
function queueApproval(a) {
  if (!state.approvals.find((x) => x.id === a.id)) state.approvals.push(a);
  showNextApproval();
}
function showNextApproval() {
  const a = state.approvals[0];
  const modal = $("#approval");
  if (!a) { modal.hidden = true; return; }
  $("#apTool").textContent = a.tool;
  $("#apArgs").textContent = JSON.stringify(a.args, null, 2);
  $("#apRisk").textContent = a.risk; $("#apRisk").className = `risk ${a.risk}`;
  modal.hidden = false;
  setCore("AWAITING PERMISSION");
  speak(`I need your permission to run ${a.tool.replaceAll("_", " ")}.`);
}
function decide(approved, always = false) {
  const a = state.approvals.shift();
  if (!a) return;
  state.ws?.send(JSON.stringify({ type: "approve", id: a.id, approved, always }));
  showNextApproval();
  if (!state.approvals.length) setCore("PROCESSING");
}
$("#apAllow").onclick = () => decide(true);
$("#apAlways").onclick = () => decide(true, true);
$("#apDeny").onclick = () => decide(false);

// ------------------------------------------------------------------ voice out (TTS)
let voice = null;
function pickVoice() {
  const voices = speechSynthesis.getVoices();
  voice = voices.find((v) => /en-GB/i.test(v.lang) && /male|daniel|george|arthur|ryan/i.test(v.name))
    || voices.find((v) => /en-GB/i.test(v.lang)) || voices.find((v) => /^en/i.test(v.lang)) || null;
}
if ("speechSynthesis" in window) { pickVoice(); speechSynthesis.onvoiceschanged = pickVoice; }
function speak(text) {
  if (!text || !$("#ttsToggle").checked || !("speechSynthesis" in window)) return;
  const clean = text.replace(/[*_`#>]/g, "").replace(/https?:\/\/\S+/g, "the link").slice(0, 900);
  const u = new SpeechSynthesisUtterance(clean);
  if (voice) u.voice = voice;
  u.rate = 1.03; u.pitch = 0.95;
  u.onstart = () => { state.speaking = true; setCore("SPEAKING"); };
  u.onend = u.onerror = () => { state.speaking = false; setCore(state.listening ? "LISTENING" : "STANDBY"); };
  speechSynthesis.speak(u);
}
function stopSpeaking() { if ("speechSynthesis" in window) speechSynthesis.cancel(); state.speaking = false; }

// ------------------------------------------------------------------ voice in (STT, wake word, barge-in)
const SR = window.SpeechRecognition || window.webkitSpeechRecognition;
let rec = null, wakeMode = false, armed = false, armTimer = null;
function startRecognition(continuous) {
  if (!SR) {
    if (window.pywebview) {
      toast("Voice input needs a browser. Opening Jarvis in your browser…", "warn");
      window.pywebview.api.open_in_browser();
    } else {
      toast("Voice input needs Chrome or Edge (Web Speech API).", "warn");
    }
    return;
  }
  if (rec) rec.abort();
  rec = new SR();
  rec.lang = navigator.language || "en-US";
  rec.continuous = continuous; rec.interimResults = true;
  rec.onstart = () => { state.listening = true; $("#micBtn").classList.add("listening"); setCore("LISTENING"); startMeter(); };
  rec.onspeechstart = () => { if (state.speaking) stopSpeaking(); };  // barge-in
  rec.onresult = (e) => {
    let interim = "", final = "";
    for (let i = e.resultIndex; i < e.results.length; i++) {
      const t = e.results[i][0].transcript;
      if (e.results[i].isFinal) final += t; else interim += t;
    }
    if (state.speaking && (interim || final)) stopSpeaking();
    $("#caption").textContent = interim || final;
    if (!final) return;
    final = final.trim();
    if (!wakeMode) { send(final); return; }
    const m = final.match(/\b(?:hey |ok |okay )?jarvis\b[\s,.!]*(.*)$/i);
    if (m) {
      if (m[1].trim()) send(m[1]); else arm();
    } else if (armed) { disarm(); send(final); }
  };
  rec.onerror = (e) => { if (e.error === "not-allowed") { toast("Microphone permission denied.", "warn"); wakeMode = false; $("#wakeToggle").checked = false; } };
  rec.onend = () => {
    state.listening = false; $("#micBtn").classList.remove("listening"); stopMeter();
    if (state.coreState === "LISTENING") setCore("STANDBY");
    if (wakeMode) setTimeout(() => startRecognition(true), 250);  // keep the wake word alive
  };
  rec.start();
}
function arm() { armed = true; setCore("YES, SIR?"); speak("Yes?"); clearTimeout(armTimer); armTimer = setTimeout(disarm, 8000); }
function disarm() { armed = false; clearTimeout(armTimer); }
$("#micBtn").onclick = () => { if (state.listening && !wakeMode) { rec?.stop(); return; } stopSpeaking(); startRecognition(false); };
$("#wakeToggle").onchange = (e) => {
  wakeMode = e.target.checked;
  if (wakeMode) { startRecognition(true); toast("Say “Jarvis, …” any time."); } else rec?.abort();
};

// microphone level meter drives the core animation while listening
let audioCtx = null, analyser = null, micStream = null, meterRaf = null;
async function startMeter() {
  try {
    micStream = await navigator.mediaDevices.getUserMedia({ audio: true });
    audioCtx = new AudioContext();
    analyser = audioCtx.createAnalyser(); analyser.fftSize = 256;
    audioCtx.createMediaStreamSource(micStream).connect(analyser);
    const buf = new Uint8Array(analyser.frequencyBinCount);
    const tick = () => { analyser.getByteFrequencyData(buf); state.level = buf.reduce((a, b) => a + b, 0) / buf.length / 128; meterRaf = requestAnimationFrame(tick); };
    tick();
  } catch { /* meter is decorative */ }
}
function stopMeter() { cancelAnimationFrame(meterRaf); micStream?.getTracks().forEach((t) => t.stop()); audioCtx?.close(); audioCtx = null; state.level = 0; }

// ------------------------------------------------------------------ vision: screen share + images
$("#eyeBtn").onclick = async () => {
  if (state.screen) { state.screen.getTracks().forEach((t) => t.stop()); state.screen = null; $("#eyeBtn").classList.remove("active"); toast("Stopped looking at your screen."); return; }
  try {
    state.screen = await navigator.mediaDevices.getDisplayMedia({ video: { frameRate: 2 }, audio: false });
    const v = $("#screenVideo"); v.srcObject = state.screen; await v.play();
    $("#eyeBtn").classList.add("active");
    state.screen.getVideoTracks()[0].onended = () => { state.screen = null; $("#eyeBtn").classList.remove("active"); };
    toast("I can see your screen. Ask me about it, e.g. “what's this error?”");
    if (state.mode !== "online") toast("Vision needs the online brain connected (GOOGLE_API_KEY).", "warn");
  } catch { toast("Screen sharing was cancelled.", "warn"); }
};
function grabFrame() {
  const v = $("#screenVideo");
  if (!v.videoWidth) return null;
  const scale = Math.min(1, 1440 / v.videoWidth);
  const c = document.createElement("canvas");
  c.width = Math.round(v.videoWidth * scale); c.height = Math.round(v.videoHeight * scale);
  c.getContext("2d").drawImage(v, 0, 0, c.width, c.height);
  return { media_type: "image/jpeg", data: c.toDataURL("image/jpeg", 0.8).split(",")[1] };
}
function addAttachment(file) {
  if (!file || !file.type.startsWith("image/")) return;
  if (file.size > 5e6) { toast("Images must be under 5 MB.", "warn"); return; }
  const r = new FileReader();
  r.onload = () => {
    const [head, data] = r.result.split(",");
    state.attachments.push({ media_type: head.match(/data:(.*);/)[1], data });
    const img = el("img"); img.src = r.result; img.alt = file.name; $("#attachments").append(img);
  };
  r.readAsDataURL(file);
}
$("#fileInput").onchange = (e) => addAttachment(e.target.files[0]);
document.addEventListener("dragover", (e) => e.preventDefault());
document.addEventListener("drop", (e) => { e.preventDefault(); [...e.dataTransfer.files].forEach(addAttachment); });
document.addEventListener("paste", (e) => { [...(e.clipboardData?.files || [])].forEach(addAttachment); });

// ------------------------------------------------------------------ telemetry + drawers
async function refreshStatus() {
  try {
    const s = await api("/api/status");
    const sys = s.system;
    setGauge("cpu", sys.cpu_percent); setGauge("ram", sys.ram_percent); setGauge("disk", sys.disk_percent);
    setGauge("bat", sys.battery_percent, sys.battery_percent == null ? "AC" : null, true);
    $("#factCount").textContent = s.facts; $("#remCount").textContent = s.reminders;
  } catch { /* server restarting */ }
}
function setGauge(key, value, label = null, invert = false) {
  const g = document.querySelector(`.gauge[data-key="${key}"]`);
  const v = value == null ? 100 : value;
  g.querySelector("i").style.width = `${v}%`;
  g.querySelector(".g-val").textContent = label ?? `${Math.round(v)}%`;
  g.classList.toggle("hot", invert ? v < 20 : v > 85);
}
setInterval(refreshStatus, 3000);
setInterval(() => { $("#clock").textContent = new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" }); }, 1000);

function openDrawer(title, build) { $("#drawerTitle").textContent = title; $("#drawerBody").replaceChildren(); build($("#drawerBody")); $("#drawer").hidden = false; }
$("#drawerClose").onclick = () => { $("#drawer").hidden = true; };
$("#memBtn").onclick = () => openDrawer("What I remember", async (body) => {
  const form = el("form"); const inp = el("input"); inp.placeholder = "Teach me something about you…";
  form.append(inp);
  form.onsubmit = async (e) => { e.preventDefault(); if (!inp.value.trim()) return; await api("/api/memory", { method: "POST", body: JSON.stringify({ text: inp.value }) }); $("#memBtn").click(); };
  body.append(form);
  const facts = await api("/api/memory");
  if (!facts.length) body.append(el("p", "muted", "Nothing yet. Tell me about yourself."));
  facts.forEach((f) => {
    const row = el("div", "item"); const left = el("div"); left.append(el("div", "", f.text), el("small", "", f.category));
    const del = el("button", "ghost", "forget"); del.onclick = async () => { await api(`/api/memory/${f.id}`, { method: "DELETE" }); row.remove(); refreshStatus(); };
    row.append(left, del); body.append(row);
  });
});
$("#remBtn").onclick = () => openDrawer("Reminders", async (body) => {
  const items = await api("/api/reminders");
  if (!items.length) body.append(el("p", "muted", "No reminders. Try “remind me in 20 minutes to stretch”."));
  items.forEach((r) => {
    const row = el("div", "item"); const left = el("div");
    left.append(el("div", "", r.text), el("small", "", `${new Date(r.due_at * 1000).toLocaleString([], { weekday: "short", day: "numeric", month: "short", hour: "2-digit", minute: "2-digit" })}${r.every_s ? (r.every_s < 0 ? ", every weekday" : ", repeats") : ""}`));
    const del = el("button", "ghost", "cancel"); del.onclick = async () => { await api(`/api/reminders/${r.id}`, { method: "DELETE" }); row.remove(); refreshStatus(); };
    row.append(left, del); body.append(row);
  });
});
document.addEventListener("keydown", (e) => {
  if (e.key === "Escape") { $("#drawer").hidden = true; stopSpeaking(); }
  if (e.key === " " && e.ctrlKey) { e.preventDefault(); $("#micBtn").click(); }
});

// ------------------------------------------------------------------ the orb (canvas)
// A soft, liquid orb: three blobs whose outlines are summed sine waves. They swell with the
// microphone level while listening, ripple while Jarvis speaks and churn while it thinks.
const cv = $("#core"), cx = cv.getContext("2d");
const PALETTES = {
  STANDBY: ["#00e5ff", "#0284c7", "#38bdf8"],
  LISTENING: ["#38bdf8", "#00e5ff", "#10b981"],
  PROCESSING: ["#ffb800", "#00e5ff", "#0284c7"],
  SPEAKING: ["#00e5ff", "#7dd3fc", "#0ea5e9"],
  "AWAITING PERMISSION": ["#ffb800", "#ff4d4f", "#0284c7"],
  "YES, SIR?": ["#38bdf8", "#00e5ff", "#7dd3fc"],
};
const reduceMotion = matchMedia("(prefers-reduced-motion: reduce)").matches;
let t0 = performance.now(), energy = 0;
function blob(t, r, amp, seed, speed) {
  cx.beginPath();
  for (let i = 0; i <= 120; i++) {
    const a = (i / 120) * Math.PI * 2;
    const k = 1 + amp * (0.55 * Math.sin(a * 3 + t * speed + seed) + 0.3 * Math.sin(a * 5 - t * speed * 1.3 + seed * 2) + 0.15 * Math.sin(a * 9 + t * speed * 2));
    const x = Math.cos(a) * r * k, y = Math.sin(a) * r * k;
    i ? cx.lineTo(x, y) : cx.moveTo(x, y);
  }
  cx.closePath();
}
function draw(now) {
  const t = reduceMotion ? 0 : (now - t0) / 1000, W = cv.width, c = W / 2;
  const [a, b, d] = PALETTES[state.coreState] || PALETTES.STANDBY;
  const target = state.speaking ? 0.45 + 0.35 * Math.abs(Math.sin(t * 8) * Math.sin(t * 2.7))
    : state.coreState === "PROCESSING" ? 0.35 : state.listening ? 0.15 + state.level : 0.12;
  energy += (target - energy) * 0.08;
  cx.clearRect(0, 0, W, W);
  cx.save(); cx.translate(c, c);
  // halo
  const halo = cx.createRadialGradient(0, 0, 60, 0, 0, c);
  halo.addColorStop(0, `${a}55`); halo.addColorStop(0.6, `${b}18`); halo.addColorStop(1, "transparent");
  cx.fillStyle = halo; cx.fillRect(-c, -c, W, W);
  cx.globalCompositeOperation = "lighter";
  const base = 150 + energy * 26;
  const layers = [[d, base * 1.08, 0.10 + energy * 0.16, 1.7, 0.5], [b, base, 0.12 + energy * 0.2, 0.4, 0.8], [a, base * 0.86, 0.09 + energy * 0.24, 3.1, 1.25]];
  layers.forEach(([col, r, amp, seed, speed]) => {
    const g = cx.createRadialGradient(-r * 0.35, -r * 0.4, r * 0.1, 0, 0, r * 1.25);
    g.addColorStop(0, "#ffffff40"); g.addColorStop(0.3, `${col}b0`); g.addColorStop(1, `${col}00`);
    cx.fillStyle = g; blob(t, r, amp, seed, speed); cx.fill();
  });
  cx.globalCompositeOperation = "source-over";
  // Outer Arc-Reactor precision degree ticks
  cx.save();
  cx.rotate(t * 0.12);
  cx.strokeStyle = `${a}55`;
  cx.lineWidth = 1.5;
  for (let i = 0; i < 36; i++) {
    const ang = (i / 36) * Math.PI * 2;
    const r1 = base * 1.58, r2 = i % 3 === 0 ? base * 1.72 : base * 1.65;
    cx.beginPath();
    cx.moveTo(Math.cos(ang) * r1, Math.sin(ang) * r1);
    cx.lineTo(Math.cos(ang) * r2, Math.sin(ang) * r2);
    cx.stroke();
  }
  cx.restore();

  // Counter-rotating segmented holographic rings
  cx.save();
  cx.rotate(-t * (0.28 + energy * 0.6));
  cx.strokeStyle = `${d}99`;
  cx.lineWidth = 2.5;
  cx.setLineDash([28, 16, 10, 16]);
  cx.beginPath(); cx.arc(0, 0, base * 1.38, 0, Math.PI * 2); cx.stroke();
  cx.restore();

  cx.save();
  cx.rotate(t * (0.42 + energy * 0.8));
  cx.strokeStyle = `${a}cc`;
  cx.lineWidth = 2;
  cx.setLineDash([48, 24]);
  cx.beginPath(); cx.arc(0, 0, base * 1.18, 0, Math.PI * 2); cx.stroke();
  cx.restore();

  // Tilted orbital telemetry ring + node
  cx.rotate(t * 0.18);
  cx.strokeStyle = `${a}66`; cx.lineWidth = 1.5;
  cx.beginPath(); cx.ellipse(0, 0, base * 1.48, base * 0.44, 0.4, 0, Math.PI * 2); cx.stroke();
  cx.fillStyle = "#e0f7ff"; const o = t * 1.1;
  cx.beginPath(); cx.arc(Math.cos(o) * base * 1.48 * Math.cos(0.4) - Math.sin(o) * base * 0.44 * Math.sin(0.4), Math.cos(o) * base * 1.48 * Math.sin(0.4) + Math.sin(o) * base * 0.44 * Math.cos(0.4), 4.5, 0, Math.PI * 2); cx.fill();
  cx.restore();
  requestAnimationFrame(draw);
}
requestAnimationFrame(draw);

// ------------------------------------------------------------------ boot
// ------------------------------------------------------------------ API key setup
function setMode(mode, model) {
  state.mode = mode;
  $("#mode").textContent = mode === "online" ? `Online, ${model || "LLM"}` : "Offline, add a key";
  $("#mode").className = `pill ${mode === "online" ? "online" : "offline"}`;
}
function openKeySetup() {
  const gemini = (state.provider || "gemini") === "gemini";
  $("#keyProvider").textContent = gemini ? "Google Gemini" : "Anthropic Claude";
  $("#keyName").textContent = state.keyName || "GOOGLE_API_KEY";
  $("#keyHelp").hidden = !gemini;
  $("#keyError").hidden = true;
  $("#keyInput").value = "";
  $("#keySetup").hidden = false;
  setTimeout(() => $("#keyInput").focus(), 50);
}
function closeKeySetup() { $("#keySetup").hidden = true; }
$("#mode").addEventListener("click", openKeySetup);
$("#keySkip").addEventListener("click", () => { sessionStorage.setItem("jarvis.keySkipped", "1"); closeKeySetup(); });
$("#keyShow").addEventListener("click", () => {
  const i = $("#keyInput"); i.type = i.type === "password" ? "text" : "password";
});
$("#keySetup").addEventListener("keydown", (e) => { if (e.key === "Escape") $("#keySkip").click(); });
$("#keyForm").addEventListener("submit", async (e) => {
  e.preventDefault();
  const key = $("#keyInput").value.trim();
  const err = $("#keyError");
  err.hidden = true;
  if (key.length < 10 || !/^[A-Za-z0-9_\-.]+$/.test(key)) {
    err.textContent = "That doesn't look like an API key. Paste the whole key, with no spaces.";
    err.hidden = false;
    return;
  }
  const btn = $("#keySave");
  btn.disabled = true; btn.textContent = "Checking…";
  try {
    const res = await api("/api/setup/key", { method: "POST", body: JSON.stringify({ api_key: key }) });
    $("#keyInput").value = "";
    closeKeySetup();
    setMode(res.mode, res.model);
    toast(`Key saved to ${res.saved_to}. Jarvis is online with ${res.model}.`, "ok");
    if (res.warning) toast(`Note: ${res.warning}.`, "warn");
  } catch (ex) {
    const msg = String(ex.message || ex);
    const detail = (msg.match(/"detail":"([^"]+)"/) || [])[1];
    err.textContent = detail || "Couldn't save the key. Is Jarvis still running?";
    err.hidden = false;
  } finally {
    btn.disabled = false; btn.textContent = "Save and connect";
  }
});

const WELCOME = "Good to see you. Type below, press the mic, or switch on “Listen for Jarvis” and just say my name. The eye button lets me see your screen.";

function dayLabel(ts) {
  const d = new Date(ts * 1000), today = new Date();
  const days = Math.round((new Date(today.toDateString()) - new Date(d.toDateString())) / 864e5);
  if (days === 0) return "Today";
  if (days === 1) return "Yesterday";
  return d.toLocaleDateString(undefined, { weekday: "long", day: "numeric", month: "long" });
}

// Bring back the conversation so far, with a divider for each day.
async function loadHistory() {
  try {
    const { messages } = await api(`/api/history/${encodeURIComponent(SESSION)}?limit=80`);
    if (!messages.length) { addMsg("jarvis", WELCOME); return; }
    let day = "";
    for (const m of messages) {
      const label = dayLabel(m.created_at);
      if (label !== day) { day = label; $("#log").append(el("div", "day", label)); }
      addMsg(m.role === "user" ? "user" : "jarvis", m.content).classList.add("past");
    }
    $("#log").append(el("div", "day", "Now"));
    scroll($("#log"));
  } catch {
    addMsg("jarvis", WELCOME);
  }
}

connect();
refreshStatus();
loadHistory();

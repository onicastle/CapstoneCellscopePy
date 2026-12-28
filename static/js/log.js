// Structured logging: console + on-page debug panel (#debugLog) + forwarded to the server log (/api/log).
const entries = [];
let panel = null;

export function stats(u8, channels = 1) {
  let min = 255, max = 0, sum = 0;
  const n = u8.length;
  for (let i = 0; i < n; i++) { const v = u8[i]; if (v < min) min = v; if (v > max) max = v; sum += v; }
  const samples = [];
  for (let k = 0; k < 5 && n; k++) {
    const i = Math.floor((k * (n / channels - 1)) / 4) * channels;
    samples.push(Array.from(u8.subarray(i, i + channels)));
  }
  return { n, min, max, mean: +(sum / Math.max(n, 1)).toFixed(2), samples };
}

export function log(level, msg, data) {
  const e = { t: +performance.now().toFixed(1), level, msg, data };
  entries.push(e);
  if (entries.length > 500) entries.shift();
  (console[level] || console.log)(`[cellscope] ${msg}`, data ?? "");
  panel ??= document.getElementById("debugLog");
  if (panel) {
    panel.textContent += `${e.t}ms ${level.toUpperCase()} ${msg}${data !== undefined ? " " + JSON.stringify(data) : ""}\n`;
    panel.scrollTop = panel.scrollHeight;
  }
  try {
    navigator.sendBeacon?.("/api/log", new Blob([JSON.stringify({ level, msg, data })], { type: "application/json" }));
  } catch { /* logging must never break processing */ }
}

export const debug = (m, d) => log("debug", m, d);
export const info = (m, d) => log("info", m, d);
export const warn = (m, d) => log("warn", m, d);
export const error = (m, d) => log("error", m, d);

window.addEventListener("error", (ev) => error("window error", { message: ev.message }));
window.addEventListener("unhandledrejection", (ev) => error("unhandled rejection", { reason: String(ev.reason) }));

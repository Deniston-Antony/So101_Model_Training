"use strict";
/* SO-101 Bimanual Language Lab - front end (no external dependencies). */

const $ = (id) => document.getElementById(id);
const S = {
  run: null, runs: [], presets: {}, resources: null, test: null, models: [], training: false,
  source: "train", frames: { train: null, test: null }, metrics: [], evals: [], metricsRun: null,
  lastIter: 0, tableView: false, lastTestBusy: false, examplesLoaded: false, modelSel: null,
};

// ------------------------------------------------------------------ helpers
const fmtPct = (v, d = 0) => (v === null || v === undefined || Number.isNaN(v)) ? "–" : (v * 100).toFixed(d) + "%";
const fmtNum = (v) => (v === null || v === undefined) ? "–" : Number(v).toLocaleString("en-US");
const fmtCompact = (v) => {
  if (v === null || v === undefined) return "–";
  const a = Math.abs(v);
  if (a >= 1e6) return (v / 1e6).toFixed(a >= 1e7 ? 0 : 1) + "M";
  if (a >= 1e4) return (v / 1e3).toFixed(0) + "K";
  if (a >= 1e3) return (v / 1e3).toFixed(1) + "K";
  return String(Math.round(v * 100) / 100);
};
function fmtDur(s) {
  if (s === null || s === undefined || !isFinite(s)) return "–";
  s = Math.max(0, Math.round(s));
  const h = Math.floor(s / 3600), m = Math.floor((s % 3600) / 60), sec = s % 60;
  return h ? `${h}h ${String(m).padStart(2, "0")}m` : m ? `${m}m ${String(sec).padStart(2, "0")}s` : `${sec}s`;
}
function el(tag, attrs = {}, ...kids) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === "class") e.className = v;
    else if (k === "text") e.textContent = v;
    else if (k.startsWith("on")) e.addEventListener(k.slice(2), v);
    else e.setAttribute(k, v);
  }
  for (const k of kids) if (k !== null && k !== undefined) e.append(k);
  return e;
}
const svgEl = (tag, attrs = {}) => {
  const e = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
  return e;
};
async function api(path, body) {
  const opt = body === undefined ? {} : { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) };
  const r = await fetch(path, opt);
  if (!r.ok) {
    let msg = r.statusText;
    try { msg = (await r.json()).detail || msg; } catch (e) { /* ignore */ }
    throw new Error(msg);
  }
  return r.json();
}
function cssVar(name) { return getComputedStyle(document.body).getPropertyValue(name).trim(); }

// ------------------------------------------------------------------ tooltip
const tip = $("tooltip");
function showTip(x, y, title, rows) {
  tip.replaceChildren(el("div", { class: "tt-title", text: title }));
  for (const r of rows) {
    const lk = el("span", { class: "lk" }); lk.style.background = r.color;
    tip.append(el("div", { class: "tt-row" }, lk, el("b", { text: r.value }), el("span", { class: "muted", text: r.name })));
  }
  tip.hidden = false;
  const w = tip.offsetWidth, h = tip.offsetHeight;
  tip.style.left = Math.min(window.innerWidth - w - 8, x + 14) + "px";
  tip.style.top = Math.max(8, y - h - 10) + "px";
}
function hideTip() { tip.hidden = true; }

// ------------------------------------------------------------------ line chart (SVG)
function niceTicks(lo, hi, n = 4) {
  const span = hi - lo || 1;
  const step0 = span / n, mag = Math.pow(10, Math.floor(Math.log10(step0)));
  const err = step0 / mag;
  const step = (err >= 7.5 ? 10 : err >= 3 ? 5 : err >= 1.5 ? 2 : 1) * mag;
  const ticks = [];
  for (let v = Math.ceil(lo / step) * step; v <= hi + step * 1e-9; v += step) ticks.push(+v.toPrecision(12));
  return ticks;
}
function logTicks(lo, hi) {
  const out = [];
  for (let e = Math.floor(Math.log10(lo)); e <= Math.ceil(Math.log10(hi)); e++)
    for (const m of [1, 3]) { const v = m * Math.pow(10, e); if (v >= lo * 0.999 && v <= hi * 1.001) out.push(v); }
  return out;
}

function lineChart(fig, cfg) {
  const plot = fig.querySelector(".plot");
  const table = fig.querySelector(".table-view");
  const series = cfg.series.filter((s) => s.points.length);
  const W = Math.max(280, plot.clientWidth || 520), H = cfg.height || 170;
  const m = { l: 46, r: 96, t: 14, b: 22 };
  const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": fig.querySelector("figcaption").textContent });
  plot.replaceChildren(svg);
  // legend (always for >= 2 series)
  const old = fig.querySelector(".chart-legend");
  if (old) old.remove();
  if (cfg.series.length >= 2) {
    const lg = el("div", { class: "chart-legend" });
    for (const s of cfg.series) {
      const lk = el("span", { class: "lk" }); lk.style.background = cssVar(s.color);
      lg.append(el("span", {}, lk, document.createTextNode(s.name)));
    }
    plot.before(lg);
  }
  if (!series.length) {
    svg.append(Object.assign(svgEl("text", { x: W / 2, y: H / 2, "text-anchor": "middle", class: "empty" }), { textContent: cfg.empty || "Waiting for data…" }));
    renderTable(table, cfg);
    return;
  }
  const xs = series.flatMap((s) => s.points.map((p) => p[0]));
  const ys = series.flatMap((s) => s.points.map((p) => p[1])).filter((v) => v !== null && isFinite(v));
  let x0 = cfg.x0 ?? Math.min(...xs), x1 = cfg.x1 ?? Math.max(...xs);
  if (x1 <= x0) x1 = x0 + 1;
  let y0, y1, ticks, ty;
  if (cfg.log) {
    const pos = ys.filter((v) => v > 0);
    y0 = Math.pow(10, Math.floor(Math.log10(Math.min(...pos)) * 2) / 2);
    y1 = Math.pow(10, Math.ceil(Math.log10(Math.max(...pos)) * 2) / 2);
    ticks = logTicks(y0, y1);
    ty = (v) => m.t + (H - m.t - m.b) * (1 - (Math.log10(Math.max(v, y0)) - Math.log10(y0)) / (Math.log10(y1) - Math.log10(y0)));
  } else {
    y0 = cfg.yMin ?? Math.min(0, ...ys); y1 = cfg.yMax ?? Math.max(...ys) * 1.1;
    if (y1 <= y0) y1 = y0 + 1;
    ticks = niceTicks(y0, y1, 4);
    y1 = Math.max(y1, ticks[ticks.length - 1]);
    ty = (v) => m.t + (H - m.t - m.b) * (1 - (v - y0) / (y1 - y0));
  }
  const tx = (v) => m.l + (W - m.l - m.r) * (v - x0) / (x1 - x0);
  if (cfg.band && cfg.band.from < x1) {
    const bx = tx(Math.max(cfg.band.from, x0)), bw = tx(Math.min(cfg.band.to, x1)) - bx;
    if (bw > 0) {
      svg.append(svgEl("rect", { x: bx, y: m.t, width: bw, height: H - m.t - m.b, class: "stage-band" }));
      svg.append(Object.assign(svgEl("text", { x: bx + 4, y: m.t + 10, class: "stage-label" }), { textContent: cfg.band.label }));
    }
  }
  for (const t of ticks) {
    const y = ty(t);
    svg.append(svgEl("line", { x1: m.l, x2: W - m.r, y1: y, y2: y, class: "gridline" }));
    svg.append(Object.assign(svgEl("text", { x: m.l - 6, y: y + 3, "text-anchor": "end", class: "tick" }), { textContent: cfg.yFmt(t) }));
  }
  svg.append(svgEl("line", { x1: m.l, x2: W - m.r, y1: H - m.b, y2: H - m.b, class: "axis" }));
  for (const t of niceTicks(x0, x1, 5)) {
    if (t < x0 || t > x1) continue;
    svg.append(Object.assign(svgEl("text", { x: tx(t), y: H - 6, "text-anchor": "middle", class: "tick" }), { textContent: fmtCompact(t) }));
  }
  const ends = [];
  for (const s of series) {
    const pts = s.points.filter((p) => p[1] !== null && isFinite(p[1]));
    if (!pts.length) continue;
    const d = pts.map((p, i) => `${i ? "L" : "M"}${tx(p[0]).toFixed(1)},${ty(p[1]).toFixed(1)}`).join("");
    svg.append(svgEl("path", { d, class: "series", stroke: cssVar(s.color) }));
    const last = pts[pts.length - 1];
    svg.append(svgEl("circle", { cx: tx(last[0]), cy: ty(last[1]), r: 4, fill: cssVar(s.color), class: "dot" }));
    ends.push({ y: ty(last[1]), x: tx(last[0]), text: `${s.short || s.name} ${cfg.yFmt(last[1], true)}` });
  }
  // direct end labels (skip a label that would collide with the previous one)
  ends.sort((a, b) => a.y - b.y);
  let lastY = -1e9;
  for (const e of ends) {
    if (e.y - lastY < 12) continue;
    svg.append(Object.assign(svgEl("text", { x: e.x + 8, y: e.y + 4, class: "endlabel" }), { textContent: e.text }));
    lastY = e.y;
  }
  // hover layer: crosshair + one tooltip listing every series
  const cross = svgEl("line", { y1: m.t, y2: H - m.b, class: "crosshair", visibility: "hidden" });
  svg.append(cross);
  const hit = svgEl("rect", { x: m.l, y: 0, width: W - m.l - m.r, height: H, fill: "transparent" });
  svg.append(hit);
  const move = (ev) => {
    const r = svg.getBoundingClientRect();
    const px = (ev.clientX - r.left) * (W / r.width);
    const xv = x0 + (px - m.l) / (W - m.l - m.r) * (x1 - x0);
    const rows = [];
    let snapX = null;
    for (const s of series) {
      let best = null;
      for (const p of s.points) if (p[1] !== null && (best === null || Math.abs(p[0] - xv) < Math.abs(best[0] - xv))) best = p;
      if (best) {
        rows.push({ name: s.name, value: cfg.yFmt(best[1], true), color: cssVar(s.color) });
        if (snapX === null || Math.abs(best[0] - xv) < Math.abs(snapX - xv)) snapX = best[0];
      }
    }
    if (snapX === null) return;
    cross.setAttribute("x1", tx(snapX)); cross.setAttribute("x2", tx(snapX)); cross.setAttribute("visibility", "visible");
    showTip(ev.clientX, ev.clientY, `iteration ${fmtNum(Math.round(snapX))}`, rows);
  };
  hit.addEventListener("pointermove", move);
  hit.addEventListener("pointerleave", () => { cross.setAttribute("visibility", "hidden"); hideTip(); });
  renderTable(table, cfg);
}

function renderTable(table, cfg) {
  table.hidden = !S.tableView;
  if (!S.tableView) return;
  const xsSet = new Set();
  for (const s of cfg.series) for (const p of s.points) xsSet.add(p[0]);
  const xs = [...xsSet].sort((a, b) => a - b).slice(-150);
  const t = el("table");
  const hr = el("tr", {}, el("th", { text: "Iteration" }));
  for (const s of cfg.series) hr.append(el("th", { class: "num", text: s.name }));
  t.append(el("thead", {}, hr));
  const tb = el("tbody");
  const maps = cfg.series.map((s) => new Map(s.points.map((p) => [p[0], p[1]])));
  for (const x of xs.reverse()) {
    const tr = el("tr", {}, el("td", { class: "num", text: fmtNum(Math.round(x)) }));
    maps.forEach((mp) => tr.append(el("td", { class: "num", text: mp.has(x) && mp.get(x) !== null ? cfg.yFmt(mp.get(x), true) : "" })));
    tb.append(tr);
  }
  t.append(tb);
  table.replaceChildren(t);
}

function renderCharts() {
  const rows = S.metrics, evals = S.evals;
  const cfg = S.run && S.run.total_iters ? S.run : null;
  const bc = S.presetCfg ? S.presetCfg.bc_iters : null;
  const total = cfg ? cfg.total_iters : null;
  const band = bc && total ? { from: bc, to: total, label: "DAgger" } : null;
  const pct = (v, precise) => v === null ? "–" : (v * 100).toFixed(precise ? 1 : 0) + "%";
  lineChart($("chart-success"), {
    series: [
      { name: "Goal read-out", short: "Goal", color: "--series-1", points: evals.filter((e) => e.success_seen_goal != null).map((e) => [e.iteration ?? e.train_iteration, e.success_seen_goal]) },
      { name: "End-to-end read-out", short: "E2E", color: "--series-2", points: evals.filter((e) => e.success_seen_chunk != null).map((e) => [e.iteration ?? e.train_iteration, e.success_seen_chunk]) },
      { name: "Learner on-policy (DAgger rollouts)", short: "On-policy", color: "--series-3", points: rows.filter((r) => r.learner_success != null && (r.stage === "dagger" || r.stage === "rounds")).map((r) => [r.iteration, r.learner_success]) },
      ...(S.run && S.run.rounds && S.run.rounds.length ? [{ name: "Round score (0.7 seen + 0.3 new looks)", short: "Round", color: "--series-4", points: S.run.rounds.map((r) => [r.iteration, r.score]) }] : []),
    ],
    yMin: 0, yMax: 1, yFmt: pct, x0: 0, x1: total || undefined, band, height: 190,
    empty: "The evaluator scores each new checkpoint on 24 fixed episodes with both read-outs…",
  });
  lineChart($("chart-loss"), {
    series: [
      { name: "Training loss", short: "Train", color: "--series-1", points: rows.map((r) => [r.iteration, r.loss]) },
      { name: "Validation loss", short: "Val", color: "--series-2", points: rows.filter((r) => r.val_loss != null).map((r) => [r.iteration, r.val_loss]) },
    ],
    log: true, yFmt: (v) => v >= 0.1 ? v.toFixed(2) : v >= 0.01 ? v.toFixed(3) : v.toFixed(4), x0: 0, x1: total || undefined, band, height: 170,
  });
  lineChart($("chart-act"), {
    series: [
      { name: "Training", short: "Train", color: "--series-1", points: rows.map((r) => [r.iteration, r.first_rad * 1000]) },
      { name: "Validation", short: "Val", color: "--series-2", points: rows.filter((r) => r.val_first_rad != null).map((r) => [r.iteration, r.val_first_rad * 1000]) },
    ],
    yMin: 0, yFmt: (v, p) => v.toFixed(p ? 2 : 0), x0: 0, x1: total || undefined, height: 150,
  });
  lineChart($("chart-aux"), {
    series: [
      { name: "Training (all targets)", short: "Train", color: "--series-1", points: rows.map((r) => [r.iteration, r.aux_m * 100]) },
      { name: "Validation (all targets)", short: "Val", color: "--series-2", points: rows.filter((r) => r.val_aux_m != null).map((r) => [r.iteration, r.val_aux_m * 100]) },
      ...(rows.some((r) => r.obj_m != null) ? [{ name: "Object to manipulate (training)", short: "Object", color: "--series-3", points: rows.filter((r) => r.obj_m != null).map((r) => [r.iteration, r.obj_m * 100]) }] : []),
    ],
    yMin: 0, yFmt: (v, p) => v.toFixed(p ? 2 : 1), x0: 0, x1: total || undefined, height: 150,
  });
}

async function refreshMetrics(force) {
  const run = S.run;
  if (!run || !run.run_id) return;
  if (S.metricsRun !== run.run_id || force) { S.metricsRun = run.run_id; S.metrics = []; S.evals = []; S.lastIter = 0; }
  try {
    const d = await api(`/api/metrics/${encodeURIComponent(run.run_id)}?after=${S.lastIter}`);
    if (d.rows.length) { S.metrics = S.metrics.concat(d.rows); S.lastIter = S.metrics[S.metrics.length - 1].iteration; }
    if (S.metrics.length > 1500) S.metrics = S.metrics.filter((_, i) => i % 2 === 0 || i === S.metrics.length - 1);
    S.evals = d.evals;
    renderCharts();
  } catch (e) { /* run may not have metrics yet */ }
}

// ------------------------------------------------------------------ pipeline card
function renderPipeline() {
  const run = S.run;
  const pill = $("run-pill");
  const stateNames = { running: "running", starting: "starting", done: "complete", failed: "failed", stopped: "stopped", interrupted: "interrupted", paused: "paused" };
  const dot = el("span", { class: "dot" });
  const st = run ? run.state : null;
  dot.style.background = st === "running" || st === "starting" ? "var(--accent)" : st === "done" ? "var(--good)" : st === "failed" ? "var(--critical)" : st === "paused" ? "var(--warning)" : "var(--axis)";
  pill.replaceChildren(dot, document.createTextNode(run ? `${run.run_id} · ${stateNames[st] || st}` : "no run yet"));

  const stepper = $("stepper");
  stepper.replaceChildren();
  const stages = (run && run.stages && run.stages.length) ? run.stages :
    ["Environment & model setup", "Expert demonstrations", "Behaviour cloning", "DAgger self-correction", "Final evaluation", "Export small model"].map((l) => ({ label: l, status: "pending", progress: 0 }));
  for (const s of stages) {
    const meter = el("div", { class: "meter" }, el("div", { class: "meter-fill" }));
    meter.firstChild.style.width = (s.progress * 100).toFixed(1) + "%";
    const stateText = s.status === "done" ? "done" : s.status === "active" ? `${(s.progress * 100).toFixed(0)}%` : "waiting";
    stepper.append(el("li", { class: `step ${s.status}` },
      el("div", { class: "name" }, el("span", { class: "icon", "aria-hidden": "true" }), document.createTextNode(s.label)),
      el("div", { class: "state", text: stateText }), meter));
  }
  const p = run ? run.progress || 0 : 0;
  $("overall-fill").style.width = (p * 100).toFixed(1) + "%";
  $("overall-pct").textContent = (p * 100).toFixed(1) + "%";
  const cont = run && run.continuous;
  const eta = run && st === "paused" ? "paused – press Continue to resume" :
    run && (st === "running") && run.eta_s != null ? (cont && run.stage === "rounds" ? `round ends in ${fmtDur(run.eta_s)}` : `ETA ${fmtDur(run.eta_s)}`) :
    run && st === "done" ? `finished in ${fmtDur(run.active_seconds)}` : "";
  $("overall-eta").textContent = eta;
  $("status-msg").textContent = run ? (run.message || "") : "Choose a preset and press Start training. The pipeline then runs on its own until the model is trained, evaluated and exported.";

  const latest = (run && run.latest) || {};
  const ev = run && run.eval;
  const data = (run && run.data) || {};
  const best = (run && run.best) || null;
  const rnd = (run && run.round) || null;
  const tiles = cont ? [
    ["Best round score", best ? fmtPct(best.score, 1) : "–", best ? `round ${best.round} · target ${fmtPct(run.target)}` : `target ${fmtPct(run.target)}`],
    ["Current round", rnd ? `${rnd.index}` : "–", rnd ? `${fmtPct(rnd.progress || 0)} · ${rnd.mode}` : ""],
    ["Quick check · goal / e2e", ev && ev.success_seen_goal != null ? `${fmtPct(ev.success_seen_goal)} / ${fmtPct(ev.success_seen_chunk)}` : "–", ev ? `${ev.episodes} fixed episodes @ it ${fmtCompact(ev.iteration)}` : "every new checkpoint"],
    ["Iteration", run ? fmtCompact(run.iteration || 0) : "–", latest.lr ? `lr ${latest.lr.toExponential(1)}` : ""],
    ["Training speed", latest.it_per_s ? `${latest.it_per_s.toFixed(1)} it/s` : "–", data.incoming_steps_per_s ? `${fmtCompact(data.incoming_steps_per_s)} new samples/s` : ""],
    ["Training time", run ? fmtDur(run.active_seconds) : "–", run && run.max_hours ? `limit ${run.max_hours} h${run.pauses ? ` · paused ${run.pauses}×` : ""}` : ""],
  ] : [
    ["Success · goal read-out", ev && ev.success_seen_goal != null ? fmtPct(ev.success_seen_goal) : "–", ev ? `checkpoint @ it ${fmtCompact(ev.iteration)}` : "evaluated every new checkpoint"],
    ["Success · end-to-end", ev && ev.success_seen_chunk != null ? fmtPct(ev.success_seen_chunk) : "–", ev ? `${ev.episodes} fixed episodes` : "joint chunks executed directly"],
    ["On-policy success", data.learner_success != null ? fmtPct(data.learner_success) : "–", "learner (goal read-out) during DAgger"],
    ["Iteration", run ? `${fmtCompact(run.iteration || 0)} / ${fmtCompact(run.total_iters || 0)}` : "–", latest.lr ? `lr ${latest.lr.toExponential(1)}` : ""],
    ["Training speed", latest.it_per_s ? `${latest.it_per_s.toFixed(1)} it/s` : "–", latest.samples_per_s ? `${fmtCompact(latest.samples_per_s)} samples/s` : ""],
    ["Elapsed", run ? fmtDur(run.active_seconds) : "–", run && run.resumed ? `resumed run${run.pauses ? ` · paused ${run.pauses}×` : ""}` : ""],
  ];
  $("kpis").replaceChildren(...tiles.map(([l, v, h]) => el("div", { class: "tile" }, el("div", { class: "label", text: l }), el("div", { class: "value", text: v }), el("div", { class: "hint", text: h }))));

  const busy = S.training;
  const finishing = run && (run.stage === "final_eval" || run.stage === "export");
  $("start-btn").disabled = busy;
  $("pause-btn").disabled = !busy;
  $("finish-btn").disabled = !busy || finishing;
  const canResume = run && ["interrupted", "stopped", "failed", "paused"].includes(st) && !busy;
  $("continue-btn").hidden = !canResume;
  $("continue-btn").textContent = st === "paused" ? `Continue ${run.run_id}` : `Resume ${run ? run.run_id : ""}`;
  renderRounds();
}

function renderRounds() {
  const run = S.run;
  const rounds = (run && run.rounds) || [];
  $("rounds-wrap").hidden = !(run && run.continuous);
  if (!run || !run.continuous) return;
  const best = run.best || {};
  const t = $("rounds-table");
  const head = el("tr", {}, ...["Round", "Iteration", "Score", "Seen", "New looks", "Goal read-out", "End-to-end", "Training time"].map((h, i) => el("th", { class: i ? "num" : "", text: h })));
  const body = el("tbody");
  for (const r of rounds.slice().reverse()) {
    const isBest = r.round === best.round;
    body.append(el("tr", { class: isBest ? "is-best" : "" },
      el("td", { text: `${r.round}${isBest ? "  ★ best" : ""}` }), el("td", { class: "num", text: fmtCompact(r.iteration) }),
      el("td", { class: "num" + (isBest ? " best" : ""), text: fmtPct(r.score, 1) }), el("td", { class: "num", text: fmtPct(r.seen) }),
      el("td", { class: "num", text: fmtPct(r.new_looks) }), el("td", { class: "num", text: fmtPct(r.goal) }),
      el("td", { class: "num", text: fmtPct(r.chunk) }), el("td", { class: "num", text: r.hours != null ? `${r.hours} h` : "–" })));
  }
  if (!rounds.length) body.append(el("tr", {}, el("td", { colspan: "8", class: "muted", text: "The first round is scored after ~15k training iterations." })));
  t.replaceChildren(el("thead", {}, head), body);
}

function renderPresets() {
  const sel = $("preset");
  if (sel.options.length) return;
  const desc = { smoke: "plumbing test (~2 min)", quick: "short run (~10 min)", standard: "fixed length (~1.5 h)", full: "fixed length (~3 h)", finetune: "fine-tune the exported model on all phrasings + objects (~20 min)", improve: "train until better (recommended; pause any time)", real_finetune: "fine-tune on recorded real-robot data" };
  for (const [k, v] of Object.entries(S.presets)) {
    const o = el("option", { value: k, text: `${k} – ${desc[k] || ""}` });
    if (k === "improve") o.selected = true;
    sel.append(o);
  }
  const upd = () => {
    const p = S.presets[sel.value];
    $("improve-opts").hidden = !(p && p.continuous);
    if (p && p.continuous) {
      $("target-pct").value = Math.round((p.target || 0.9) * 100);
      $("max-hours").value = p.max_hours || 12;
      $("preset-desc").textContent = `Keeps training in rounds of ${fmtNum(p.round_iters)} iterations, scoring every round on fixed scenes (realistic objects included). The best round is kept and replaces the model in models/ as soon as it is better. Stops at the target score, after ${p.patience} rounds without improvement or at the time limit – or press Finish now. Save & pause stores everything (model, optimiser, training data); Continue resumes from exactly that point. Starts from the deployed model when it is compatible.`;
      return;
    }
    $("preset-desc").textContent = p ? `${fmtNum(p.warmup_steps)} expert warm-up steps · ${fmtNum(p.bc_iters)} behaviour-cloning + ${fmtNum(p.dagger_iters)} DAgger iterations (batch ${p.batch}) · ${p.workers} simulation workers · ${p.buffer_gb} GB GPU replay buffer` : "";
  };
  sel.addEventListener("change", upd);
  upd();
}

// ------------------------------------------------------------------ resources / data / model
function meterRow(name, frac, valText, title) {
  const fill = el("div", { class: "meter-fill" });
  const f = Math.max(0, Math.min(1, frac || 0));
  fill.style.width = (f * 100).toFixed(1) + "%";
  if (f > 0.95) fill.classList.add("crit"); else if (f > 0.85) fill.classList.add("warn");
  const li = el("li", {}, el("span", { class: "mname", text: name }), el("div", { class: "meter" }, fill), el("span", { class: "mval", text: valText }));
  if (title) li.title = title;
  return li;
}
function renderResources() {
  const r = S.resources;
  if (!r) return;
  const rows = [];
  const g = r.gpu || {};
  if (g.available) {
    rows.push(meterRow("GPU memory", g.used_ours_gb / g.budget_gb, `${g.used_ours_gb.toFixed(2)} / ${g.budget_gb.toFixed(0)} GB`,
      `This app's processes on ${g.name}. Whole card: ${g.used_total_gb.toFixed(1)} of ${g.total_gb.toFixed(1)} GB.`));
    rows.push(meterRow("GPU utilisation", g.util / 100, `${g.util}% · ${g.temp_c}°C`, "Whole-GPU utilisation"));
  }
  const ram = r.ram || {};
  const lim = ram.limit_gb || ram.budget_gb;
  rows.push(meterRow("RAM", ram.used_gb / lim, `${ram.used_gb.toFixed(2)} / ${lim.toFixed(0)} GB`, ram.enforced ? "kernel-enforced limit (systemd MemoryMax)" : "budget (not enforced: app not started with so101.sh)"));
  const c = r.cpu || {};
  const quota = c.quota_pct || (c.allowed ? c.allowed.length * 100 : 400);
  const used = c.used_pct != null ? c.used_pct : Object.values(c.cores || {}).reduce((a, b) => a + b, 0);
  rows.push(meterRow("CPU", used / quota, `${(used / 100).toFixed(2)} / ${(quota / 100).toFixed(0)} cores`, c.quota_pct ? "kernel-enforced quota (systemd CPUQuota)" : "4-core budget"));
  $("meters").replaceChildren(...rows);
  const cores = $("cpu-cores");
  cores.replaceChildren(...Object.entries(c.cores || {}).map(([k, v]) => {
    const fill = el("div", { class: "meter-fill" }); fill.style.width = v + "%";
    return el("div", { class: "core" }, el("div", { text: `CPU ${k} · ${v.toFixed(0)}%` }), el("div", { class: "meter" }, fill));
  }));
  $("res-note").textContent = r.in_unit
    ? `Running inside systemd unit ${r.unit}: RAM ≤ 16 GB and CPU ≤ 4 cores are enforced by the kernel; CPU affinity ${JSON.stringify(c.affinity)}. GPU memory is capped in PyTorch and measured with NVML.`
    : "Development mode: limits are budgets only. Start with ./so101.sh start to have the kernel enforce them.";
}
function facts(dl, items) {
  dl.replaceChildren(...items.flatMap(([k, v]) => [el("dt", { text: k }), el("dd", { text: v })]));
}
function renderData() {
  const d = (S.run && S.run.data) || {};
  facts($("data-facts"), [
    ["Workers are producing", d.mode || "–"],
    ["GPU replay buffer", d.capacity ? `${fmtNum(d.buffer)} / ${fmtNum(d.capacity)} steps (${d.buffer_gb} GB)` : "–"],
    ["Incoming simulation steps", d.incoming_steps_per_s != null ? `${d.incoming_steps_per_s.toFixed(0)} /s` : "–"],
    ["Episodes simulated", fmtNum(d.episodes)],
    ["Steps simulated (3 cameras each)", fmtNum(d.steps_total)],
    ["Kinematic demo share (recent)", d.recent_kinematic_share != null ? fmtPct(d.recent_kinematic_share) : "–"],
    ["Scripted expert success (physics)", d.expert_success != null ? fmtPct(d.expert_success, 1) : "–"],
    ["Learner success, end-to-end read-out", d.learner_success_e2e != null ? fmtPct(d.learner_success_e2e) : "–"],
    ["DAgger expert share β", d.beta != null ? d.beta.toFixed(2) : "–"],
    ["Trainer waiting for fresh data", S.run && S.run.latest && S.run.latest.data_wait != null ? fmtPct(S.run.latest.data_wait) : "–"],
    ["Learner episodes (DAgger)", fmtNum(d.learner_episodes)],
    ["Workers alive", d.workers != null ? `${d.workers} (restarts ${d.restarts})` : "–"],
  ]);
}
async function renderModel() {
  const m = (S.run && S.run.model) || {};
  const ex = (S.run && S.run.export) || null;
  let card = null;
  try { card = await api("/api/model"); } catch (e) { /* none yet */ }
  const best = card && card.exists && card.meta.results ? card.meta.results.best_control : null;
  if (best && !S.ctrlDefaulted) {
    const r = document.querySelector(`input[name=ctrl][value=${best}]`);
    if (r) { r.checked = true; S.ctrlDefaulted = true; }
  }
  const params = m.params || (card && card.exists ? card.meta.params : null);
  const cfg = m.config || (card && card.exists ? card.meta.config : null);
  facts($("model-facts"), [
    ["Parameters", params ? fmtNum(params) : "–"],
    ["Size on disk (fp16 safetensors)", ex ? `${(ex.size_fp16_bytes / 1e6).toFixed(2)} MB` : card && card.exists ? `${(card.size_fp16 / 1e6).toFixed(2)} MB` : params ? `≈ ${(params * 2 / 1e6).toFixed(2)} MB` : "–"],
    ["Size (fp32)", params ? `${(params * 4 / 1e6).toFixed(2)} MB` : "–"],
    ["Vocabulary", m.vocab ? `${m.vocab} words` : cfg ? `${cfg.vocab_size} words` : "–"],
    ["Inputs", "global 128×96 + 2 wrist 64×64 RGB, 12 joints, text"],
    ["Output", cfg ? `${cfg.chunk} × 12 joint targets (1 s @ 10 Hz)` : "10 × 12 joint targets"],
    ["Text encoder", cfg ? `${cfg.text_layers}-layer transformer, d=${cfg.d_text}, 2 arm queries` : "–"],
    ["Vision", cfg ? `shared FiLM CNN ${cfg.widths.join("→")} + per-arm attention` : "–"],
    ["Exported file", card && card.exists ? "models/so101_tinyvla.safetensors" : "after training"],
  ]);
}

// ------------------------------------------------------------------ live view
function autoSource() {
  // until the user picks a tab: training frames while a run is going, otherwise the test scene
  if (S.sourcePinned) return;
  const want = (S.training && S.frames.train) || (!S.frames.test && S.frames.train) ? "train" : "test";
  if (want !== S.source && S.frames[want]) setSource(want, false);
}
function renderLive() {
  const fr = S.frames[S.source];
  const ov = $("sim-overlay");
  if (!fr) {
    ov.replaceChildren(el("span", { text: S.source === "train" ? "Live evaluation frames appear once the first checkpoint is published" : "Test scene loading…" }));
    return;
  }
  $("display-img").src = "data:image/jpeg;base64," + fr.display;
  $("strip-img").src = "data:image/jpeg;base64," + fr.strip;
  const m = fr.meta || {};
  const left = S.source === "train"
    ? `Training eval · episode ${m.episode || "?"}${m.episodes ? "/" + m.episodes : ""} · ${CTRL_NAMES[m.control] || ""} · checkpoint it ${fmtCompact(m.iteration)}`
    : `Test · ${CTRL_NAMES[m.controller] || "TinyVLA"} · step ${m.step || 0}/40`;
  const right = m.dist ? Object.entries(m.dist).map(([a, d]) => `${a} ${d} cm`).join(" · ") : `step ${m.step || 0}`;
  ov.replaceChildren(el("span", { text: left }), el("span", { text: right }));
  // instruction with per-word attention of each arm query
  const instr = $("instr");
  instr.replaceChildren();
  const words = m.words || [];
  const att = m.word_attn;
  if (!words.length && m.text) instr.append(el("span", { text: m.text }));
  words.forEach((w, i) => {
    const bars = el("span", { class: "bars" });
    if (att) {
      for (const [k, cls] of [[0, "l"], [1, "r"]]) {
        const v = Math.min(1, (att[k][i] || 0) * Math.max(3, words.length / 2));
        const b = el("i", { class: cls }); b.style.opacity = (0.15 + 0.85 * v).toFixed(2); b.style.width = "100%";
        bars.append(b);
      }
    }
    instr.append(el("span", { class: "word" }, el("span", { text: w }), bars));
  });
  // intent probabilities per arm
  const modes = $("modes");
  modes.replaceChildren();
  if (m.modes) {
    for (const [arm, probs] of Object.entries(m.modes)) {
      const sw = el("i", { class: `sw sw-${arm}` });
      const box = el("div", {}, el("div", { class: "mode-title" }, sw, document.createTextNode(`${arm} arm intent`)));
      ["reach", "home", "hold", "pick", "place", "push"].forEach((name, i) => {
        const fill = el("div", { class: "meter-fill" }); fill.style.width = (probs[i] * 100).toFixed(0) + "%";
        box.append(el("div", { class: "mode-row" }, el("span", { text: name }), el("div", { class: "meter" }, fill), el("span", { class: "num", text: (probs[i] * 100).toFixed(0) + "%" })));
      });
      modes.append(box);
    }
  }
  const hist = $("episode-hist");
  const items = S.source === "train" ? (m.history || []) : ((S.test && S.test.history) || []);
  const CTRL_TAG = { goal: "goal", chunk: "e2e", expert: "expert" };
  hist.replaceChildren(...items.slice(-10).reverse().map((h) => el("span", { class: "chip", title: `${h.text}${h.controller || h.control ? " · " + (CTRL_NAMES[h.controller || h.control] || "") : ""}` },
    el("span", { class: h.success ? "ok" : h.success === false ? "bad" : "", text: h.success ? "✓" : h.success === false ? "✗" : "·" }),
    (h.control || h.controller) ? el("span", { class: "tag", text: CTRL_TAG[h.control || h.controller] || "" }) : null,
    el("span", { text: h.text.length > 44 ? h.text.slice(0, 42) + "…" : h.text }))));
}
function setSource(src, pin = true) {
  if (pin) S.sourcePinned = true;
  S.source = src;
  $("src-train").classList.toggle("active", src === "train");
  $("src-test").classList.toggle("active", src === "test");
  renderLive();
}

// ------------------------------------------------------------------ test console
const CTRL_NAMES = { goal: "TinyVLA goal read-out", chunk: "TinyVLA end-to-end joints", expert: "scripted expert" };
const COLOR_HEX = { red: "#db1a17", green: "#1a9e2e", blue: "#1a4deb", yellow: "#f5d614", purple: "#8c2ec7", orange: "#ff7a05" };
function renderTest() {
  const t = S.test;
  if (!t) return;
  const sel = $("model-sel");
  const ids = S.models.map((m) => m.id).join("|");
  if (sel.dataset.ids !== ids) {
    sel.dataset.ids = ids;
    sel.replaceChildren(...(S.models.length ? S.models.map((m) => el("option", { value: m.id, text: m.label })) : [el("option", { value: "", text: "no model yet – train first" })]));
  }
  if (t.model_id && sel.value !== t.model_id) sel.value = t.model_id;
  const objs = $("objects");
  const key = JSON.stringify(t.objects);
  if (objs.dataset.key !== key) {
    objs.dataset.key = key;
    objs.replaceChildren(...t.objects.map((o) => {
      const sw = el("i", { class: o.shape }); sw.style.background = COLOR_HEX[o.color] || "#888";
      return el("span", { class: "obj", title: `x=${o.x} m, y=${o.y} m – click to insert`, onclick: () => insertText(`the ${o.color} ${o.shape}`) }, sw, document.createTextNode(`${o.color} ${o.shape}`));
    }));
    renderSuggestions(t.objects);
  }
  $("run-btn").disabled = !!t.busy || !t.ready;
  $("tstop-btn").disabled = !t.busy;
  if (t.busy && !S.lastTestBusy) setSource("test", false);
  S.lastTestBusy = !!t.busy;
  const res = $("result");
  res.classList.remove("muted");
  if (!t.ready) { res.textContent = t.error ? "Test session error: " + t.error.slice(-400) : "Loading the simulation…"; return; }
  if (!t.text) { res.textContent = "Run a command to see the result here."; res.classList.add("muted"); return; }
  const kids = [el("div", { class: "small muted", text: `“${t.text}”` })];
  if (t.notes && t.notes.length) kids.push(el("div", { class: "small muted", text: "Tokenizer: " + t.notes.join("; ") }));
  if (t.parsed) kids.push(el("div", { class: "small", text: "Referee reading: " + Object.entries(t.parsed).map(([a, g]) => `${a} → ${g.desc || g.mode}`).join(" · ") }));
  if (t.busy) kids.unshift(el("div", { class: "verdict", text: "Executing…" }));
  else if (t.result) {
    const r = t.result;
    if (r.success === true) kids.unshift(el("div", { class: "verdict ok" }, el("span", { text: "✓" }), document.createTextNode("Success")));
    else if (r.success === false) kids.unshift(el("div", { class: "verdict bad" }, el("span", { text: "✗" }), document.createTextNode("Not reached")));
    else kids.unshift(el("div", { class: "verdict", text: "Not scored" }));
    if (r.dist_cm) {
      const ul = el("ul");
      for (const [a, d] of Object.entries(r.dist_cm)) {
        const g = r.goals ? r.goals[a] : "";
        const ok = r.arm_ok ? r.arm_ok[a] : null;
        ul.append(el("li", { text: `${a} arm (${g}): ${g === "stay" ? "moved" : "final distance"} ${d} cm ${ok ? "✓" : "✗"}` }));
      }
      kids.push(ul);
      kids.push(el("div", { class: "small muted", text: "Success = every commanded arm within 3 cm of its target, idle arms moved < 3 cm." }));
    }
    if (r.message) kids.push(el("div", { class: "small", text: r.message }));
  }
  res.replaceChildren(...kids);
}
function insertText(s) {
  const inp = $("cmd");
  inp.value = inp.value ? inp.value.replace(/\s*$/, " ") + s : `move the left arm to ${s}`;
  inp.focus();
}
function renderSuggestions(objs) {
  const box = $("suggest");
  const named = objs.map((o) => `${o.color} ${o.shape}`);
  const leftObj = objs.filter((o) => o.y > 0.05).map((o) => `${o.color} ${o.shape}`);
  const rightObj = objs.filter((o) => o.y < -0.05).map((o) => `${o.color} ${o.shape}`);
  const s = [];
  const nm = (o) => `${o.color} ${o.shape}`;
  const pushable = objs.filter((o) => o.pushable ?? o.shape !== "ball");
  const base = objs.find((o) => o.base ?? o.shape === "cube");
  const top = base && objs.find((o) => (o.stackable ?? o.shape !== "ball") && o !== base);
  if (leftObj[0]) s.push(`pick up the ${leftObj[0]}`);
  if (rightObj[0]) s.push(`put the ${rightObj[0]} in the far right corner`);
  if (pushable[0]) s.push(`push the ${nm(pushable[0])} to the left`);
  if (base && top) s.push(`stack the ${nm(top)} on the ${nm(base)}`);
  if (leftObj[0]) s.push(`hand the ${leftObj[0]} to the right arm`);
  if (leftObj[1] && rightObj[1]) s.push(`left arm grab the ${leftObj[1]} and right arm grab the ${rightObj[1]}`);
  if (leftObj[0]) s.push(`move the left arm to the ${leftObj[0]}`);
  if (named[2]) s.push(`go to the ${named[2]}`);
  s.push("both arms go home");
  box.replaceChildren(el("span", { class: "small muted", text: "Try:" }), ...s.map((t) => el("button", { onclick: () => { $("cmd").value = t; runCommand(); }, text: t })));
}
async function runCommand() {
  const text = $("cmd").value.trim();
  if (!text) return;
  const controller = document.querySelector("input[name=ctrl]:checked").value;
  try { await api("/api/test/command", { text, controller }); setSource("test", false); }
  catch (e) { $("result").textContent = e.message; }
}

// ------------------------------------------------------------------ final results
function hbar(label, v, ci, n) {
  const bar = el("div", { class: "bar" }); bar.style.width = (v * 100).toFixed(1) + "%";
  const track = el("div", { class: "track" }, bar);
  if (ci) { const c = el("div", { class: "ci" }); c.style.left = (ci[0] * 100) + "%"; c.style.width = ((ci[1] - ci[0]) * 100) + "%"; track.append(c); }
  const row = el("div", { class: "hbar" }, el("span", { text: label }), track, el("span", { class: "val", text: fmtPct(v, 1) }));
  row.title = `${label}: ${fmtPct(v, 1)} of ${n} episodes` + (ci ? ` (95% CI ${fmtPct(ci[0], 1)}–${fmtPct(ci[1], 1)})` : "");
  return row;
}
const SUITE_NAMES = { seen: "Seen instructions", unseen_phrasing: "Unseen phrasing", unseen_objects: "Unseen colour+shape", new_looks: "New looks (lighting, colours, camera)" };
const GROUP_NAMES = { obj_arm: "Named arm → object", obj_auto: "Nearest arm → object", rel: "Named arm → relation", rel_auto: "Nearest arm → relation", loc: "Named arm → table spot", loc_auto: "Nearest arm → table spot", home_arm: "One arm home", home_both: "Both arms home", dual: "Two arms, two goals" };
function renderFinal() {
  const f = S.run && S.run.final;
  const box = $("final");
  if (!f || !f.by_control || !Object.keys(f.by_control).length) return;
  const best = f.best_control || "goal";
  const allData = !!f.trained_on_all;
  const sel = S.run.selected;
  const selText = sel && sel.iteration != null ? ` · evaluated checkpoint: iteration ${fmtNum(sel.iteration)}${sel.version !== sel.final_version ? " (best on the fixed scenes)" : " (final weights)"}` : "";
  $("final-note").textContent = (f.partial ? `in progress · ${f.episodes} episodes so far` : `${f.episodes} episodes (both read-outs on identical scenes) · whiskers = 95% confidence interval`) + selText;
  const seen = f.by_control[best] && f.by_control[best].seen;
  const hero = el("div", { class: "hero" }, el("div", { class: "label", text: "Success on seen instructions" }), el("div", { class: "value", text: seen ? fmtPct(seen.success, 1) : "–" }),
    el("div", { class: "small muted", text: seen ? `${CTRL_NAMES[best]} · ${seen.n} episodes in fresh random scenes` : "" }));
  const suites = el("div", {}, el("div", { class: "small muted", text: "By test suite and read-out" }));
  const lg = el("div", { class: "chart-legend" });
  for (const [c, v] of [["goal", "--series-1"], ["chunk", "--series-2"]]) {
    if (!f.by_control[c]) continue;
    const lk = el("span", { class: "lk" }); lk.style.background = cssVar(v); lk.style.height = "8px";
    lg.append(el("span", {}, lk, document.createTextNode(CTRL_NAMES[c])));
  }
  suites.append(lg);
  for (const s of ["seen", "unseen_phrasing", "unseen_objects", "new_looks"]) {
    for (const [c, v] of [["goal", "--series-1"], ["chunk", "--series-2"]]) {
      const r = f.by_control[c] && f.by_control[c][s];
      if (!r) continue;
      const label = allData && s !== "seen" ? (SUITE_NAMES[s] || s).replace("Unseen", "Extra") + "*" : (SUITE_NAMES[s] || s);
      const row = hbar(c === "goal" ? label : "", r.success, r.ci95, r.n);
      row.querySelector(".bar").style.background = cssVar(v);
      row.title = `${SUITE_NAMES[s]} · ${CTRL_NAMES[c]}: ${fmtPct(r.success, 1)} of ${r.n} episodes (95% CI ${fmtPct(r.ci95[0], 1)}–${fmtPct(r.ci95[1], 1)}), median final distance ${r.median_dist_cm != null ? r.median_dist_cm.toFixed(1) + " cm" : "–"}`;
      suites.append(row);
    }
  }
  const g = (f.groups && f.groups[best]) || {};
  const groups = el("div", {}, el("div", { class: "small muted", text: `By instruction type · seen suite · ${CTRL_NAMES[best]}` }),
    ...Object.entries(g).sort((a, b) => b[1].success - a[1].success).map(([k, v]) => hbar(GROUP_NAMES[k] || k, v.success, null, v.n)));
  if (allData) suites.append(el("div", { class: "small muted", text: "* this model was fine-tuned on every phrasing and object, so these sets are no longer unseen; generalisation to truly unseen language/objects is measured by the research run it was initialised from." }));
  box.replaceChildren(hero, suites, groups);
  if (f.failures && f.failures.length && !f.partial) {
    const t = el("table", {}, el("thead", {}, el("tr", {}, el("th", { text: "Failed instruction (sample)" }), el("th", { text: "Suite" }), el("th", { class: "num", text: "Final distance (cm)" }))));
    const tb = el("tbody");
    for (const x of f.failures.slice(0, 10)) tb.append(el("tr", {}, el("td", { text: x.text }), el("td", { text: SUITE_NAMES[x.suite] || x.suite }), el("td", { class: "num", text: Object.entries(x.dist).map(([a, d]) => `${a} ${d}`).join(" · ") })));
    t.append(tb);
    box.append(el("div", { style: "grid-column: 1 / -1" }, t));
  }
}

// ------------------------------------------------------------------ language examples / runs / log
async function loadExamples() {
  try {
    const d = await api("/api/examples?n=18");
    const tr = Object.values(d.templates_train).reduce((a, b) => a + b, 0), ho = Object.values(d.templates_heldout).reduce((a, b) => a + b, 0);
    $("lang-summary").textContent = `${d.vocab_size} words · ${tr} training sentence templates + ${ho} held-out templates · held-out targets: ${d.heldout_objects.join(", ").replaceAll("_", " ")} · ${Object.keys(d.colors).length} colours × ${Object.keys(d.shapes).length} shapes, ${Object.keys(d.relations).length} spatial relations, ${Object.keys(d.locations).length} table locations`;
    $("examples").replaceChildren(...d.examples.map((e) => el("div", { class: "ex" },
      el("div", {}, el("span", { class: "tag", text: e.heldout ? "held-out form" : (GROUP_NAMES[e.group] || e.group) }), document.createTextNode(e.text)),
      el("div", { class: "meaning", text: "→ " + e.meaning }))));
  } catch (e) { $("examples").textContent = e.message; }
}
function renderRuns() {
  const tb = $("runs-body");
  tb.replaceChildren(...S.runs.slice(0, 12).map((r) => {
    const td = el("td");
    if (["interrupted", "stopped", "failed", "paused"].includes(r.state) && !S.training)
      td.append(el("button", { text: r.state === "paused" ? "Continue" : "Resume", onclick: () => api("/api/train/resume", { run_id: r.id }).catch((e) => alert(e.message)) }));
    const succ = r.success != null ? fmtPct(r.success, 1) : r.best_score != null ? `${fmtPct(r.best_score, 1)} (best round)` : "–";
    return el("tr", {}, el("td", { class: "mono", text: r.id }), el("td", { text: r.preset || "" }), el("td", { text: r.state || "" }),
      el("td", { class: "num", text: fmtPct(r.progress) }), el("td", { class: "num", text: succ }), td);
  }));
}
async function refreshLog() {
  if (!S.run || !S.run.run_id) return;
  try {
    const d = await api(`/api/log/${encodeURIComponent(S.run.run_id)}?lines=120`);
    const pre = $("log");
    const atBottom = pre.scrollTop + pre.clientHeight >= pre.scrollHeight - 20;
    pre.textContent = d.lines.join("\n");
    if (atBottom) pre.scrollTop = pre.scrollHeight;
  } catch (e) { /* ignore */ }
}

// ------------------------------------------------------------------ status handling
function onStatus(d) {
  const prevRun = S.run && S.run.run_id;
  S.run = d.run; S.runs = d.runs || []; S.training = d.training; S.resources = d.resources; S.test = d.test; S.models = d.models || [];
  if (d.presets) S.presets = d.presets;
  if (S.run && S.run.run_id !== prevRun) {
    api(`/api/run/${encodeURIComponent(S.run.run_id)}`).then((r) => { S.presetCfg = r.config; renderCharts(); }).catch(() => {});
    refreshMetrics(true);
    refreshLog();
  }
  renderPresets(); renderPipeline(); renderResources(); renderData(); renderTest(); renderRuns(); renderFinal();
  $("viewer-btn").textContent = d.viewer ? "MuJoCo viewer open" : "Open MuJoCo viewer";
}

function connect() {
  const ws = new WebSocket(`${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/ws`);
  ws.onmessage = (ev) => {
    const d = JSON.parse(ev.data);
    if (d.type === "status") onStatus(d);
    else if (d.type === "frame") {
      S.frames[d.source] = d;
      autoSource();
      if (d.source === S.source) renderLive();
    }
  };
  ws.onclose = () => setTimeout(connect, 1500);
  setInterval(() => { if (ws.readyState === 1) ws.send("ping"); }, 20000);
}

// ------------------------------------------------------------------ wiring
function init() {
  $("start-btn").addEventListener("click", async () => {
    const preset = $("preset").value;
    const p = S.presets[preset] || {};
    const body = { preset };
    let what = "It runs on its own until the model is trained, evaluated and exported.";
    if (p.continuous) {
      body.target = Math.min(1, Math.max(0.1, Number($("target-pct").value) / 100));
      body.max_hours = Math.max(0.5, Number($("max-hours").value));
      what = `It keeps training until a round scores ${Math.round(body.target * 100)}% or after ${body.max_hours} h of training. You can Save & pause and Continue at any time.`;
    }
    if (!confirm(`Start a new "${preset}" training run? ${what}`)) return;
    try { await api("/api/train/start", body); S.sourcePinned = false; setSource("train", false); } catch (e) { alert(e.message); }
  });
  $("pause-btn").addEventListener("click", async () => {
    if (!confirm("Save and pause training?\n\nThe current model is saved (you can try it in the test console), together with the optimiser state and all training data, so Continue resumes from exactly this point. Saving takes about half a minute.")) return;
    try { await api("/api/train/pause", {}); $("status-msg").textContent = "saving and pausing…"; } catch (e) { alert(e.message); }
  });
  $("continue-btn").addEventListener("click", async () => {
    try { await api("/api/train/resume", { run_id: S.run.run_id }); } catch (e) { alert(e.message); }
  });
  $("finish-btn").addEventListener("click", async () => {
    if (!confirm("Finish now? Training stops, the best weights get the full final evaluation and are exported (and promoted to models/ if better).")) return;
    try { await api("/api/train/finish", {}); } catch (e) { alert(e.message); }
  });
  $("src-train").addEventListener("click", () => setSource("train", true));
  $("src-test").addEventListener("click", () => setSource("test", true));
  $("run-btn").addEventListener("click", runCommand);
  $("cmd").addEventListener("keydown", (e) => { if (e.key === "Enter") runCommand(); });
  $("tstop-btn").addEventListener("click", () => api("/api/test/stop", {}));
  $("scene-btn").addEventListener("click", () => { api("/api/test/scene", { n: 3 + Math.floor(Math.random() * 4) }); setSource("test", false); });
  $("home-btn").addEventListener("click", () => { api("/api/test/home", {}); setSource("test", false); });
  $("model-sel").addEventListener("change", (e) => { if (e.target.value) api("/api/test/load", { model_id: e.target.value }); });
  $("viewer-btn").addEventListener("click", () => api("/api/viewer/open", {}).catch((e) => alert(e.message)));
  $("ex-btn").addEventListener("click", loadExamples);
  $("table-btn").addEventListener("click", (e) => { S.tableView = !S.tableView; e.target.setAttribute("aria-pressed", S.tableView); renderCharts(); });
  $("theme-btn").addEventListener("click", () => {
    const cur = document.documentElement.dataset.theme;
    const next = cur === "dark" ? "light" : cur === "light" ? "" : "dark";
    if (next) document.documentElement.dataset.theme = next; else delete document.documentElement.dataset.theme;
    localStorage.setItem("so101-theme", next);
    renderCharts();
  });
  const urlTheme = new URLSearchParams(location.search).get("theme");
  const saved = urlTheme || localStorage.getItem("so101-theme");
  if (saved) document.documentElement.dataset.theme = saved;
  window.addEventListener("resize", () => renderCharts());
  api("/api/overview").then(onStatus).catch(() => {});
  loadExamples();
  renderModel();
  connect();
  setInterval(() => refreshMetrics(false), 4000);
  setInterval(refreshLog, 4000);
  setInterval(renderModel, 15000);
}
init();


// ------------------------------------------------------------------ real robot panel
const REAL = { cal: null, points: [] };
async function realPost(action, body = {}) {
  try { await api(`/api/real/${action}`, body); } catch (e) { $("real-log").textContent = e.message + "\n" + $("real-log").textContent; }
}
async function realPoll() {
  try {
    const r = await (await fetch("/api/real/status")).json();
    const st = $("real-state");
    if (r.mode === "off") st.textContent = "Not connected." + (r.busy ? ` (${r.busy}…)` : "");
    else {
      const tmax = r.temps && r.temps.length ? Math.max(...r.temps) : null;
      st.textContent = `${r.mode === "mock" ? "Simulated hardware" : "Physical robot"} · ${r.stopped ? "STOPPED" : "ready"}` +
        (r.busy ? ` · ${r.busy.replace("_", " ")}…` : "") + (tmax != null ? ` · servo temp max ${tmax.toFixed(0)} °C` : "") +
        (r.tcp ? ` · left gripper (${r.tcp.left.map((v) => (v * 100).toFixed(0)).join(", ")}) cm, right (${r.tcp.right.map((v) => (v * 100).toFixed(0)).join(", ")}) cm` : "");
      $("real-img").src = "/api/real/frame?t=" + Date.now();
    }
    const lines = (r.log || []).concat((r.events || []).map((e) => "safety: " + e));
    $("real-log").textContent = lines.slice().reverse().join("\n") + (r.error ? "\n" + r.error : "");
  } catch (e) { /* server restarting */ }
}
function realCalStep() {
  const hint = $("real-cal-hint");
  if (!REAL.cal) { hint.textContent = ""; return; }
  const i = REAL.cal.clicks.length;
  if (i < REAL.points.length) hint.textContent = `Calibration ${i + 1}/${REAL.points.length}: click the ${REAL.points[i]}.`;
}
$("real-img").addEventListener("click", (ev) => {
  if (!REAL.cal) return;
  const img = $("real-img"), r = img.getBoundingClientRect();
  const u = (ev.clientX - r.left) * img.naturalWidth / r.width, v = (ev.clientY - r.top) * img.naturalHeight / r.height;
  REAL.cal.clicks.push([u, v]);
  const dot = el("i"); dot.style.left = (100 * (ev.clientX - r.left) / r.width) + "%"; dot.style.top = (100 * (ev.clientY - r.top) / r.height) + "%";
  $("real-clicks").append(dot);
  if (REAL.cal.clicks.length >= REAL.points.length) {
    realPost("calibrate_camera", { clicks: REAL.cal.clicks, width: img.naturalWidth, height: img.naturalHeight });
    REAL.cal = null; $("real-cal-hint").textContent = "Fitting the camera…"; setTimeout(() => $("real-clicks").replaceChildren(), 3000);
  } else realCalStep();
});
$("real-connect").onclick = () => realPost("connect", { mode: $("real-mode").value });
$("real-disconnect").onclick = () => realPost("disconnect");
$("real-estop").onclick = () => realPost("estop");
$("real-release").onclick = () => realPost("release");
$("real-stop").onclick = () => realPost("stop");
$("real-run").onclick = () => realPost("command", { text: $("real-cmd").value, watching: $("real-watch").checked });
$("real-train").onclick = () => realPost("self_train", { episodes: +$("real-eps").value, beta: +$("real-beta").value });
$("real-cal").onclick = async () => {
  REAL.points = (await (await fetch("/api/real/points")).json()).points;
  REAL.cal = { clicks: [] }; $("real-clicks").replaceChildren(); realCalStep();
};
setInterval(realPoll, 1000);
realPoll();

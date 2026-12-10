#!/usr/bin/env node
// Renders the three Inference Lab Morphy cards (Mission Control, Compute Monitor,
// Research Dashboard) from repo JSON/markdown. Read-only on the repo; writes one HTML file.
// Usage: node render_cards.mjs --card mission|compute|research [--out file.html]
// As a Morphy card generator the output path comes from MORPHY_CARD_FILE.
// Rules (handoff/DASHBOARDS.md): no invented values; every value shows its source and age.
import fs from "node:fs";
import path from "node:path";
import os from "node:os";
import { execFileSync } from "node:child_process";
import { fileURLToPath } from "node:url";

const REPO = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../..");
const MORPHY = path.join(os.homedir(), ".config/Morphy/.morph");
const args = Object.fromEntries(process.argv.slice(2).reduce((a, v, i, l) => (v.startsWith("--") ? [...a, [v.slice(2), l[i + 1]]] : a), []));
const CARD = args.card;
const OUT = process.env.MORPHY_CARD_FILE || args.out;
const NOW = new Date().toISOString();

// ---------- helpers ----------
const esc = (s) => String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
const git = (...a) => { try { return execFileSync("git", ["-C", REPO, ...a], { encoding: "utf8", stdio: ["ignore", "pipe", "ignore"] }).trim(); } catch { return ""; } };
function readJSON(p) {
  try { const st = fs.statSync(p); return { data: JSON.parse(fs.readFileSync(p, "utf8")), mtime: st.mtime.toISOString(), path: p }; }
  catch (e) { return fs.existsSync(p) ? { error: "bad JSON", path: p } : null; }
}
const rel = (p) => { for (const w of WT) if (p.startsWith(w.path + "/")) return (w.main ? "" : `[${w.branch}] `) + p.slice(w.path.length + 1); return p; };

// every worktree of this repo; data from non-main worktrees is "unreviewed"
const WT = (() => {
  const out = []; let cur = null;
  for (const line of git("worktree", "list", "--porcelain").split("\n")) {
    if (line.startsWith("worktree ")) { cur = { path: line.slice(9), branch: "(detached)" }; out.push(cur); }
    else if (line.startsWith("branch ") && cur) cur.branch = line.slice(7).replace("refs/heads/", "");
  }
  if (!out.length) out.push({ path: REPO, branch: "main" });
  out.forEach((w) => (w.main = w.branch === "main"));
  return out;
})();
const MAIN = WT.find((w) => w.main) || WT[0];

// same relative file across worktrees; a worker copy identical to main counts as reviewed
function acrossWorktrees(relPath) {
  const mainTxt = (() => { try { return fs.readFileSync(path.join(MAIN.path, relPath), "utf8"); } catch { return null; } })();
  const res = [];
  for (const w of WT) {
    const p = path.join(w.path, relPath);
    const r = readJSON(p); if (!r) continue;
    if (!w.main && mainTxt !== null && fs.readFileSync(p, "utf8") === mainTxt) continue;
    res.push({ ...r, branch: w.branch, reviewed: w.main });
  }
  return res;
}
const isoOf = (v) => { if (v && typeof v === "object") v = v.at; if (v == null || v === "") return null; const d = new Date(typeof v === "string" && /^\d+$/.test(v) ? +v : v); return isNaN(d) ? null : d.toISOString(); };
const tsOf = (r) => r?.data?.updated || r?.mtime || null;
const newest = (list) => list.sort((a, b) => String(tsOf(b)).localeCompare(String(tsOf(a))))[0] || null;
function walk(dir, test, acc = [], depth = 0) {
  if (depth > 7 || !fs.existsSync(dir)) return acc;
  for (const e of fs.readdirSync(dir, { withFileTypes: true })) {
    const p = path.join(dir, e.name);
    if (e.isDirectory()) walk(p, test, acc, depth + 1); else if (test(p)) acc.push(p);
  }
  return acc;
}

// ---------- shared HTML ----------
const age = (ts, limitS = 0, label = "") => ts ? `<span class="age" data-ts="${esc(ts)}" data-limit="${limitS}" title="${esc(ts)}">${esc(label)}${esc(ts.slice(0, 16).replace("T", " "))}Z</span>` : `<span class="badge nodata">NO DATA</span>`;
const badge = (txt, cls) => `<span class="badge ${cls}">${esc(txt)}</span>`;
const src = (p) => `<div class="src">source: ${esc(p)}</div>`;
const STATUS_CLS = { DONE: "ok", ACCEPTED: "ok", IN_PROGRESS: "live", READY: "", REVIEW: "live", BLOCKED: "bad", REJECTED: "bad" };

function page(title, pill, body, facts) {
  return `<!doctype html><html><head><meta charset="utf-8"><title>${esc(title)}</title>
<script type="application/json" id="morphy-facts">${JSON.stringify({ updated: NOW, facts }).replace(/</g, "\\u003c")}</script>
<style>
:root {
  color-scheme: light dark;
  --bg-0: var(--morph-bg, #1c1d20);   --bg-1: var(--morph-bg-2, #161719);
  --ink-rgb: var(--morph-ink-rgb, 243 243 241);
  --accent-rgb: var(--morph-accent-rgb, 195 202 255);
  --panel: rgb(var(--ink-rgb) / .045);
  --ring: rgb(var(--ink-rgb) / .09);
  --ink: var(--morph-ink, #f3f3f1);   --ink-2: var(--morph-ink-2, #a4a6aa);   --ink-3: var(--morph-ink-3, #8b8e94);
  --accent: var(--morph-accent, #c3caff);
  --accent-fill: var(--morph-accent-fill, #3446f0);
  --accent-mid: var(--morph-accent-mid, #7d89f7);
  --series-2: var(--morph-series-2, #c3caff);
  --on-accent: var(--morph-on-accent, #f3f3f1);
  --danger: var(--morph-danger, #e5645f);
  --radius: 22px;
}
* { box-sizing: border-box; margin: 0; }
body { font-family: system-ui, -apple-system, "Segoe UI", sans-serif; color: var(--ink);
  background: radial-gradient(900px 420px at 15% -10%, rgb(var(--accent-rgb) / .05), transparent 60%), linear-gradient(160deg, var(--bg-0), var(--bg-1));
  padding: 22px 22px 26px; -webkit-font-smoothing: antialiased; overflow-x: hidden; font-size: 13px; }
header { display: flex; align-items: center; gap: 12px; margin-bottom: 16px; }
h1 { font-size: 24px; font-weight: 700; letter-spacing: -0.02em; }
.pill { margin-left: auto; background: rgb(var(--ink-rgb) / .07); border: 1px solid var(--ring); border-radius: 999px; padding: 6px 14px; font-size: 12px; font-weight: 600; color: var(--ink-2); display: flex; gap: 10px; align-items: center; }
.pill button { font: inherit; color: var(--ink-2); background: rgb(var(--ink-rgb) / .06); border: 1px solid var(--ring); border-radius: 999px; padding: 3px 10px; cursor: pointer; transition: filter .12s; }
.pill button:hover { color: var(--ink); background: rgb(var(--ink-rgb) / .12); }
.panel { background: var(--panel); border: 1px solid var(--ring); border-radius: var(--radius); padding: 16px 20px 18px; margin-bottom: 12px; }
.panel h2 { font-size: 16px; font-weight: 700; margin-bottom: 10px; display: flex; align-items: baseline; gap: 8px; }
.panel h2 .num { margin-left: auto; font-size: 26px; font-weight: 800; }
table { width: 100%; border-collapse: collapse; }
th { text-align: left; font-size: 11px; font-weight: 600; color: var(--ink-3); padding: 4px 6px; text-transform: uppercase; letter-spacing: .04em; }
td { padding: 6px 6px; border-top: 1px solid rgb(var(--ink-rgb) / .08); vertical-align: top; }
td.n { text-align: right; font-variant-numeric: tabular-nums; font-weight: 700; }
.dim { color: var(--ink-2); } .dim3 { color: var(--ink-3); }
.src { font-size: 11px; color: var(--ink-3); margin-top: 8px; word-break: break-all; }
.badge { display: inline-block; font-size: 10.5px; font-weight: 700; letter-spacing: .04em; padding: 2px 8px; border-radius: 999px; border: 1px solid var(--ring); color: var(--ink-2); background: rgb(var(--ink-rgb) / .05); white-space: nowrap; }
.badge.live, .badge.ok { color: var(--on-accent); background: var(--accent-fill); border-color: transparent; }
.badge.ok { background: var(--accent-mid); }
.badge.bad { color: var(--danger); border-color: var(--danger); }
.badge.stale { color: var(--ink); border-style: dashed; }
.badge.nodata { color: var(--ink-3); }
.age.stale { color: var(--ink); } .age.stale::after { content: " · STALE"; font-weight: 700; }
.bar { display: flex; height: 10px; gap: 2px; border-radius: 4px; overflow: hidden; background: rgb(var(--ink-rgb) / .06); margin-top: 6px; }
.bar > i { display: block; background: var(--accent-fill); }
.grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 10px; }
.stat b { display: block; font-size: 22px; font-weight: 800; letter-spacing: -0.02em; }
.stat span { font-size: 11px; color: var(--ink-3); }
.empty { color: var(--ink-3); font-style: italic; padding: 6px 0; }
#status { font-size: 12px; color: var(--ink-2); }
</style></head><body>
<header><h1>${esc(title)}</h1><div class="pill"><span>generated ${age(NOW)}</span><span id="status"></span><button id="rf" title="Re-read the repo files">⟳</button></div></header>
${body}
<script>
try {
  const fmt = (s) => s < 90 ? Math.round(s) + "s" : s < 5400 ? Math.round(s / 60) + "m" : s < 172800 ? Math.round(s / 3600) + "h" : Math.round(s / 86400) + "d";
  const tick = () => document.querySelectorAll(".age").forEach((el) => {
    const t = Date.parse(el.dataset.ts); if (isNaN(t)) return;
    const s = (Date.now() - t) / 1000, lim = +el.dataset.limit || 0;
    el.textContent = (el.dataset.prefix || "") + fmt(Math.max(0, s)) + " ago";
    el.classList.toggle("stale", lim > 0 && s > lim);
  });
  tick(); setInterval(tick, 30000);
  const st = document.getElementById("status");
  document.getElementById("rf").onclick = () => {
    const id = "r" + Date.now(); let acked = false; st.textContent = "refreshing…";
    addEventListener("message", (e) => { const m = e.data || {}; if (m.requestId !== id) return;
      if (m.type === "morph.refresh.ack") acked = true;
      if (m.type === "morph.refresh.result") st.textContent = m.ok ? "" : ("refresh failed: " + (m.error || "?")); });
    parent.postMessage({ type: "morph.refresh", requestId: id }, "*");
    setTimeout(() => { if (!acked) parent.postMessage({ type: "morph.send", text: "Refresh the ${esc(title)} card" }, "*"); }, 2500);
  };
} catch (e) {}
</script></body></html>`;
}

// ---------- Card 1: Mission Control ----------
function parseTables(md) {
  const tables = []; let cur = null;
  for (const line of md.split("\n")) {
    if (/^\s*\|/.test(line)) {
      const cells = line.trim().replace(/^\||\|$/g, "").split("|").map((c) => c.trim().replace(/\*\*|`/g, ""));
      if (cells.every((c) => /^:?-+:?$/.test(c))) continue;
      if (!cur) { cur = { head: cells, rows: [] }; tables.push(cur); } else cur.rows.push(cells);
    } else cur = null;
  }
  return tables.map((t) => t.rows.map((r) => Object.fromEntries(t.head.map((h, i) => [h, r[i] ?? ""]))));
}
const statusWord = (s) => (String(s).match(/\b(READY|IN_PROGRESS|BLOCKED|REVIEW|ACCEPTED|REJECTED|DONE)\b/) || [, ""])[1] || "—";

function mission() {
  const roadmapPath = path.join(MAIN.path, "handoff/ROADMAP.md");
  const roadmapMtime = fs.existsSync(roadmapPath) ? git("log", "-1", "--format=%cI", "--", "handoff/ROADMAP.md") || fs.statSync(roadmapPath).mtime.toISOString() : null;
  const tables = fs.existsSync(roadmapPath) ? parseTables(fs.readFileSync(roadmapPath, "utf8")) : [];
  const milestones = tables.find((t) => t[0] && "Milestone" in t[0]) || [];
  const tasks = tables.find((t) => t[0] && "Task" in t[0]) || [];
  const agentsF = readJSON(path.join(MAIN.path, "orchestration/agents.json"));
  const live = readJSON(path.join(MORPHY, "chats-live.json"));
  const chats = live?.data?.chats || {};
  const facts = [];

  // agents
  const agentRows = (agentsF?.data?.agents || []).map((a) => {
    const c = a.chat_id ? chats[a.chat_id] : null;
    const state = !a.chat_id ? badge("NOT CREATED", "nodata") : !c ? badge("UNKNOWN CHAT", "bad")
      : c.running ? badge("RUNNING", "live") : c.waiting ? badge("WAITING (plan slot)", "stale") : c.open === false && c.asleep ? badge("CLOSED", "bad") : c.asleep ? badge("ASLEEP", "") : badge("IDLE", "");
    const stF = a.role !== "orchestrator" ? newest(acrossWorktrees(`orchestration/status/${a.role}.json`)) : null;
    const st = stF?.data;
    facts.push({ label: `${a.name} task`, value: st?.task || a.task || "none" });
    return `<tr><td><b>${esc(a.name)}</b><div class="dim3">${esc(a.provider || "provider: pending")} · ${esc(a.branch || "")}</div></td>
      <td>${state}${isoOf(c?.lastDone) ? `<div class="dim3">last done ${age(isoOf(c.lastDone))}</div>` : ""}</td>
      <td><b>${esc(st?.task || a.task || "—")}</b>${st ? ` ${badge(String(st.state || "").toUpperCase(), st.state === "blocked" ? "bad" : st.state === "working" ? "live" : "")}` : ""}
      <div class="dim">${esc(st?.summary || a.note || "")}</div>${st ? `<div class="dim3">${age(st.updated || stF.mtime, 6 * 3600)}${stF.reviewed ? "" : " · " + badge("UNREVIEWED", "stale")}</div>` : ""}</td></tr>`;
  }).join("");

  // milestones with progress from task prefixes
  const msRows = milestones.map((m) => {
    const id = m.ID; const prefixes = id.split("/").map((s) => s.trim().replace(/-0?(\d+)$/, "-$1"));
    const mine = tasks.filter((t) => prefixes.some((p) => t.Task.replace(/-0?(\d+)[a-z]?$/, "-$1") === p || t.Task.startsWith(p)));
    const done = mine.filter((t) => ["DONE", "ACCEPTED"].includes(statusWord(t.Status))).length;
    const s = statusWord(m.Status);
    return `<tr><td><b>${esc(id)}</b></td><td>${esc(m.Milestone)}<div class="dim3">${esc(m.Owner)}</div></td>
      <td>${badge(s === "—" ? m.Status.slice(0, 24) : s, STATUS_CLS[s] || "")}</td>
      <td class="n">${mine.length ? `${done}/${mine.length}<div class="bar"><i style="width:${(100 * done) / mine.length}%"></i></div>` : '<span class="dim3">—</span>'}</td></tr>`;
  }).join("");

  const blocked = tasks.filter((t) => statusWord(t.Status) === "BLOCKED");
  const review = tasks.filter((t) => statusWord(t.Status) === "REVIEW");
  const statusBlockers = WT.flatMap((w) => ["colab", "kaggle"].map((k) => readJSON(path.join(w.path, `orchestration/status/${k}.json`))).filter((r) => r?.data?.blockers?.length).flatMap((r) => r.data.blockers.map((b) => `${r.data.agent || "?"}: ${b}`)));
  facts.push({ label: "Blocked tasks", value: blocked.length }, { label: "Tasks in review", value: review.length });

  // latest updates: main + each worker branch ahead of main
  const log = git("log", "main", "-5", "--format=%h%x09%cI%x09%s").split("\n").filter(Boolean).map((l) => l.split("\t"));
  const branchRows = WT.filter((w) => !w.main).map((w) => {
    const ahead = git("rev-list", "--count", `main..${w.branch}`); const last = git("log", "-1", "--format=%h%x09%cI%x09%s", w.branch).split("\t");
    return `<tr><td><b>${esc(w.branch)}</b></td><td class="n">${esc(ahead || "0")} ahead</td><td>${esc(last[0])} ${esc(last[2] || "")}<div class="dim3">${last[1] ? age(last[1]) : ""}</div></td></tr>`;
  }).join("");

  const body = `
<div class="panel"><h2>Agents</h2><table><tr><th>Agent</th><th>Morphy state</th><th>Task / last report</th></tr>${agentRows || '<tr><td class="empty" colspan="3">no agents.json</td></tr>'}</table>
${src(`orchestration/agents.json ${agentsF ? "· " + (agentsF.data?.updated || agentsF.mtime) : "(missing)"} · Morphy chats-live.json ${live?.data?.updatedAt || "(missing)"} · orchestration/status/*.json (all worktrees)`)}</div>
<div class="panel"><h2>Milestones</h2><table><tr><th>ID</th><th>Milestone</th><th>Status</th><th style="text-align:right">Tasks done</th></tr>${msRows || '<tr><td class="empty" colspan="4">no milestone table</td></tr>'}</table>
${src(`handoff/ROADMAP.md (main) · last committed ${roadmapMtime || "never"}`)}</div>
<div class="grid">
<div class="panel"><h2>Blocked <span class="num">${blocked.length + statusBlockers.length}</span></h2>
${blocked.map((t) => `<div><b>${esc(t.Task)}</b> <span class="dim">${esc(t.Status)}</span></div>`).join("")}${statusBlockers.map((b) => `<div class="dim">${esc(b)}</div>`).join("")}${!blocked.length && !statusBlockers.length ? '<div class="empty">none</div>' : ""}</div>
<div class="panel"><h2>Review queue <span class="num">${review.length}</span></h2>
${review.map((t) => `<div><b>${esc(t.Task)}</b> <span class="dim">${esc(t.Worker)}</span></div>`).join("") || '<div class="empty">nothing waiting for review</div>'}</div>
</div>
<div class="panel"><h2>Latest updates</h2><table>${log.map(([h, t, s]) => `<tr><td class="dim3" style="width:70px">${esc(h)}</td><td>${esc(s)}<div class="dim3">${age(t)} · main</div></td></tr>`).join("")}</table>
${branchRows ? `<table style="margin-top:10px"><tr><th>Worker branch</th><th style="text-align:right">vs main</th><th>Last commit</th></tr>${branchRows}</table>` : '<div class="empty">no worker branches yet</div>'}
${src("git log main / git worktree list")}</div>`;
  return page("Mission Control", "", body, facts);
}

// ---------- Card 2: Compute Monitor ----------
function compute() {
  const facts = [];
  const platform = (track, label, limitS) => {
    const r = newest(acrossWorktrees(`results/telemetry/${track}.json`));
    if (!r) { facts.push({ label: `${label} telemetry`, value: "NO DATA" }); return `<div class="panel"><h2>${esc(label)} ${badge("NO DATA", "nodata")}</h2><div class="empty">No telemetry yet. The worker writes results/telemetry/${track}.json only while doing real GPU work.</div>${src(`results/telemetry/${track}.json (missing in every worktree)`)}</div>`; }
    if (r.error) return `<div class="panel"><h2>${esc(label)} ${badge("BAD FILE", "bad")}</h2>${src(rel(r.path))}</div>`;
    const d = r.data; const ts = d.updated || r.mtime;
    const ageS = (Date.now() - Date.parse(ts)) / 1000;
    const mode = d.mode || (track === "kaggle" ? "last-run" : "live");
    const state = d.connected === false ? badge("DISCONNECTED", "bad") : mode === "last-run" ? badge("LAST RUN", "") : ageS > limitS ? badge("STALE", "stale") : badge("LIVE", "live");
    facts.push({ label: `${label} state`, value: d.connected === false ? "DISCONNECTED" : mode === "last-run" ? "LAST RUN" : ageS > limitS ? "STALE" : "LIVE" });
    const gpus = (d.gpus || []).map((g) => {
      facts.push({ label: `${label} GPU${g.index} memory used`, value: g.mem_used_mib, unit: "MiB" });
      const pct = g.mem_total_mib ? (100 * g.mem_used_mib) / g.mem_total_mib : 0;
      return `<tr><td>GPU${esc(g.index)} <span class="dim3">${esc(g.name)}</span></td><td class="n">${esc(g.mem_used_mib)} / ${esc(g.mem_total_mib)} MiB<div class="bar"><i style="width:${pct.toFixed(1)}%"></i></div></td><td class="n">${g.util_pct ?? "—"}%</td><td class="n">${g.temp_c ?? "—"}°C</td></tr>`;
    }).join("");
    return `<div class="panel"><h2>${esc(label)} ${state}${r.reviewed ? "" : " " + badge("UNREVIEWED", "stale")}</h2>
<table><tr><th>GPU</th><th style="text-align:right">VRAM</th><th style="text-align:right">Util</th><th style="text-align:right">Temp</th></tr>${gpus || '<tr><td class="empty" colspan="4">no GPU rows</td></tr>'}</table>
<div class="grid" style="margin-top:10px"><div class="stat"><b>${d.ram ? `${esc(d.ram.used_gib)} / ${esc(d.ram.total_gib)}` : "—"}</b><span>RAM GiB</span></div>
<div class="stat"><b>${esc(d.active_experiment || "—")}</b><span>active experiment</span></div>
<div class="stat"><b>${d.quota_remaining_h == null ? "unknown" : esc(d.quota_remaining_h) + " h"}</b><span>GPU quota left</span></div></div>
<div class="dim3" style="margin-top:8px">updated ${age(ts, mode === "live" ? limitS : 0)} · session started ${d.session_started ? age(d.session_started) : "—"} · ${esc(d.source || "")}</div>${src(rel(r.path))}</div>`;
  };

  // last hardware measurements (verified probes; not live)
  const probes = walk(path.join(MAIN.path, "results/hw"), (p) => p.endsWith(".json")).map(readJSON).filter((r) => r?.data);
  const probeRows = probes.map((r) => { const b = r.data.gpu?.bench || {};
    return `<tr><td>${esc(r.data.gpu?.name || "?")} <span class="dim3">${r.data.is_colab ? "Colab" : ""}</span></td><td class="n">${b.d2d_GBps ?? "—"}</td><td class="n">${b.h2d_pinned_GBps ?? "—"}</td><td class="n">${b.fp16_gemm_4096_TFLOPS ?? "—"}</td><td>${age(r.data.time ? new Date(r.data.time.replace(/([+-]\d\d)(\d\d)$/, "$1:$2")).toISOString() : r.mtime)}<div class="dim3">${esc(rel(r.path))}</div></td></tr>`; }).join("");
  const kp = readJSON(path.join(MAIN.path, "profiles/kaggle-dual-t4.json"));
  const kpi = kp?.data?.interconnect_measured;

  // AI provider quota (Morphy's own usage file; account ids are never shown)
  const pu = readJSON(path.join(MORPHY, "plan-usage.json"));
  const quotaRows = Object.entries(pu?.data || {}).flatMap(([prov, accts]) => Object.values(accts || {}).filter((a) => a.good).map((a) => {
    const lim = a.good.limits || [];
    lim.forEach((l) => facts.push({ label: `${prov} ${l.label} used`, value: l.usedPercent, unit: "%" }));
    const reset = (x) => (x == null ? "—" : typeof x === "number" ? new Date(x * 1000).toISOString().slice(0, 16).replace("T", " ") + "Z" : String(x).slice(0, 16).replace("T", " ") + "Z");
    return `<tr><td><b>${esc(prov)}</b> <span class="dim3">${esc(a.good.plan || "")}</span></td><td>${lim.map((l) => `<div>${esc(l.label)}: <b>${esc(l.usedPercent)}%</b> used <span class="dim3">· resets ${esc(reset(l.resetsAt))}</span><div class="bar"><i style="width:${l.usedPercent}%"></i></div></div>`).join("")}</td>
      <td>${a.goodAt ? age(new Date(a.goodAt).toISOString(), 3600) : "—"}</td></tr>`;
  })).join("");

  const body = `${platform("colab", "Colab · 1× T4", 600)}${platform("kaggle", "Kaggle · 2× T4", 0)}
<div class="panel"><h2>Last hardware measurements ${badge("NOT LIVE", "")}</h2>
<table><tr><th>GPU</th><th style="text-align:right">D2D GB/s</th><th style="text-align:right">H2D pinned GB/s</th><th style="text-align:right">FP16 GEMM TFLOPS</th><th>Measured</th></tr>${probeRows || '<tr><td class="empty" colspan="5">no probe files</td></tr>'}</table>
${kpi ? `<div style="margin-top:8px">Kaggle P2P GPU0→GPU1 <b>${esc(kpi.gpu0_to_gpu1_GBps)} GB/s</b>, GPU1→GPU0 <b>${esc(kpi.gpu1_to_gpu0_GBps)} GB/s</b> <span class="dim3">(${esc(kp.data.provenance)}; small-message latency: ${esc(kpi.latency_small_msgs)})</span></div>` : ""}
${src("results/hw/*.json · profiles/kaggle-dual-t4.json")}</div>
<div class="panel"><h2>AI agent quota</h2><table><tr><th>Provider</th><th>Limits</th><th>Checked</th></tr>${quotaRows || '<tr><td class="empty" colspan="3">no usage data</td></tr>'}</table>
${src("Morphy plan-usage.json (read by Morphy from each provider)")}</div>`;
  return page("Compute Monitor", "", body, facts);
}

// ---------- Card 3: Research Dashboard ----------
function research() {
  const facts = [];
  const byPlatform = {};
  const seen = new Set();
  for (const w of WT) {
    const root = path.join(w.path, "results");
    // experiment records
    for (const meta of walk(root, (p) => /experiments\/EXP-[^/]+\/metadata\.json$/.test(p))) {
      const dir = path.dirname(meta); const id = path.basename(dir); const platformKey = path.relative(root, dir).split(path.sep)[0];
      const key = `${platformKey}/${id}`; if (seen.has(key) && !w.main) continue; seen.add(key);
      const m = readJSON(meta); const q = readJSON(path.join(dir, "quality.json"));
      const concl = fs.existsSync(path.join(dir, "conclusion.md")) ? fs.readFileSync(path.join(dir, "conclusion.md"), "utf8") : "";
      const verdict = (concl.match(/\b(ACCEPTED|REJECTED|INCONCLUSIVE)\b/) || [, "PENDING"])[1];
      const reason = (concl.split("\n").find((l) => /\b(ACCEPTED|REJECTED|INCONCLUSIVE)\b/.test(l)) || "").replace(/[#*`]/g, "").trim();
      const summ = walk(dir, (p) => p.endsWith("summary.json")).sort((a, b) => a.split("/").length - b.split("/").length).map(readJSON).find((r) => r?.data);  // shallowest = ABBA aggregate
      (byPlatform[platformKey] ||= { exps: [], runs: [] }).exps.push({ id, w, m: m?.data, q: q?.data, verdict, reason, summ, dir });
    }
    // bench runs outside experiment folders
    for (const s of walk(root, (p) => p.endsWith("summary.json") && !p.includes("/experiments/"))) {
      const platformKey = path.relative(root, s).split(path.sep)[0]; const key = path.relative(root, s);
      if (seen.has(key) && !w.main) continue; seen.add(key);
      const r = readJSON(s); if (r?.data) (byPlatform[platformKey] ||= { exps: [], runs: [] }).runs.push({ r, w, dir: path.dirname(s) });
    }
  }
  const peak = (dir, cfg) => { const r = readJSON(path.join(dir, `${cfg}.json`)) || readJSON(path.join(dir, "round1", `${cfg}.json`)); const p = r?.data?.monitor?.peak_gpu_mem_mib; return p ? Object.entries(p).map(([g, v]) => `GPU${g}: ${v}`).join(", ") : "—"; };
  const rows = (summary, dir) => (summary || []).map((x) => x.status
    ? `<tr><td>${esc(x.config)}</td><td colspan="2">${badge(String(x.status).toUpperCase(), "bad")}</td><td></td></tr>`
    : `<tr><td>${esc(x.config)}</td><td>${esc(x.test)}</td><td class="n">${esc(x.tps)} ± ${esc(x.stddev)}</td><td class="dim">${esc(peak(dir, x.config))}</td></tr>`).join("");

  const sections = Object.keys(byPlatform).sort().map((pk) => {
    const { exps, runs } = byPlatform[pk];
    exps.sort((a, b) => a.id.localeCompare(b.id));
    facts.push({ label: `${pk} experiments`, value: exps.length }, { label: `${pk} accepted`, value: exps.filter((e) => e.verdict === "ACCEPTED").length });
    const expHtml = exps.map((e) => {
      const m = e.m || {}; const ppl = e.q?.perplexity?.value; const base = m.baseline_ref ? exps.find((x) => x.id === m.baseline_ref) : null;
      let delta = "";
      if (base?.summ?.data && e.summ?.data) {
        delta = e.summ.data.filter((r) => !r.status).map((r) => { const b = base.summ.data.find((y) => y.test === r.test && !y.status); if (!b) return "";
          const d = r.tps - b.tps; const sig = Math.abs(d) > 2 * Math.hypot(r.stddev, b.stddev);
          return `<div class="dim">${esc(r.test)}: ${d >= 0 ? "+" : ""}${d.toFixed(2)} t/s vs ${esc(base.id)} ${sig ? badge("SIGNIFICANT", "ok") : badge("within noise", "")}</div>`; }).join("");
      }
      return `<tr><td><b>${esc(e.id)}</b>${e.w.main ? "" : " " + badge("UNREVIEWED", "stale")}<div class="dim3">${esc(m.date || "")}</div></td>
        <td>${esc(m.model?.repo || "?")} <span class="dim3">${esc(m.model?.quant || "")}</span><div class="dim3">${esc(m.backend?.name || "")} ${esc(String(m.backend?.rev || "").slice(0, 9))} · ${esc(m.changed || "")}</div><div class="dim">${esc(m.hypothesis || "")}</div>${delta}</td>
        <td>${badge(e.verdict, e.verdict === "ACCEPTED" ? "ok" : e.verdict === "REJECTED" ? "bad" : "")}<div class="dim3">${esc(e.reason.slice(0, 120))}</div></td>
        <td class="n">${ppl ?? "—"}<div class="dim3">PPL</div></td></tr>
        ${e.summ?.data ? `<tr><td></td><td colspan="3"><table><tr><th>Config</th><th>Test</th><th style="text-align:right">t/s ± sd</th><th>Peak VRAM MiB</th></tr>${rows(e.summ.data, path.dirname(e.summ.path))}</table></td></tr>` : ""}`;
    }).join("");
    const runHtml = runs.map(({ r, w, dir }) => `<div style="margin-top:10px"><b>${esc(rel(dir))}</b> ${w.main ? "" : badge("UNREVIEWED", "stale")} <span class="dim3">${age(r.mtime)}</span>
      <table><tr><th>Config</th><th>Test</th><th style="text-align:right">t/s ± sd</th><th>Peak VRAM MiB</th></tr>${rows(r.data, dir)}</table></div>`).join("");
    return `<div class="panel"><h2>${esc(pk)} <span class="dim3" style="font-size:12px;font-weight:500">hardware profile · never compared with other profiles</span><span class="num">${exps.length}</span></h2>
      ${exps.length ? `<table><tr><th>Experiment</th><th>Model · backend · change</th><th>Verdict</th><th style="text-align:right">Quality</th></tr>${expHtml}</table>` : '<div class="empty">no experiment records yet</div>'}${runHtml}
      ${src(`results/${pk}/** (all worktrees)`)}</div>`;
  }).join("");
  const body = sections || `<div class="panel"><h2>No benchmark results yet ${badge("NO DATA", "nodata")}</h2>
<div class="dim">No LLM inference benchmark has been run on any platform. The first ones are COL-01b (Colab, Qwen3.5-4B Q4_K_M, single-gpu-small suite) and KAG-01b / EXP-K0001 (Kaggle, Qwen4-35B-A3B Q4_K_M, split modes).</div>
${src("results/*/experiments/EXP-*/ and results/**/summary.json in every worktree: none found")}</div>`;
  if (!sections) facts.push({ label: "Experiments", value: 0 });
  return page("Research Dashboard", "", body, facts);
}

const html = { mission, compute, research }[CARD]?.();
if (!html) { console.error("usage: --card mission|compute|research [--out file]"); process.exit(2); }
if (OUT) { fs.writeFileSync(OUT, html); console.log(`wrote ${OUT}`); } else process.stdout.write(html);

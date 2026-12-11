#!/usr/bin/env node
// Inference Lab mission-control renderer (Morphy cards + track notes). Read-only on the repo.
// Usage: node render_cards.mjs --card mission|compute|research [--out file.html]
// As a Morphy card generator, the output path comes from MORPHY_CARD_FILE. The mission card
// also rewrites the two track notes ("Colab Track.md", "Kaggle Track.md") one folder above it.
// Rules (handoff/DASHBOARDS.md): no invented values; every value has a source and an age;
// unknown is shown as unknown.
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

// ---------- data helpers ----------
const esc = (s) => String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
const git = (...a) => { try { return execFileSync("git", ["-C", REPO, ...a], { encoding: "utf8", stdio: ["ignore", "pipe", "ignore"] }).trim(); } catch { return ""; } };
function readJSON(p) {
  try { const st = fs.statSync(p); return { data: JSON.parse(fs.readFileSync(p, "utf8")), mtime: st.mtime.toISOString(), path: p }; }
  catch { return fs.existsSync(p) ? { error: "bad JSON", path: p } : null; }
}
const readText = (p) => { try { return fs.readFileSync(p, "utf8"); } catch { return ""; } };
const isoOf = (v) => { if (v && typeof v === "object") v = v.at; if (v == null || v === "") return null; const d = new Date(typeof v === "string" && /^\d+$/.test(v) ? +v : v); return isNaN(d) ? null : d.toISOString(); };
const ageS = (ts) => (ts ? (Date.now() - Date.parse(ts)) / 1000 : Infinity);
const fmtAge = (s) => (!isFinite(s) ? "never" : s < 90 ? `${Math.round(s)}s` : s < 5400 ? `${Math.round(s / 60)}m` : s < 172800 ? `${Math.round(s / 3600)}h` : `${Math.round(s / 86400)}d`);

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
const rel = (p) => { for (const w of WT) if (p.startsWith(w.path + "/")) return (w.main ? "" : `[${w.branch}] `) + p.slice(w.path.length + 1); return p; };
function acrossWorktrees(relPath) {
  const mainTxt = readText(path.join(MAIN.path, relPath)) || null;
  const res = [];
  for (const w of WT) {
    const p = path.join(w.path, relPath); const r = readJSON(p); if (!r) continue;
    if (!w.main && mainTxt !== null && readText(p) === mainTxt) continue;
    res.push({ ...r, branch: w.branch, reviewed: w.main });
  }
  return res;
}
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

// ---------- shared state (used by every card) ----------
function loadState() {
  const roadmapTxt = readText(path.join(MAIN.path, "handoff/ROADMAP.md"));
  const tables = parseTables(roadmapTxt);
  const milestones = tables.find((t) => t[0] && "Milestone" in t[0]) || [];
  const tasks = tables.find((t) => t[0] && "Task" in t[0]) || [];
  const overview = readJSON(path.join(MAIN.path, "orchestration/overview.json"));
  const platforms = readJSON(path.join(MAIN.path, "orchestration/platforms.json"));
  const agents = readJSON(path.join(MAIN.path, "orchestration/agents.json"));
  const live = readJSON(path.join(MORPHY, "chats-live.json"));
  const status = {}; for (const t of ["colab", "kaggle"]) status[t] = newest(acrossWorktrees(`orchestration/status/${t}.json`));
  const telemetry = {}; for (const t of ["colab", "kaggle"]) telemetry[t] = newest(acrossWorktrees(`results/telemetry/${t}.json`));
  return { roadmapTs: git("log", "-1", "--format=%cI", "--", "handoff/ROADMAP.md"), milestones, tasks, overview, platforms, agents, live, status, telemetry, experiments: loadExperiments() };
}

// Experiments across worktrees; main copy wins (reviewed). Plan-only records have no benchmark.
function loadExperiments() {
  const seen = new Map();
  for (const w of [MAIN, ...WT.filter((x) => !x.main)]) {
    for (const meta of walk(path.join(w.path, "results"), (p) => /experiments\/EXP-[^/]+\/(metadata\.json|conclusion\.md|plan\.md)$/.test(p))) {
      const dir = path.dirname(meta); const id = path.basename(dir);
      const platform = path.relative(path.join(w.path, "results"), dir).split(path.sep)[0];
      if (seen.has(id)) continue;
      const m = readJSON(path.join(dir, "metadata.json"))?.data || null;
      const q = readJSON(path.join(dir, "quality.json"))?.data || null;
      const concl = readText(path.join(dir, "conclusion.md"));
      const vline = concl.split("\n").find((l) => /verdict/i.test(l)) || "";
      const verdict = (vline.match(/\b(ACCEPTED|REJECTED|INCONCLUSIVE)\b/) || concl.match(/\b(ACCEPTED|REJECTED|INCONCLUSIVE)\b/) || [])[1] || null;
      const sums = walk(dir, (p) => p.endsWith("summary.json")).sort((a, b) => a.split("/").length - b.split("/").length);
      const summ = sums.length ? readJSON(sums[0]) : null;
      // alternative record format: benchmark.json {summary:[...], configs:{cfg:[{round, peak_gpu_mem_mib, peak_rss_mib, ...}]}}
      const bj = readJSON(path.join(dir, "benchmark.json"))?.data;
      const bjSumm = bj && !Array.isArray(bj) && Array.isArray(bj.summary) ? bj.summary : null;
      seen.set(id, { id, platform, dir, reviewed: w.main, branch: w.branch, m, q, verdict, vline: vline.replace(/[#*`]/g, "").trim(),
        summ: summ?.data || bjSumm, summDir: summ ? path.dirname(summ.path) : null, bjConfigs: bjSumm ? bj.configs : null });
    }
  }
  return [...seen.values()].sort((a, b) => a.id.localeCompare(b.id));
}
function monitorOf(e, cfg) {
  if (e.bjConfigs?.[cfg]) { const rs = [].concat(e.bjConfigs[cfg]).filter((r) => r && r.peak_gpu_mem_mib);
    if (rs.length) { const peak = {}; rs.forEach((r) => Object.entries(r.peak_gpu_mem_mib).forEach(([g, v]) => (peak[g] = Math.max(peak[g] || 0, v))));
      return { peak_gpu_mem_mib: peak, peak_rss_mib: Math.max(...rs.map((r) => r.peak_rss_mib || 0)), median_sm_mhz_busy: rs[0].median_sm_mhz_busy }; } }
  if (!e.summDir) return null;
  for (const p of [path.join(e.summDir, `${cfg}.json`), path.join(e.summDir, "round1", `${cfg}.json`)]) { const r = readJSON(p); if (r?.data?.monitor) return r.data.monitor; }
  return null;
}
// Best config of an experiment = highest tg128 at depth 0 (real rows only).
function headline(e) {
  if (!e.summ) return null;
  const rows = e.summ.filter((r) => "tps" in r);
  const tg = rows.filter((r) => r.test === "tg128").sort((a, b) => b.tps - a.tps)[0];
  if (!tg) return null;
  const pp = rows.find((r) => r.config === tg.config && r.test === "pp512");
  const mon = monitorOf(e, tg.config);
  const vram = mon?.peak_gpu_mem_mib ? Object.values(mon.peak_gpu_mem_mib) : null;
  return { config: tg.config, tg, pp, vram, rss: mon?.peak_rss_mib ?? null, sm: mon?.median_sm_mhz_busy ? Object.values(mon.median_sm_mhz_busy)[0] : null };
}
const shortModel = (m) => (m?.model?.file || m?.model?.repo || "?").replace(/\.gguf$/i, "").replace(/-Q\d.*$/i, "");
const gib = (b) => (b ? (b / 2 ** 30).toFixed(2) : null);
const sizeOf = (m) => m?.model?.size_bytes || m?.model?.total_size_bytes || null;

// Unified status vocabulary: RUNNING READY BLOCKED REVIEW COMPLETE OFFLINE UNKNOWN
const ST = { RUNNING: "run", READY: "ready", BLOCKED: "blocked", REVIEW: "review", COMPLETE: "ok", OFFLINE: "off", UNKNOWN: "unk" };
const taskStatus = (s) => {
  const w = (String(s).match(/\b(READY|IN_PROGRESS|BLOCKED|REVIEW|ACCEPTED|REJECTED|DONE)\b/) || [])[1];
  return w === "IN_PROGRESS" ? "RUNNING" : w === "DONE" || w === "ACCEPTED" || w === "REJECTED" ? "COMPLETE" : w || "UNKNOWN";
};
function agentStatus(chat, st) {
  if (!chat) return "UNKNOWN";
  if (chat.open === false && !chat.running) return "OFFLINE";
  if (st?.state === "blocked") return "BLOCKED";
  if (chat.running) return "RUNNING";
  if (st?.state === "review") return "REVIEW";
  return "READY";
}
const runtimeStatus = (rt) => ({ running: "RUNNING", available: "READY", unavailable: "OFFLINE", "not-started": "OFFLINE" }[rt?.status] || "UNKNOWN");

// ---------- HTML shell ----------
const badge = (s, txt) => `<span class="b ${ST[s] || "unk"}">${esc(txt || s)}</span>`;
const age = (ts, limitS = 0) => (!ts ? `<span class="dim3">never</span>` : ageS(ts) < -120 ? `<span class="b blocked" title="${esc(ts)}">FUTURE TIMESTAMP</span>` : `<span class="age" data-ts="${esc(ts)}" data-limit="${limitS}" title="${esc(ts)}">${fmtAge(ageS(ts))} ago</span>`);
const src = (t) => `<div class="src">${esc(t)}</div>`;
const empty = (t) => `<div class="empty">${t}</div>`;

function page(title, sub, body, facts) {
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
  --radius: 18px;
  /* track accents = the canvas frame colours (Colab amber, Kaggle cyan); status green for COMPLETE/LIVE */
  --colab: #f0c674; --kaggle: #6fd3e6; --desktop: #9aa3ad; --ok: #7fe0a7;
}
* { box-sizing: border-box; margin: 0; }
body { font-family: system-ui, -apple-system, "Segoe UI", sans-serif; color: var(--ink); font-size: 16px; line-height: 1.35;
  background: radial-gradient(900px 420px at 15% -10%, rgb(var(--accent-rgb) / .05), transparent 60%), linear-gradient(160deg, var(--bg-0), var(--bg-1));
  padding: 20px 24px 22px; -webkit-font-smoothing: antialiased; overflow-x: hidden; }
header { display: flex; align-items: baseline; gap: 14px; margin-bottom: 14px; }
h1 { font-size: 30px; font-weight: 800; letter-spacing: -0.02em; }
.sub { font-size: 16px; color: var(--ink-2); }
.pill { margin-left: auto; background: rgb(var(--ink-rgb) / .07); border: 1px solid var(--ring); border-radius: 999px; padding: 6px 14px; font-size: 14px; font-weight: 600; color: var(--ink-2); display: flex; gap: 10px; align-items: center; white-space: nowrap; }
.pill button { font: inherit; color: var(--ink-2); background: rgb(var(--ink-rgb) / .06); border: 1px solid var(--ring); border-radius: 999px; padding: 2px 10px; cursor: pointer; }
.pill button:hover { color: var(--ink); background: rgb(var(--ink-rgb) / .12); }
.grid { display: grid; gap: 12px; align-items: start; align-content: start; }
.g2 { grid-template-columns: minmax(0,1fr) minmax(0,1fr); } .g32 { grid-template-columns: minmax(0,3fr) minmax(0,2fr); }
.kpis { display: grid; grid-template-columns: repeat(6, minmax(0,1fr)); gap: 10px; margin-bottom: 12px; }
.kpi { background: var(--panel); border: 1px solid var(--ring); border-radius: 14px; padding: 10px 14px; }
.kpi b { display: block; font-size: 30px; font-weight: 800; letter-spacing: -0.02em; line-height: 1.1; }
.kpi span { font-size: 13px; color: var(--ink-3); text-transform: uppercase; letter-spacing: .04em; }
.kpi i { display: block; font-style: normal; font-size: 13px; color: var(--ink-2); margin-top: 2px; }
.panel { background: var(--panel); border: 1px solid var(--ring); border-radius: var(--radius); padding: 14px 18px 16px; }
.panel h2 { font-size: 18px; font-weight: 750; margin-bottom: 8px; display: flex; align-items: center; gap: 8px; }
.panel h2 .r { margin-left: auto; font-size: 13px; font-weight: 600; color: var(--ink-3); }
.panel.attn { border-color: var(--accent-mid); background: rgb(var(--accent-rgb) / .07); }
.panel.colab { border-top: 3px solid var(--colab); } .panel.kaggle { border-top: 3px solid var(--kaggle); }
.dot { display: inline-block; width: 10px; height: 10px; border-radius: 50%; }
.dot.colab { background: var(--colab); } .dot.kaggle { background: var(--kaggle); } .dot.desktop { background: var(--desktop); }
table { width: 100%; border-collapse: collapse; font-size: 15px; }
th { text-align: left; font-size: 12px; font-weight: 650; color: var(--ink-3); padding: 3px 8px 5px; text-transform: uppercase; letter-spacing: .04em; white-space: nowrap; }
td { padding: 6px 8px; border-top: 1px solid rgb(var(--ink-rgb) / .08); vertical-align: top; }
td.n, th.n { text-align: right; font-variant-numeric: tabular-nums; }
td.n { font-weight: 700; white-space: nowrap; }
.dim { color: var(--ink-2); } .dim3 { color: var(--ink-3); } .sm { font-size: 13px; }
.src { font-size: 12px; color: var(--ink-3); margin-top: 8px; }
.b { display: inline-block; font-size: 12px; font-weight: 800; letter-spacing: .05em; padding: 2px 9px; border-radius: 999px; border: 1px solid var(--ring); white-space: nowrap; vertical-align: 1px; }
.b.run { color: var(--on-accent); background: var(--accent-fill); border-color: transparent; }
.b.ok { color: var(--bg-1); background: var(--ok); border-color: transparent; }
.b.review { color: var(--bg-1); background: var(--accent); border-color: transparent; }
.b.ready { color: var(--ink); background: rgb(var(--ink-rgb) / .08); }
.b.blocked { color: var(--danger); border-color: var(--danger); }
.b.off { color: var(--ink-3); border-style: dashed; }
.b.unk { color: var(--ink-3); }
.age.stale { color: var(--danger); } .age.stale::after { content: " · STALE"; font-weight: 800; }
.bar { display: flex; height: 8px; border-radius: 4px; overflow: hidden; background: rgb(var(--ink-rgb) / .08); margin-top: 5px; min-width: 80px; }
.bar > i { display: block; background: var(--accent-fill); }
.bar.colab > i { background: var(--colab); } .bar.kaggle > i { background: var(--kaggle); }
ul.l { list-style: none; padding: 0; } ul.l li { padding: 5px 0; border-top: 1px solid rgb(var(--ink-rgb) / .08); } ul.l li:first-child { border-top: 0; }
.empty { color: var(--ink-3); font-style: italic; padding: 6px 0; }
.kv { display: grid; grid-template-columns: auto 1fr; gap: 4px 14px; font-size: 15px; }
.kv > b { color: var(--ink-3); font-weight: 600; font-size: 13px; text-transform: uppercase; letter-spacing: .04em; padding-top: 2px; }
.hbar { display: grid; grid-template-columns: 190px minmax(0,1fr) 150px; gap: 8px; align-items: center; margin: 5px 0; font-size: 14px; }
.hbar .t { height: 16px; border-radius: 4px; background: rgb(var(--ink-rgb) / .06); position: relative; }
.hbar .t > i { position: absolute; left: 0; top: 0; bottom: 0; border-radius: 4px; }
.hbar .t > s { position: absolute; top: -3px; bottom: -3px; border-left: 2px solid var(--ink); border-right: 2px solid var(--ink); opacity: .55; }
table.rt { table-layout: fixed; font-size: 13.5px; } table.rt td, table.rt th { padding: 5px 5px; overflow: hidden; text-overflow: ellipsis; } table.rt .b { font-size: 10.5px; padding: 1px 6px; }
.up { color: var(--ok); font-weight: 800; } .down { color: var(--danger); font-weight: 800; }
</style></head><body>
<header><h1>${esc(title)}</h1><span class="sub">${sub}</span><div class="pill">generated ${age(NOW)}<span id="st"></span><button id="rf" title="Re-read the repo files">⟳</button></div></header>
${body}
<script>
try {
  const fmt = (s) => s < 90 ? Math.round(s) + "s" : s < 5400 ? Math.round(s / 60) + "m" : s < 172800 ? Math.round(s / 3600) + "h" : Math.round(s / 86400) + "d";
  const tick = () => document.querySelectorAll(".age").forEach((el) => { const t = Date.parse(el.dataset.ts); if (isNaN(t)) return;
    const s = (Date.now() - t) / 1000, lim = +el.dataset.limit || 0; if (s < -120) return; el.textContent = fmt(Math.max(0, s)) + " ago"; el.classList.toggle("stale", lim > 0 && s > lim); });
  tick(); setInterval(tick, 30000);
  const st = document.getElementById("st");
  document.getElementById("rf").onclick = () => { const id = "r" + Date.now(); let acked = false; st.textContent = "refreshing…";
    addEventListener("message", (e) => { const m = e.data || {}; if (m.requestId !== id) return; if (m.type === "morph.refresh.ack") acked = true;
      if (m.type === "morph.refresh.result") st.textContent = m.ok ? "" : "refresh failed: " + (m.error || "?"); });
    parent.postMessage({ type: "morph.refresh", requestId: id }, "*");
    setTimeout(() => { if (!acked) parent.postMessage({ type: "morph.send", text: "Refresh the ${esc(title)} card" }, "*"); }, 2500); };
} catch (e) {}
</script></body></html>`;
}

// ---------- Card 1: Mission Control (overview + orchestrator) ----------
function mission(S) {
  const facts = [];
  const ov = S.overview?.data || {}; const plats = (S.platforms?.data?.platforms || []).filter((p) => !p.future);
  const chats = S.live?.data?.chats || {};
  const agents = S.agents?.data?.agents || [];
  const agentRows = agents.map((a) => {
    const chat = a.chat_id ? chats[a.chat_id] : null; const stF = S.status[a.role]; const st = stF?.data;
    const s = agentStatus(chat, st);
    const last = isoOf(chat?.lastDone) || (chat?.lastPromptAt ? isoOf(chat.lastPromptAt) : null);
    const plat = a.role === "orchestrator" ? "all" : plats.find((p) => p.id === a.role)?.label || a.role;
    facts.push({ label: `${a.name} status`, value: s }, { label: `${a.name} task`, value: st?.task || a.task || "none" });
    return { a, s, st, stF, last, plat };
  });
  const running = agentRows.filter((r) => r.s === "RUNNING").length;
  const avail = plats.filter((p) => ["RUNNING", "READY"].includes(runtimeStatus(p.runtime)));
  const gpuAll = plats.reduce((n, p) => n + p.gpu.count, 0), gpuAv = avail.reduce((n, p) => n + p.gpu.count, 0);
  const vramAll = plats.reduce((n, p) => n + p.gpu.count * p.gpu.vram_gib_each, 0), vramAv = avail.reduce((n, p) => n + p.gpu.count * p.gpu.vram_gib_each, 0);
  const ms = S.milestones.map((m) => {
    const prefixes = m.ID.split("/").map((x) => x.trim());
    const mine = S.tasks.filter((t) => prefixes.some((p) => t.Task === p || t.Task.startsWith(p + "a") || t.Task.startsWith(p + "b") || t.Task.startsWith(p + "c") || t.Task.startsWith(p + "d")));
    const done = mine.filter((t) => taskStatus(t.Status) === "COMPLETE").length;
    return { m, s: taskStatus(m.Status), mine, done };
  });
  const msDone = ms.filter((x) => x.s === "COMPLETE").length;
  const blocked = S.tasks.filter((t) => taskStatus(t.Status) === "BLOCKED");
  const statusBlockers = Object.values(S.status).filter((r) => r?.data?.blockers?.length).flatMap((r) => r.data.blockers.map((b) => ({ who: r.data.agent, what: b })));
  const reviewTasks = S.tasks.filter((t) => taskStatus(t.Status) === "REVIEW");
  const branches = WT.filter((w) => !w.main).map((w) => ({ w, ahead: +git("rev-list", "--count", `main..${w.branch}`) || 0, behind: +git("rev-list", "--count", `${w.branch}..main`) || 0, last: git("log", "-1", "--format=%h%x09%cI%x09%s", w.branch).split("\t") }));
  const lastMerge = git("log", "main", "--merges", "-1", "--format=%h%x09%cI%x09%s").split("\t");
  const pushed = git("rev-parse", "origin/main") === git("rev-parse", "main");
  const decisions = (parseTables(readText(path.join(MAIN.path, "handoff/DECISIONS.md"))).find((t) => t[0] && "Decision" in t[0]) || []).slice(-4).reverse();
  const attention = ov.attention || [];
  const unreviewed = S.experiments.filter((e) => !e.reviewed && e.summ);
  facts.push({ label: "Agents running", value: running }, { label: "Blockers", value: blocked.length + statusBlockers.length }, { label: "Needs user", value: attention.length }, { label: "GPUs available", value: `${gpuAv} of ${gpuAll}` });

  const kpi = (v, l, i = "") => `<div class="kpi"><span>${l}</span><b>${v}</b>${i ? `<i>${i}</i>` : ""}</div>`;
  const body = `
<div class="kpis">
${kpi(`${running}/${agentRows.length}`, "Agents running", `Freemium: 3 at once`)}
${kpi(`${avail.length}/${plats.length}`, "Platforms up", plats.map((p) => `<span class="dot ${p.accent}"></span> ${esc(p.label)} ${badge(runtimeStatus(p.runtime))}`).join(" &nbsp;"))}
${kpi(`${gpuAv}/${gpuAll} T4`, "GPUs available", `${vramAv} of ${vramAll} GiB VRAM (spec)`)}
${kpi(`${msDone}/${ms.length}`, "Milestones done", "")}
${kpi(blocked.length + statusBlockers.length, "Blockers", blocked.map((t) => esc(t.Task)).join(", "))}
${kpi(attention.length, "Needs you", "")}
</div>
<div class="grid g32">
 <div class="grid">
  <div class="panel attn"><h2>Needs your attention <span class="r">orchestration/overview.json · ${age(ov.updated)}</span></h2>
   ${attention.length ? `<ul class="l">${attention.map((x) => `<li>${esc(x.what)} <span class="dim3 sm">since ${esc(x.since || "?")}</span></li>`).join("")}</ul>` : empty("nothing waiting for you")}</div>
  <div class="panel"><h2>Agents <span class="r">Morphy chats-live · ${age(S.live?.data?.updatedAt)}</span></h2>
   <table><tr><th>Agent</th><th>Platform</th><th>Status</th><th>Task</th><th>Latest update</th><th class="n">Activity</th></tr>
   ${agentRows.map(({ a, s, st, stF, last, plat }) => `<tr><td><b>${esc(a.name)}</b><div class="dim3 sm">${esc(a.provider || "?")} · ${esc(a.chat_id || "no chat")}</div></td>
     <td>${a.role === "orchestrator" ? "all" : `<span class="dot ${a.role}"></span> ${esc(plat)}`}</td><td>${badge(s)}</td>
     <td><b>${esc(st?.task || a.task || "—")}</b></td>
     <td class="dim">${esc(st?.summary || a.note || "—")}${stF && !stF.reviewed ? ` <span class="dim3 sm">(worker branch)</span>` : ""}</td>
     <td class="n dim">${stF ? age(tsOf(stF), 6 * 3600) : last ? age(last) : "—"}</td></tr>`).join("")}</table></div>
  <div class="panel"><h2>Milestones <span class="r">handoff/ROADMAP.md · ${age(S.roadmapTs)}</span></h2>
   <table><tr><th>ID</th><th>Milestone</th><th>Status</th><th class="n">Tasks</th></tr>
   ${ms.map(({ m, s, mine, done }) => `<tr><td><b>${esc(m.ID)}</b></td><td>${esc(m.Milestone.slice(0, 90))}</td><td>${badge(s)}</td>
     <td class="n">${mine.length ? `${done}/${mine.length}<div class="bar"><i style="width:${(100 * done) / mine.length}%"></i></div>` : "—"}</td></tr>`).join("")}</table></div>
 </div>
 <div class="grid">
  <div class="panel"><h2>Orchestrator</h2>
   <div class="kv"><b>Phase</b><div>${esc(ov.phase || "—")}</div><b>Objective</b><div class="dim">${esc(ov.objective || "—")}</div></div></div>
  <div class="panel"><h2>Reviews &amp; integration <span class="r">git</span></h2>
   <ul class="l">
   ${unreviewed.map((e) => `<li>${badge("REVIEW")} <b>${esc(e.id)}</b> <span class="dim">${esc(shortModel(e.m))} · ${esc(e.branch)}</span></li>`).join("")}
   ${reviewTasks.map((t) => `<li>${badge("REVIEW")} <b>${esc(t.Task)}</b> <span class="dim">${esc(t.Worker)}</span></li>`).join("")}
   ${branches.map((b) => `<li><span class="dot ${b.w.branch.includes("colab") ? "colab" : "kaggle"}"></span> <b>${esc(b.w.branch)}</b> <span class="dim">${b.ahead} ahead · ${b.behind} behind main · last ${esc(b.last[0])} ${b.last[1] ? age(b.last[1]) : ""}</span></li>`).join("")}
   <li class="dim">main: last merge ${esc(lastMerge[0] || "none")} ${lastMerge[1] ? age(lastMerge[1]) : ""} · ${pushed ? "pushed to origin" : "<b>not pushed</b>"}</li></ul></div>
  <div class="panel"><h2>Blockers</h2>
   ${blocked.length || statusBlockers.length ? `<ul class="l">${blocked.map((t) => `<li>${badge("BLOCKED")} <b>${esc(t.Task)}</b> <span class="dim">${esc(t.Status.replace(/^BLOCKED\s*/, ""))}</span></li>`).join("")}${statusBlockers.map((b) => `<li>${badge("BLOCKED")} <span class="dim">${esc(b.who)}: ${esc(b.what)}</span></li>`).join("")}</ul>` : empty("none")}</div>
  <div class="panel"><h2>Next steps</h2>${(ov.next_steps || []).length ? `<ul class="l">${ov.next_steps.map((x) => `<li>${esc(x)}</li>`).join("")}</ul>` : empty("none recorded")}</div>
  <div class="panel"><h2>Recent decisions <span class="r">handoff/DECISIONS.md</span></h2>
   <ul class="l">${decisions.map((d) => `<li><b>${esc(d.ID)}</b> <span class="dim">${esc(d.Decision.slice(0, 140))}${d.Decision.length > 140 ? "…" : ""}</span></li>`).join("")}</ul></div>
 </div>
</div>`;
  return page(ov.project || "Inference Lab", esc(ov.phase || ""), body, facts);
}

// ---------- Card 2: Compute Monitor ----------
function compute(S) {
  const facts = [];
  const plats = S.platforms?.data?.platforms || [];
  const col = (p) => {
    const prof = readJSON(path.join(MAIN.path, p.profile))?.data;
    const tel = S.telemetry[p.id]; const d = tel?.data; const ts = d?.updated || tel?.mtime;
    const mode = d?.mode || (p.id === "kaggle" ? "last-run" : "live");
    const fresh = d && mode === "live" && ageS(ts) <= 600 && d.connected !== false;
    const telState = !d ? "UNAVAILABLE" : d.connected === false ? "DISCONNECTED" : mode === "last-run" ? "LAST RUN" : fresh ? "LIVE" : "STALE";
    facts.push({ label: `${p.label} runtime`, value: runtimeStatus(p.runtime) }, { label: `${p.label} telemetry`, value: telState });
    const telBadge = { LIVE: badge("RUNNING", "LIVE"), "LAST RUN": badge("READY", "LAST RUN"), STALE: badge("OFFLINE", "STALE"), DISCONNECTED: badge("OFFLINE", "DISCONNECTED"), UNAVAILABLE: badge("UNKNOWN", "NO DATA") }[telState];
    const gpus = (d?.gpus || []).map((g) => { const pct = g.mem_total_mib ? (100 * g.mem_used_mib) / g.mem_total_mib : 0;
      return `<tr><td>GPU${esc(g.index)}</td><td class="n">${esc(g.mem_used_mib)} / ${esc(g.mem_total_mib)} MiB<div class="bar ${p.id}"><i style="width:${pct.toFixed(1)}%"></i></div></td><td class="n">${g.util_pct ?? "—"} %</td><td class="n">${g.temp_c ?? "—"} °C</td></tr>`; }).join("");
    const dur = d?.session_started && ts ? fmtAge((Date.parse(ts) - Date.parse(d.session_started)) / 1000) : null;
    const probe = p.id === "colab" ? readJSON(path.join(MAIN.path, "results/hw/probe-2026-12-10.json"))?.data?.gpu?.bench : null;
    const ic = prof?.interconnect_measured;
    return `<div class="panel ${p.id}"><h2><span class="dot ${p.id}"></span> ${esc(p.label)} · ${p.gpu.count}× ${esc(p.gpu.model)} ${badge(runtimeStatus(p.runtime))}<span class="r">runtime: ${esc(p.runtime?.source || "?")} · ${age(p.runtime?.updated)}</span></h2>
 <div class="dim" style="margin-bottom:8px">${esc(p.runtime?.reason || "")}</div>
 <div class="kv" style="margin-bottom:10px"><b>Spec</b><div>${p.gpu.count}× ${esc(p.gpu.model)} ${esc(p.gpu.arch)} · ${p.gpu.vram_gib_each} GB each · ${esc(p.ram_gib)} GiB RAM · ${esc(p.cpu)} <span class="dim3 sm">(static)</span></div>
 ${p.gpu.interconnect ? `<b>Link</b><div>${esc(p.gpu.interconnect)} <span class="dim3 sm">(measured once)</span></div>` : ""}
 <b>Quota</b><div>${esc(p.quota?.text || "unknown")} <span class="dim3 sm">${esc(p.quota?.source || "")}</span></div></div>
 <h2 style="font-size:15px">Telemetry ${telBadge}<span class="r">${d ? `${esc(rel(tel.path))} · ${age(ts, mode === "live" ? 600 : 0)}` : `results/telemetry/${p.id}.json missing`}</span></h2>
 ${d ? `<div style="${fresh || mode === "last-run" ? "" : "opacity:.55"}"><table><tr><th>GPU</th><th class="n">VRAM</th><th class="n">Util</th><th class="n">Temp</th></tr>${gpus || `<tr><td colspan="4" class="empty">no GPU rows</td></tr>`}</table>
   <div class="kv sm" style="margin-top:8px"><b>RAM</b><div>${d.ram?.used_gib != null ? `${esc(d.ram.used_gib)} / ${esc(d.ram.total_gib ?? "?")} GiB` : "—"}</div><b>Experiment</b><div>${esc(d.active_experiment || "—")}</div><b>Session</b><div>${dur ? `${dur} (start ${esc(d.session_started.slice(11, 16))}Z)` : "—"}</div></div>
   ${!fresh && mode === "live" ? `<div class="dim3 sm" style="margin-top:6px">Latest recorded values, not live.</div>` : ""}</div>`
   : empty(p.id === "kaggle" ? "No run fetched yet. Kaggle batch runs report after they finish (mode: last run)." : "No telemetry.")}
 ${probe ? `<div class="src">Last probe (measured, not live): D2D ${probe.d2d_GBps} GB/s · H2D ${probe.h2d_pinned_GBps} GB/s · FP16 GEMM ${probe.fp16_gemm_4096_TFLOPS} TFLOPS · results/hw/probe-2026-12-10.json</div>` : ""}
 ${ic ? `<div class="src">P2P measured: ${ic.gpu0_to_gpu1_GBps} / ${ic.gpu1_to_gpu0_GBps} GB/s (${esc(prof.provenance)})</div>` : ""}
</div>`;
  };
  const pu = readJSON(path.join(MORPHY, "plan-usage.json"));
  const acct = {}; const quota = Object.entries(pu?.data || {}).flatMap(([prov, accts]) => Object.values(accts || {}).filter((a) => a.good).map((a) => {
    acct[prov] = (acct[prov] || 0) + 1; const n = acct[prov];
    const reset = (x) => (x == null ? "—" : typeof x === "number" ? new Date(x * 1000).toISOString().slice(5, 16).replace("T", " ") + "Z" : String(x).slice(5, 16).replace("T", " ") + "Z");
    return (a.good.limits || []).map((l) => { facts.push({ label: `${prov} #${n} ${l.label}`, value: l.usedPercent, unit: "%" });
      return `<tr><td><b>${esc(prov)}</b> <span class="dim3 sm">#${n} ${esc(a.good.plan || "")}</span></td><td>${esc(l.label)}</td><td class="n">${esc(l.usedPercent)} %<div class="bar"><i style="width:${l.usedPercent}%"></i></div></td><td class="dim sm">resets ${esc(reset(l.resetsAt))}</td><td class="dim sm">${a.goodAt ? age(new Date(a.goodAt).toISOString(), 3600) : ""}</td></tr>`; }).join("");
  })).join("");
  const body = `<div class="grid g2">${plats.filter((p) => !p.future).map(col).join("")}</div>
<div class="panel" style="margin-top:12px"><h2>AI agent subscription quota <span class="r">Morphy plan-usage.json (as last read by Morphy; account ids hidden)</span></h2>
<table><tr><th>Provider</th><th>Window</th><th class="n">Used</th><th>Reset</th><th>Checked</th></tr>${quota || `<tr><td colspan="5" class="empty">no usage data</td></tr>`}</table></div>`;
  return page("Compute Monitor", "Colab · Kaggle", body, facts);
}

// ---------- Card 3: Research Dashboard ----------
function research(S) {
  const facts = [];
  const plats = (S.platforms?.data?.platforms || []).filter((p) => !p.future);
  const fmtR = (r) => (r ? `${r.tps.toFixed(r.tps >= 100 ? 0 : 1)}<div class="dim3 sm">± ${r.stddev}</div>` : "—");
  const section = (p) => {
    const exps = S.experiments.filter((e) => e.platform === p.id);
    const measured = exps.map((e) => ({ e, h: headline(e) })).filter((x) => x.h);
    const count = (v) => exps.filter((e) => e.verdict === v).length;
    const planned = exps.filter((e) => !e.summ).length;
    facts.push({ label: `${p.label} experiments`, value: exps.length }, { label: `${p.label} measured`, value: measured.length });
    if (!exps.length) return `<div class="panel ${p.id}"><h2><span class="dot ${p.id}"></span> ${esc(p.label)} · ${p.gpu.count}× ${esc(p.gpu.model)}</h2>${empty("No inference results yet. The first results appear here after the worker's run is fetched and recorded (EXP record + summary.json).")}</div>`;
    const fastest = [...measured].sort((a, b) => b.h.tg.tps - a.h.tg.tps)[0];
    const largest = [...measured].filter((x) => sizeOf(x.e.m)).sort((a, b) => sizeOf(b.e.m) - sizeOf(a.e.m))[0];
    const maxTg = Math.max(...measured.map((x) => x.h.tg.tps + x.h.tg.stddev), 1);
    const bars = measured.map(({ e, h }) => `<div class="hbar"><div>${esc(shortModel(e.m))} <span class="dim3 sm">${esc(h.config)}</span></div>
      <div class="t"><i style="width:${(100 * h.tg.tps) / maxTg}%;background:var(--${p.id})"></i><s style="left:${(100 * (h.tg.tps - h.tg.stddev)) / maxTg}%;width:${(200 * h.tg.stddev) / maxTg}%"></s></div>
      <div class="n" style="text-align:right"><b>${h.tg.tps.toFixed(1)}</b> <span class="dim3 sm">t/s</span>${e.reviewed ? "" : ` ${badge("REVIEW", "UNREV.")}`}</div></div>`).join("");
    // within-experiment A/B (e.g. FA on vs off): delta and significance with stddev = max(within, between)
    const ab = measured.flatMap(({ e }) => {
      const rows = e.summ.filter((r) => "tps" in r); const cfgs = [...new Set(rows.map((r) => r.config))]; if (cfgs.length < 2) return [];
      const base = cfgs[0];
      return cfgs.slice(1).flatMap((c) => ["tg128", "pp512", "tg128@d4096", "pp512@d4096"].map((t) => {
        const a = rows.find((r) => r.config === c && r.test === t), b = rows.find((r) => r.config === base && r.test === t); if (!a || !b) return "";
        const d = (100 * (a.tps - b.tps)) / b.tps; const abba = (a.n_runs || 1) >= 2 && (b.n_runs || 1) >= 2;
        const sig = abba && Math.abs(a.tps - b.tps) > 2 * Math.max(a.stddev, b.stddev);
        return `<tr><td>${esc(e.id)}</td><td>${esc(c)} vs ${esc(base)}</td><td>${esc(t)}</td><td class="n"><span class="${sig ? (d > 0 ? "up" : "down") : "dim"}">${d >= 0 ? "+" : ""}${d.toFixed(1)} %</span></td><td>${!abba ? badge("UNKNOWN", "NO ABBA: NOT ASSESSABLE") : sig ? badge("COMPLETE", "SIGNIFICANT") : badge("UNKNOWN", "WITHIN NOISE")}</td></tr>`; }));
    }).join("");
    const opt = exps.filter((e) => { const b = e.m?.baseline_ref && S.experiments.find((x) => x.id === e.m.baseline_ref); return b && e.summ && b.m?.model?.file && b.m.model.file === e.m?.model?.file; });
    return `<div class="panel ${p.id}"><h2><span class="dot ${p.id}"></span> ${esc(p.label)} · ${p.gpu.count}× ${esc(p.gpu.model)}<span class="r">${exps.length} experiments · ${count("ACCEPTED")} accepted · ${count("REJECTED")} rejected · ${count("INCONCLUSIVE")} inconclusive · ${planned} planned</span></h2>
 <div class="grid g2" style="margin-bottom:10px">
  <div class="kpi"><span>Fastest decode</span><b>${fastest ? fastest.h.tg.tps.toFixed(1) : "—"} <span class="sm dim">t/s tg128</span></b><i>${fastest ? `${esc(shortModel(fastest.e.m))} · ${esc(fastest.e.m?.model?.quant || "")} · ${esc(fastest.h.config)}` : ""}</i></div>
  <div class="kpi"><span>Largest model measured</span><b>${largest ? gib(sizeOf(largest.e.m)) : "—"} <span class="sm dim">GiB</span></b><i>${largest ? `${esc(shortModel(largest.e.m))} · ${largest.h.tg.tps.toFixed(1)} t/s` : ""}</i></div>
 </div>
 <h2 style="font-size:14px">Decode tg128 (best config, ± = conservative sd)</h2>${bars}
 <table class="rt" style="margin-top:10px"><colgroup><col style="width:15%"><col style="width:23%"><col style="width:12%"><col style="width:12%"><col style="width:6%"><col style="width:8%"><col style="width:6%"><col style="width:8%"><col style="width:12%"></colgroup><tr><th>Exp</th><th>Model · quant · size</th><th class="n">tg128</th><th class="n">pp512</th><th class="n">TTFT</th><th class="n">VRAM</th><th class="n">RAM</th><th class="n">PPL</th><th>Verdict</th></tr>
 ${exps.map((e) => { const h = headline(e);
   return `<tr><td><b>${esc(e.id)}</b>${e.reviewed ? "" : `<div>${badge("REVIEW", "UNREVIEWED")}</div>`}</td><td>${esc(e.m ? shortModel(e.m) : "plan only")} <div class="dim3 sm">${esc(e.m?.model?.quant || "")}${gib(e.m?.model?.size_bytes) ? " · " + gib(e.m.model.size_bytes) + " GiB" : ""}${e.m?.backend?.rev ? " · " + esc(e.m.backend.name) + " " + esc(String(e.m.backend.rev).slice(0, 9)) : ""}</div></td>
   <td class="n">${h ? fmtR(h.tg) : "—"}</td><td class="n">${h ? fmtR(h.pp) : "—"}</td><td class="n dim3">n/m</td>
   <td class="n">${h?.vram ? h.vram.map((v) => (v / 1024).toFixed(1)).join("+") + "G" : "—"}</td><td class="n">${h?.rss ? (h.rss / 1024).toFixed(1) + "G" : "—"}</td>
   <td class="n">${e.q?.perplexity?.value != null ? Number(e.q.perplexity.value).toFixed(3) : "—"}</td><td>${e.summ ? badge(e.verdict === "ACCEPTED" ? "COMPLETE" : e.verdict === "REJECTED" ? "BLOCKED" : e.verdict ? "UNKNOWN" : "REVIEW", e.verdict || "PENDING") : badge("READY", "PLANNED")}</td></tr>`; }).join("")}</table>
 ${ab ? `<h2 style="font-size:14px;margin-top:12px">Config comparisons (Δ vs the first config; significant only with ABBA data and |Δ| &gt; 2 × max sd)</h2><table class="rt"><tr><th>Exp</th><th>Configs</th><th>Test</th><th class="n">Δ</th><th>Result</th></tr>${ab}</table>` : ""}
 <h2 style="font-size:14px;margin-top:12px">Baseline → optimized</h2>${opt.length ? opt.map((e) => `<div>${esc(e.id)} vs ${esc(e.m.baseline_ref)}: ${esc(e.m.changed || "")}</div>`).join("") : empty("No optimization experiments yet (they start with COL-02 / KAG-02). Rows appear when a record sets baseline_ref.")}
 ${src(`results/${p.id}/experiments/EXP-*/ in all worktrees · TTFT n/m = not measured by llama-bench yet · peak VRAM/RAM from the runner monitor of the best config (includes 4096-token KV)`)}</div>`;
  };
  const body = `<div class="grid g2">${plats.map(section).join("")}</div>`;
  return page("Research Dashboard", "per hardware platform · never compared across platforms", body, facts);
}

// ---------- Track notes (markdown, written beside the Dashboards folder) ----------
function trackNote(S, id) {
  const p = (S.platforms?.data?.platforms || []).find((x) => x.id === id); if (!p) return null;
  const stF = S.status[id]; const st = stF?.data;
  const ms = S.milestones.find((m) => m.Owner.toLowerCase().includes(id));
  const mine = S.tasks.filter((t) => t.Task.toLowerCase().startsWith(id === "colab" ? "col-" : "kag-"));
  const exps = S.experiments.filter((e) => e.platform === id);
  const lastRev = [...exps].reverse().find((e) => e.reviewed && headline(e));
  const lastAny = [...exps].reverse().find((e) => headline(e));
  const fmt = (e) => { const h = headline(e); return `**${e.id}** ${shortModel(e.m)} ${e.m?.model?.quant || ""}: tg128 **${h.tg.tps} ± ${h.tg.stddev}** t/s, pp512 ${h.pp?.tps ?? "—"} ± ${h.pp?.stddev ?? "—"} (${h.config})${e.q?.perplexity?.value ? `, PPL ${e.q.perplexity.value}` : ""}${e.verdict ? `, verdict ${e.verdict}` : ""}`; };
  const tel = S.telemetry[id]?.data;
  const agent = (S.agents?.data?.agents || []).find((a) => a.role === id);
  const chat = agent?.chat_id ? S.live?.data?.chats?.[agent.chat_id] : null;
  const lines = [
    `# ${id === "colab" ? "🟧" : "🟦"} ${p.label} track · ${p.gpu.count}× ${p.gpu.model}`,
    "",
    `| | |`, `|---|---|`,
    `| **Worker** | ${agent?.name || "—"} · ${agentStatus(chat, st)} |`,
    `| **Runtime** | **${runtimeStatus(p.runtime)}**: ${p.runtime?.reason || "—"} |`,
    `| **Hardware** | ${p.gpu.count}× ${p.gpu.model} (${p.gpu.arch}, ${p.gpu.vram_gib_each} GB each)${p.gpu.interconnect ? ` · ${p.gpu.interconnect}` : ""} · ${p.ram_gib} GiB RAM |`,
    `| **Current task** | ${st?.task || "—"} (${st?.state || "unknown"}) |`,
    `| **Milestone** | ${ms ? `${ms.ID}: ${taskStatus(ms.Status)}, ${mine.filter((t) => taskStatus(t.Status) === "COMPLETE").length}/${mine.length} tasks done` : "—"} |`,
    `| **Model / backend** | ${lastAny ? `${shortModel(lastAny.m)} ${lastAny.m?.model?.quant || ""} · ${lastAny.m?.backend?.name || ""} ${String(lastAny.m?.backend?.rev || "").slice(0, 9)}` : tel?.active_experiment ? tel.active_experiment : id === "kaggle" ? "Qwen4-35B-A3B Q4_K_M · llama.cpp 42db93ea2 (planned, EXP-K0001)" : "—"} |`,
    `| **Blockers** | ${st?.blockers?.length ? st.blockers.join("; ") : "none"} |`,
    `| **Next** | ${st?.next || "—"} |`,
    "",
    `**Now:** ${st?.summary || "no status file yet"}`,
    "",
    `**Latest verified result** (reviewed, on main): ${lastRev ? fmt(lastRev) : "none yet"}`,
    lastAny && lastAny !== lastRev ? `\n**Latest unreviewed result:** ${fmt(lastAny)}` : "",
    "",
    `_Generated ${NOW.slice(0, 16).replace("T", " ")}Z from orchestration/*.json, ROADMAP.md and results/ (all worktrees). Status file updated ${st?.updated || "never"}${st?.updated && ageS(st.updated) < -120 ? " ⚠ (in the future: invented timestamp)" : ""}${stF && !stF.reviewed ? " (worker branch)" : ""}. Don't edit: regenerated on Mission Control ⟳._`,
  ];
  return lines.join("\n") + "\n";
}

const S = loadState();
const html = { mission, compute, research }[CARD]?.(S);
if (!html) { console.error("usage: --card mission|compute|research [--out file]"); process.exit(2); }
if (OUT) {
  fs.writeFileSync(OUT, html); console.log(`wrote ${OUT}`);
  if (CARD === "mission") for (const [id, name] of [["colab", "Colab Track.md"], ["kaggle", "Kaggle Track.md"]]) {
    const md = trackNote(S, id); const p = path.join(path.dirname(OUT), "..", name);
    if (md && fs.existsSync(path.dirname(p))) { fs.writeFileSync(p, md); console.log(`wrote ${p}`); }
  }
} else process.stdout.write(html);

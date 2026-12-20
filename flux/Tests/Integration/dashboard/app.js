"use strict";
const DATA = JSON.parse(document.getElementById("data").textContent);
const RUNS = DATA.runs;
const RANK = { FAIL: 0, NOISY: 1, WARN: 2, PASS: 3 };
const VERDICTS = ["FAIL", "NOISY", "WARN", "PASS"];
const MODE_ORDER = { wf: 0, mk: 1 };
const MODE_LABELS = { wf: "Wavefront", mk: "Megakernel" };
const ENV_FIELDS = [
  ["GPU", (r) => get(r, "environment", "gpu_name")],
  ["driver", (r) => get(r, "environment", "nvidia_driver_version")],
  ["CUDA", (r) => get(r, "environment", "cuda_version")],
  ["build", (r) => get(r, "environment", "build_type")],
  ["anchor", (r) => get(r, "anchor", "binary_sha256")],
  ["backend", (r, c) => get(c, "backend")],
  ["scheduling", (r, c) => caseScheduling(c)],
  ["traversal", (r, c) => caseTraversal(c)],
  ["spp", (r, c) => get(c, "timing_spp") ?? get(c, "spp")],
];
const VIEW_NAMES = ["Candidate", "", "Abs diff", "Bias"];
const PAIR_NAMES = { reference: "Reference", anchor: "Anchor", run: "Other run" };
const IMAGE_FAIL_REASONS = new Set(["image_threshold_exceeded", "non_finite_pixels", "missing_output_image"]);

const state = { run: null, vs: null, mode: "ALL", filter: "ALL", query: "", hideUnchanged: false, sort: null, selected: null, open: false };
const view = { mode: 1, pair: null, wipe: false, wipeAt: 0.5, z: 1, px: 0, py: 0, iw: 0, ih: 0, key: "", needFit: true, held: 0, copy: "", tevCmd: "" };
const failedSrc = new Set();
const trendCache = new Map();
let shown = [];

const $ = (id) => document.getElementById(id);
function esc(s) {
  return String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);
}
function num(x) { return typeof x === "number" && Number.isFinite(x); }
function get(o, ...keys) {
  for (const k of keys) {
    if (o === null || typeof o !== "object") return undefined;
    o = o[k];
  }
  return o;
}
function nonEmpty(o) { return o !== null && typeof o === "object" && Object.keys(o).length > 0; }
function fixed(x, d) { return num(x) ? x.toFixed(d) : null; }
function signed(x, d) {
  if (!num(x)) return null;
  const abs = Math.abs(x).toFixed(d);
  if (x > 0) return "+" + abs;
  if (x < 0) return "-" + abs;
  return abs;
}
function sci2(x) {
  if (!num(x)) return null;
  if (x === 0) return "0";
  return x.toExponential(2).replace("e+", "e");
}
function sciSigned(x) {
  if (!num(x)) return null;
  return x === 0 ? "0" : (x > 0 ? "+" : "") + x.toExponential(2).replace("e+", "e");
}
function formatPeak(x) {
  if (!num(x)) return null;
  const ax = Math.abs(x);
  if (ax === 0) return "0";
  if (ax >= 0.1 && ax < 10000) return x.toFixed(1);
  return sci2(x);
}
function count(x) {
  if (!num(x)) return null;
  if (Math.abs(x) >= 1e9) return (x / 1e9).toFixed(2) + "G";
  if (Math.abs(x) >= 1e6) return (x / 1e6).toFixed(1) + "M";
  if (Math.abs(x) >= 1e3) return (x / 1e3).toFixed(1) + "k";
  return String(x);
}
function caseScheduling(c) {
  const s = get(c, "scheduling");
  return s === "wf" || s === "mk" ? s : null;
}
function caseSceneId(c) {
  return get(c, "scene_id") || get(c, "id") || "";
}
function caseTraversal(c) {
  const rq = get(c, "ray_query");
  if (rq === true) return "ray-query";
  if (rq === false) return "traverse";
  return null;
}
function runModes(run) {
  if (!run) return [];
  const present = new Set(run.cases.map(caseScheduling).filter(Boolean));
  return ["wf", "mk"].filter((m) => present.has(m));
}
function hasBothModes(run) {
  return runModes(run).length === 2;
}
function geomeanDeltaPct(deltas) {
  return (Math.exp(deltas.reduce((s, d) => s + Math.log(1 + d / 100), 0) / deltas.length) - 1) * 100;
}
function medianOf(xs) {
  const s = [...xs].sort((a, b) => a - b);
  const m = Math.floor(s.length / 2);
  return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
}
function throughputDeltaPct(ancMpaths, candMpaths, timeDeltaPct) {
  if (num(ancMpaths) && ancMpaths > 0 && num(candMpaths) && candMpaths > 0) {
    return (candMpaths / ancMpaths - 1) * 100;
  }
  if (num(timeDeltaPct) && 1 + timeDeltaPct / 100 > 0) {
    return (1 / (1 + timeDeltaPct / 100) - 1) * 100;
  }
  return undefined;
}
function pairedThroughputDeltaPct(t) {
  if (!t) return undefined;
  const blocks = t.blocks;
  if (Array.isArray(blocks) && blocks.length) {
    const ds = blocks.map((b) => blockThroughput(b).tpDelta).filter(num);
    if (ds.length === blocks.length) return medianOf(ds);
  }
  return throughputDeltaPct(t.anchor_mpaths_per_second, t.candidate_mpaths_per_second, t.delta_pct);
}
function blockThroughput(b) {
  const aMs = num(b.a1_ms) && num(b.a2_ms) ? (b.a1_ms + b.a2_ms) / 2 : null;
  const bMs = num(b.b1_ms) && num(b.b2_ms) ? (b.b1_ms + b.b2_ms) / 2 : null;
  const aPaths = num(b.a1_paths) && num(b.a2_paths) ? b.a1_paths + b.a2_paths : null;
  const bPaths = num(b.b1_paths) && num(b.b2_paths) ? b.b1_paths + b.b2_paths : null;
  const ancMpaths = aMs && aMs > 0 && aPaths && aPaths > 0 ? aPaths / (aMs * 2000) : null;
  const candMpaths = bMs && bMs > 0 && bPaths && bPaths > 0 ? bPaths / (bMs * 2000) : null;
  let tpRatio = null;
  if (ancMpaths && candMpaths) tpRatio = candMpaths / ancMpaths;
  else if (num(b.ratio) && b.ratio > 0) tpRatio = 1 / b.ratio;
  const tpDelta = num(tpRatio) ? (tpRatio - 1) * 100 : null;
  return { ancMs: aMs, candMs: bMs, ancMpaths, candMpaths, tpRatio, tpDelta };
}
function throughputInterval(t) {
  if (!t) return { low: undefined, high: undefined };
  const blocks = t.blocks;
  if (Array.isArray(blocks) && blocks.length) {
    const ds = blocks.map((b) => blockThroughput(b).tpDelta).filter(num);
    if (ds.length === blocks.length) return { low: Math.min(...ds), high: Math.max(...ds) };
  }
  if (num(t.ci_low_pct) && num(t.ci_high_pct) && 1 + t.ci_low_pct / 100 > 0 && 1 + t.ci_high_pct / 100 > 0) {
    return {
      low: (1 / (1 + t.ci_high_pct / 100) - 1) * 100,
      high: (1 / (1 + t.ci_low_pct / 100) - 1) * 100,
    };
  }
  return { low: undefined, high: undefined };
}
function formatRangePct(deltas) {
  return deltas.length > 1 ? `${signed(Math.min(...deltas), 2)}% to ${signed(Math.max(...deltas), 2)}%` : null;
}
function cell(text, cls, title) {
  const t = title ? ` title="${esc(title)}"` : "";
  if (text === null || text === undefined) return `<td class="n na${cls ? " " + cls : ""}"${t}>&mdash;</td>`;
  return `<td class="n${cls ? " " + cls : ""}"${t}>${esc(text)}</td>`;
}
function runById(id) { return RUNS.find((r) => r.run_id === id) || null; }
function caseIn(run, id) { return run ? run.cases.find((c) => c.id === id) || null : null; }
function fileUrl(run, rel) {
  if (!run || typeof rel !== "string" || rel === "") return null;
  return DATA.bases[run.run_id] + "/" + rel.split("/").map((seg) => encodeURIComponent(seg).replace(/%40/g, "@")).join("/");
}
function runLabel(r) {
  const tag = r.tag || r.mode || "run";
  const verdict = r.overall_verdict || "?";
  const sha = get(r, "git", "short_sha") || "?";
  const dirty = get(r, "git", "dirty") ? "+dirty" : "";
  const when = String(r.created_at).slice(5, 16).replace("T", " ") + "Z";
  return `${when} · ${verdict} · ${sha}${dirty} · ${tag}`;
}
function shortRun(r) {
  const when = String(r.created_at).slice(5, 16).replace("T", " ") + "Z";
  return `${when} · ${r.tag || get(r, "git", "short_sha") || r.run_id}`;
}
function envKey(r, c) { return JSON.stringify(ENV_FIELDS.map(([, f]) => f(r, c) ?? null)); }
function pill(v, quiet) {
  const cls = RANK[v] === undefined ? "none" : v;
  return `<span class="pill ${cls}${quiet && v === "PASS" ? " quiet" : ""}">${esc(v || "none")}</span>`;
}
function modeBadge(m) {
  if (!m) return "";
  return `<span class="modebadge ${m}">${m.toUpperCase()}</span>`;
}
function primaryImageMetrics(c) {
  const img = c.image || {};
  if (nonEmpty(img.reference_metrics)) return img.reference_metrics;
  if (nonEmpty(img.anchor_metrics)) return img.anchor_metrics;
  return img.candidate_metrics || {};
}
function isAdaptivePathShifted(c) {
  return (c.reasons || []).includes("adaptive_path_delta") || (c.warnings || []).some((w) => w.startsWith("adaptive_path_delta:"));
}
function candidatePathsOf(c) {
  const blocks = get(c, "timing", "blocks");
  if (Array.isArray(blocks) && blocks.length) {
    let sum = 0, n = 0;
    for (const b of blocks) {
      if (num(b.b1_paths) && num(b.b2_paths)) { sum += (b.b1_paths + b.b2_paths) / 2; n += 1; }
    }
    if (n) return sum / n;
  }
  const total = get(c, "timing", "candidate_total_paths");
  return num(total) && total > 0 ? total : null;
}
function isVsNoisy(c, vsRun) {
  const vc = caseIn(vsRun, c.id);
  return c.verdict === "NOISY" || Boolean(vc && vc.verdict === "NOISY");
}
function isVsPathShifted(run, c, vsRun) {
  if (!vsRun) return isAdaptivePathShifted(c);
  const vc = caseIn(vsRun, c.id);
  if (isAdaptivePathShifted(c) || (vc && isAdaptivePathShifted(vc))) return true;
  const cp = candidatePathsOf(c), vp = vc ? candidatePathsOf(vc) : null;
  const maxPct = get(run, "policy", "adaptive_path_warn_pct");
  if (num(cp) && num(vp) && vp > 0 && num(maxPct)) {
    if (Math.abs((cp / vp - 1) * 100) >= maxPct) return true;
  }
  return false;
}
function hasImageFailure(c) {
  return (c.reasons || []).some((rs) => IMAGE_FAIL_REASONS.has(rs));
}
function isTimingFail(c) {
  const rs = new Set(c.reasons || []);
  return rs.has("timing_regression_unconditional") || rs.has("timing_regression");
}
function isTimingReg(c, policy) {
  const rs = new Set(c.reasons || []);
  if (isTimingFail(c) || rs.has("timing_warn")) return true;
  const tpDelta = pairedThroughputDeltaPct(c.timing);
  return num(policy && policy.warn_pct) && num(tpDelta) && tpDelta <= -policy.warn_pct;
}
function timingDeltaClass(c) {
  if (isAdaptivePathShifted(c)) return "invalid";
  const reasons = new Set(c.reasons || []);
  if (reasons.has("timing_regression_unconditional") || reasons.has("timing_regression")) return "fail";
  if (reasons.has("timing_spread_noisy") || reasons.has("gpu_throttled")) return "noisy";
  if (reasons.has("timing_warn")) return "warn";
  if (c.verdict === "PASS" && c.improved) return "pass";
  const iv = throughputInterval(c.timing);
  if (num(iv.low) && num(iv.high) && (iv.low > 0 || iv.high < 0)) return "subtle";
  return "";
}
function isIdenticalToAnchor(c) {
  const am = get(c, "image", "anchor_metrics");
  return nonEmpty(am) && am.mae === 0 && am.rmse === 0 && am.max_error === 0;
}
function compilerChecksOfCase(c) {
  const cand = get(c, "compiler", "candidate") || {};
  const anc = get(c, "compiler", "anchor") || {};
  const rp = cand.raygen_properties || {};
  const arp = anc.raygen_properties || {};
  return [
    ["regs", rp.register_count, arp.register_count, ""],
    ["stack", rp.continuation_stack_bytes, arp.continuation_stack_bytes, " B"],
    ["spills", rp.continuation_spills_bytes, arp.continuation_spills_bytes, " B"],
    ["direct", rp.direct_stack_bytes, arp.direct_stack_bytes, " B"],
    ["shader", cand.max_shader_direct_stack_bytes, anc.max_shader_direct_stack_bytes, " B"],
  ];
}
function compilerRegressionsOfCase(c) {
  return compilerChecksOfCase(c).filter(([, v, av]) => num(v) && num(av) && v > av);
}
function hasCompilerChange(c) {
  return compilerChecksOfCase(c).some(([, v, av]) => num(v) && num(av) && v !== av);
}
function mergedIssues(c) {
  const warnList = c.warnings || [];
  return [
    ...(c.reasons || []).filter((rs) => !warnList.some((w) => w === rs || w.startsWith(rs + ":"))),
    ...warnList,
  ];
}
function parseAdaptivePathDelta(c, item) {
  const pd = get(c, "timing", "path_delta_pct");
  return num(pd) ? pd : parseFloat(item.split(":")[1]);
}
function formatRowTags(c) {
  const raw = mergedIssues(c);
  const out = [];
  const hasThrottle = raw.some((item) => item === "gpu_throttled" || item.startsWith("gpu_throttled:"));
  for (const item of raw) {
    const key = item.split(":")[0].trim();
    if (
      key === "timing_regression_unconditional" ||
      key === "timing_regression" ||
      key === "timing_warn" ||
      key === "compiler_regression" ||
      key === "non_finite_pixels"
    ) {
      continue;
    } else if (key === "image_threshold_exceeded") {
      if (isIdenticalToAnchor(c)) out.push("same as anchor");
    } else if (key === "timing_spread_noisy") {
      if (!hasThrottle) out.push("high spread");
    } else if (key === "gpu_throttled") {
      out.push("throttled");
    } else if (key === "missing_output_image") {
      out.push("no output");
    } else if (key === "subprocess_failed") {
      out.push("process failed");
    } else if (key === "missing_render_stats") {
      out.push("no timing");
    } else if (key === "missing_compiler_stats") {
      out.push("no compiler stats");
    } else if (key === "telemetry_unavailable") {
      out.push("no telemetry");
    } else if (key === "low_block_count") {
      out.push("low blocks");
    } else if (key === "negative_pixels") {
      out.push("neg pixels");
    } else if (key === "metric_error") {
      out.push("metric error");
    } else if (key === "adaptive_path_delta") {
      const pd = parseAdaptivePathDelta(c, item);
      out.push(num(pd) ? `paths ${signed(pd, 0)}%` : "paths changed");
    } else {
      out.push(key.replace(/_/g, " "));
    }
  }
  return [...new Set(out)];
}
function formatReasonsFull(run, c) {
  const policy = run.policy || {};
  const t = c.timing || {};
  const out = [];
  const tpDelta = pairedThroughputDeltaPct(t);
  for (const item of mergedIssues(c)) {
    const key = item.split(":")[0].trim();
    if (key === "timing_regression_unconditional" || key === "timing_regression") {
      out.push(num(tpDelta) ? `slower (${signed(tpDelta, 2)}%)` : "slower");
    } else if (key === "timing_warn") {
      out.push(num(tpDelta) ? `slow warn (${signed(tpDelta, 2)}%)` : "slow warn");
    } else if (key === "timing_spread_noisy") {
      out.push(num(t.spread_pct) && num(policy.max_spread_pct)
        ? `spread ${t.spread_pct.toFixed(2)}% >= ${policy.max_spread_pct}%`
        : "spread above limit");
    } else if (key === "gpu_throttled") {
      out.push("GPU throttled");
    } else if (key === "compiler_regression") {
      out.push("compiler: " + compilerRegressionsOfCase(c).map(([lbl, v, av, u]) => `${lbl} ${av} → ${v}${u}`).join(", "));
    } else if (key === "image_threshold_exceeded") {
      out.push(isIdenticalToAnchor(c) ? "image error (same as anchor)" : "image error over limit");
    } else if (key === "non_finite_pixels") {
      out.push("NaN/Inf pixels");
    } else if (key === "negative_pixels") {
      out.push("negative pixel values");
    } else if (key === "missing_output_image") {
      out.push("missing output image");
    } else if (key === "subprocess_failed") {
      out.push("render process failed");
    } else if (key === "missing_render_stats") {
      out.push("missing render timing");
    } else if (key === "missing_compiler_stats") {
      out.push("missing compiler stats");
    } else if (key === "telemetry_unavailable") {
      out.push("GPU telemetry unavailable");
    } else if (key === "low_block_count") {
      out.push("fewer than 3 ABBA blocks");
    } else if (key === "metric_error") {
      out.push("image metric error");
    } else if (key === "adaptive_path_delta") {
      const pd = parseAdaptivePathDelta(c, item);
      out.push(num(pd) ? `adaptive paths ${signed(pd, 2)}%` : "adaptive paths changed");
    } else {
      out.push(key.replace(/_/g, " "));
    }
  }
  return [...new Set(out)];
}

//

function readHash() {
  const p = new URLSearchParams(location.hash.slice(1));
  state.run = runById(p.get("run")) ? p.get("run") : RUNS.length ? RUNS[0].run_id : null;
  state.vs = p.get("vs") && p.get("vs") !== state.run && runById(p.get("vs")) ? p.get("vs") : null;
  const m = p.get("mode");
  state.mode = m === "wf" || m === "mk" ? m : "ALL";
  state.selected = p.get("case");
  state.open = Boolean(state.selected && p.get("open") === "1");
}
function writeHash() {
  const p = new URLSearchParams();
  if (state.run) p.set("run", state.run);
  if (state.vs) p.set("vs", state.vs);
  if (state.mode !== "ALL") p.set("mode", state.mode);
  if (state.selected) p.set("case", state.selected);
  if (state.open) p.set("open", "1");
  history.replaceState(null, "", "#" + p.toString());
}

//

function buildWfMkMap(rows) {
  const byScene = new Map();
  for (const r of rows) {
    if (!r.mode) continue;
    let entry = byScene.get(r.sceneId);
    if (!entry) { entry = {}; byScene.set(r.sceneId, entry); }
    entry[r.mode] = r;
  }
  const ratios = new Map();
  for (const [sceneId, pair] of byScene) {
    if (pair.wf && pair.mk && num(pair.wf.candMpaths) && num(pair.mk.candMpaths) && pair.mk.candMpaths > 0) {
      const uncertain = pair.wf.c.verdict === "NOISY" || pair.mk.c.verdict === "NOISY" ||
        isAdaptivePathShifted(pair.wf.c) || isAdaptivePathShifted(pair.mk.c);
      ratios.set(sceneId, {
        ratio: pair.wf.candMpaths / pair.mk.candMpaths,
        wfMp: pair.wf.candMpaths,
        mkMp: pair.mk.candMpaths,
        uncertain,
      });
    }
  }
  return ratios;
}
function model(run, c, vsRun) {
  const t = c.timing || {};
  const cand = get(c, "compiler", "candidate") || {};
  const ancComp = get(c, "compiler", "anchor") || {};
  const rp = cand.raygen_properties || {};
  const arp = ancComp.raygen_properties || {};
  const img = c.image || {};
  const metricsVs = nonEmpty(img.reference_metrics) ? "reference" : nonEmpty(img.anchor_metrics) ? "anchor" : null;
  const m = metricsVs ? img[metricsVs + "_metrics"] : {};
  const counts = primaryImageMetrics(c);
  const thr = img.reference_thresholds || {};
  const vsCase = caseIn(vsRun, c.id);
  const vsMs = get(vsCase, "timing", "candidate_median_ms");
  const vsMpaths = get(vsCase, "timing", "candidate_mpaths_per_second");
  const candMs = t.candidate_median_ms;
  const candMpaths = t.candidate_mpaths_per_second;
  const ancMpaths = vsRun ? vsMpaths : t.anchor_mpaths_per_second;
  const vsTimeDelta = vsRun && num(vsMs) && num(candMs) && vsMs > 0 ? (candMs / vsMs - 1) * 100 : undefined;
  const delta = vsRun
    ? throughputDeltaPct(ancMpaths, candMpaths, vsTimeDelta)
    : pairedThroughputDeltaPct(t);
  const tpInt = vsRun ? { low: undefined, high: undefined } : throughputInterval(t);

  let limitRatio = null, limitMetric = null;
  if (metricsVs === "reference") {
    const maeRatio = num(m.mae) && num(thr.mae) && thr.mae > 0 ? m.mae / thr.mae : null;
    const rmseRatio = num(m.rmse) && num(thr.rmse) && thr.rmse > 0 ? m.rmse / thr.rmse : null;
    const maeBreach = maeRatio !== null && maeRatio > 1.0;
    const rmseBreach = rmseRatio !== null && rmseRatio > 1.0;
    if (maeBreach && (!rmseBreach || maeRatio > rmseRatio)) {
      limitRatio = maeRatio;
      limitMetric = "MAE";
    } else if (rmseRatio !== null) {
      limitRatio = rmseRatio;
      limitMetric = "RMSE";
    } else if (maeRatio !== null) {
      limitRatio = maeRatio;
      limitMetric = "MAE";
    }
  }
  const nan = counts.nan_count || 0, inf = counts.inf_count || 0;
  let imgRank = undefined;
  if (nan || inf) imgRank = 1e9 + nan + inf;
  else if (limitRatio !== null) imgRank = 1000 + limitRatio;
  else if (num(m.rmse)) imgRank = m.rmse;

  return {
    c, id: c.id, sceneId: caseSceneId(c), mode: caseScheduling(c),
    verdict: RANK[c.verdict] ?? 4,
    anchorMs: vsRun ? vsMs : t.anchor_median_ms, candMs,
    ancMpaths, candMpaths, delta,
    spread: vsRun ? undefined : t.spread_pct,
    tpLow: tpInt.low, tpHigh: tpInt.high,
    regs: rp.register_count, ancRegs: arp.register_count,
    css: rp.continuation_stack_bytes, ancCss: arp.continuation_stack_bytes,
    spills: rp.continuation_spills_bytes, ancSpills: arp.continuation_spills_bytes,
    direct: rp.direct_stack_bytes, ancDirect: arp.direct_stack_bytes,
    dss: cand.max_shader_direct_stack_bytes, ancDss: ancComp.max_shader_direct_stack_bytes,
    compileMs: get(cand, "compile_stats", "wall_ms"),
    metricsVs, mae: m.mae, rmse: m.rmse, relmse: m.relmse, bias: m.mean_bias,
    limitRatio, limitMetric, imgRank, nan, inf, wfMk: undefined,
  };
}
function ascMissingLast(x, y) {
  const nx = num(x), ny = num(y);
  if (nx && ny) return x - y;
  return nx ? -1 : ny ? 1 : 0;
}
function descMissingLast(x, y) {
  const nx = num(x), ny = num(y);
  if (nx && ny) return y - x;
  return nx ? -1 : ny ? 1 : 0;
}
function byId(a, b) { return a.id < b.id ? -1 : a.id > b.id ? 1 : 0; }
function byScene(a, b) { return a.sceneId < b.sceneId ? -1 : a.sceneId > b.sceneId ? 1 : 0; }
function sortRows(run, rows, paired) {
  if (state.sort) {
    const { key, dir } = state.sort;
    rows.sort((a, b) => {
      if (key === "id") return dir * (byScene(a, b) || byId(a, b));
      if (key === "mode") return dir * ((MODE_ORDER[a.mode] ?? 2) - (MODE_ORDER[b.mode] ?? 2)) || byScene(a, b);
      const x = a[key], y = b[key], nx = num(x), ny = num(y);
      if (nx && ny && x !== y) return dir * (x - y);
      if (nx !== ny) return nx ? -1 : 1;
      return byScene(a, b) || byId(a, b);
    });
    return rows;
  }
  if (!paired) {
    if (run.mode === "abba" && !state.vs) {
      rows.sort((a, b) => a.verdict - b.verdict || ascMissingLast(a.delta, b.delta) || byScene(a, b) || byId(a, b));
    } else {
      rows.sort((a, b) => a.verdict - b.verdict || descMissingLast(a.imgRank, b.imgRank) || byScene(a, b) || byId(a, b));
    }
    return rows;
  }
  const groups = new Map();
  for (const r of rows) {
    let g = groups.get(r.sceneId);
    if (!g) { g = []; groups.set(r.sceneId, g); }
    g.push(r);
  }
  const groupList = [...groups.entries()].map(([sceneId, list]) => {
    list.sort((a, b) => (MODE_ORDER[a.mode] ?? 2) - (MODE_ORDER[b.mode] ?? 2) || byId(a, b));
    const worstVerdict = Math.min(...list.map((r) => r.verdict));
    const deltas = list.map((r) => r.delta).filter(num);
    const worstDelta = deltas.length ? Math.min(...deltas) : undefined;
    const ranks = list.map((r) => r.imgRank).filter(num);
    const worstRank = ranks.length ? Math.max(...ranks) : undefined;
    return { sceneId, list, worstVerdict, worstDelta, worstRank };
  });
  groupList.sort((a, b) => {
    if (a.worstVerdict !== b.worstVerdict) return a.worstVerdict - b.worstVerdict;
    if (run.mode === "abba" && !state.vs) {
      const d = ascMissingLast(a.worstDelta, b.worstDelta);
      if (d !== 0) return d;
    } else {
      const d = descMissingLast(a.worstRank, b.worstRank);
      if (d !== 0) return d;
    }
    return a.sceneId < b.sceneId ? -1 : a.sceneId > b.sceneId ? 1 : 0;
  });
  const out = [];
  for (const g of groupList) {
    g.list.forEach((r, idx) => {
      r.pairPos = g.list.length > 1 ? (idx === 0 ? "first" : "second") : null;
      out.push(r);
    });
  }
  return out;
}
function isNoteworthy(r) {
  return r.c.verdict !== "PASS" || Boolean(r.c.improved) || hasCompilerChange(r.c);
}
function matches(r) {
  if (state.mode !== "ALL" && r.mode !== state.mode) return false;
  if (state.filter !== "ALL" && r.c.verdict !== state.filter) return false;
  if (state.hideUnchanged && !isNoteworthy(r)) return false;
  if (!state.query) return true;
  const hay = [r.id, r.sceneId, r.mode || "", r.c.scene, ...(r.c.reasons || []), ...(r.c.warnings || [])].join(" ").toLowerCase();
  return hay.includes(state.query.toLowerCase());
}

//

function trendPoints(id) {
  if (trendCache.has(id)) return trendCache.get(id);
  const pts = [];
  for (let i = RUNS.length - 1; i >= 0; i--) {
    const run = RUNS[i];
    const c = caseIn(run, id);
    const t = get(c, "timing");
    const mpaths = get(t, "candidate_mpaths_per_second");
    const ms = get(t, "candidate_median_ms");
    if (!num(mpaths) && !num(ms)) continue;
    const anchorMpaths = get(t, "anchor_mpaths_per_second");
    const delta = pairedThroughputDeltaPct(t);
    pts.push({
      run,
      mpaths,
      anchorMpaths,
      ms,
      anchorMs: get(t, "anchor_median_ms"),
      delta,
      invalid: isAdaptivePathShifted(c),
      key: envKey(run, c),
    });
  }
  trendCache.set(id, pts);
  return pts;
}
function segments(pts) {
  const segs = [];
  pts.forEach((p, i) => {
    if (i === 0 || p.key !== pts[i - 1].key) segs.push([]);
    segs[segs.length - 1].push(i);
  });
  return segs;
}
function changedFields(a, b) {
  const x = JSON.parse(a), y = JSON.parse(b);
  return ENV_FIELDS.map(([name], i) => (x[i] === y[i] ? null : name)).filter(Boolean);
}
function sparkline(pts, runId) {
  const W = 54, H = 18, P = 3;
  const allDelta = pts.every((p) => num(p.delta));
  let vals;
  if (allDelta) {
    vals = pts.map((p) => p.delta);
  } else if (pts.every((p) => num(p.mpaths) && p.mpaths > 0)) {
    const sorted = [...pts.map((p) => p.mpaths)].sort((a, b) => a - b);
    const med = sorted[Math.floor(sorted.length / 2)] || 1;
    vals = pts.map((p) => (p.mpaths / med - 1) * 100);
  } else {
    const sorted = [...pts.map((p) => p.ms)].filter(num).sort((a, b) => a - b);
    const med = sorted[Math.floor(sorted.length / 2)] || 1;
    vals = pts.map((p) => (num(p.ms) && p.ms > 0 ? (med / p.ms - 1) * 100 : 0));
  }
  const validVals = pts.map((p, i) => (p.invalid ? null : vals[i])).filter(num);
  const bound = Math.max(5, ...(validVals.length ? validVals : vals).map((v) => Math.abs(v)));
  const x = (i) => P + (i * (W - 2 * P)) / (pts.length - 1);
  const y = (v) => H / 2 - (Math.max(-bound, Math.min(bound, v)) / bound) * (H / 2 - P);
  let out = `<line x1="${P}" y1="${(H / 2).toFixed(1)}" x2="${W - P}" y2="${(H / 2).toFixed(1)}" stroke="#27272c" stroke-dasharray="2 2"/>`;
  const segs = segments(pts);
  segs.forEach((s, k) => {
    if (k > 0) {
      const bx = (x(s[0] - 1) + x(s[0])) / 2;
      out += `<line x1="${bx.toFixed(1)}" y1="1" x2="${bx.toFixed(1)}" y2="${H - 1}" stroke="#76767f" stroke-dasharray="2 2"/>`;
    }
    const validRuns = [];
    for (const i of s) {
      if (pts[i].invalid) {
        out += `<circle cx="${x(i).toFixed(1)}" cy="${y(vals[i]).toFixed(1)}" r="2" fill="#111113" stroke="#76767f" stroke-width="1.2"/>`;
      } else {
        if (!validRuns.length || validRuns[validRuns.length - 1][validRuns[validRuns.length - 1].length - 1] !== i - 1) validRuns.push([]);
        validRuns[validRuns.length - 1].push(i);
      }
    }
    for (const vr of validRuns) {
      if (vr.length > 1) out += `<polyline fill="none" stroke="#a1a1aa" stroke-width="1.2" points="${vr.map((i) => `${x(i).toFixed(1)},${y(vals[i]).toFixed(1)}`).join(" ")}"/>`;
      else out += `<circle cx="${x(vr[0]).toFixed(1)}" cy="${y(vals[vr[0]]).toFixed(1)}" r="1.4" fill="#a1a1aa"/>`;
    }
  });
  const cur = pts.findIndex((p) => p.run.run_id === runId);
  if (cur >= 0 && !pts[cur].invalid) out += `<circle cx="${x(cur).toFixed(1)}" cy="${y(vals[cur]).toFixed(1)}" r="2" fill="#e6e6e9"/>`;
  const lo = Math.min(...(validVals.length ? validVals : vals)), hi = Math.max(...(validVals.length ? validVals : vals));
  const title = `${pts.length} runs, ${signed(lo, 2)}% to ${signed(hi, 2)}% throughput (up = faster, scale ±${bound.toFixed(0)}%, hollow = path count changed)`;
  return `<svg width="${W}" height="${H}" viewBox="0 0 ${W} ${H}" role="img"><title>${esc(title)}</title>${out}</svg>`;
}
function trendChart(pts, runId, useMpaths) {
  const W = 920, H = 160, L = 58, R = 14, T = 18, B = 22;
  const valOf = (p) => (useMpaths ? p.mpaths : p.ms);
  const ancOf = (p) => (useMpaths ? p.anchorMpaths : p.anchorMs);
  const unit = useMpaths ? "Mpaths/s" : "ms";
  const plotPts = pts.filter((p) => num(valOf(p)));
  if (plotPts.length < 2) return "";
  const vals = plotPts.flatMap((p) => [valOf(p), ancOf(p)]).filter(num);
  let lo = Math.min(...vals), hi = Math.max(...vals);
  const center = (lo + hi) / 2;
  const minHalf = Math.max(center * 0.05, 0.5);
  if ((hi - lo) / 2 < minHalf) { lo = center - minHalf; hi = center + minHalf; }
  else { const pad = (hi - lo) * 0.08; lo -= pad; hi += pad; }
  const mid = (lo + hi) / 2;
  const x = (i) => L + (i * (W - L - R)) / (plotPts.length - 1);
  const y = (v) => T + (1 - (v - lo) / (hi - lo)) * (H - T - B);
  let out = `<line x1="${L}" y1="${T}" x2="${L}" y2="${H - B}" stroke="#27272c"/>` +
    `<line x1="${L}" y1="${H - B}" x2="${W - R}" y2="${H - B}" stroke="#27272c"/>` +
    `<line x1="${L}" y1="${y(mid).toFixed(1)}" x2="${W - R}" y2="${y(mid).toFixed(1)}" stroke="#1f1f24"/>`;
  out += `<text x="${L - 6}" y="${T + 4}" text-anchor="end">${hi.toFixed(1)}</text>` +
    `<text x="${L - 6}" y="${(y(mid) + 3).toFixed(1)}" text-anchor="end">${mid.toFixed(1)}</text>` +
    `<text x="${L - 6}" y="${H - B}" text-anchor="end">${lo.toFixed(1)}</text>`;
  const segs = segments(plotPts);
  let lastLabelX = -Infinity;
  segs.forEach((s, k) => {
    if (k > 0) {
      const bxNum = (x(s[0] - 1) + x(s[0])) / 2;
      const bx = bxNum.toFixed(1);
      const what = changedFields(plotPts[s[0] - 1].key, plotPts[s[0]].key).join(", ");
      const rightEdge = bxNum > W - 150;
      out += `<line x1="${bx}" y1="${T - 4}" x2="${bx}" y2="${H - B}" stroke="#76767f" stroke-dasharray="3 3"/>`;
      if (bxNum - lastLabelX >= 95) {
        out += `<text x="${(rightEdge ? bxNum - 3 : bxNum + 3).toFixed(1)}" y="${T - 6}" text-anchor="${rightEdge ? "end" : "start"}">${esc(what)} changed</text>`;
        lastLabelX = bxNum;
      }
    }
    const anchors = s.filter((i) => num(ancOf(plotPts[i])));
    if (anchors.length > 1) out += `<polyline fill="none" stroke="#76767f" stroke-dasharray="4 3" points="${anchors.map((i) => `${x(i).toFixed(1)},${y(ancOf(plotPts[i])).toFixed(1)}`).join(" ")}"/>`;
    if (s.length > 1) out += `<polyline fill="none" stroke="#a1a1aa" points="${s.map((i) => `${x(i).toFixed(1)},${y(valOf(plotPts[i])).toFixed(1)}`).join(" ")}"/>`;
  });
  plotPts.forEach((p, i) => {
    const cur = p.run.run_id === runId;
    const v = valOf(p), av = ancOf(p);
    const d = num(p.delta) ? `, ${signed(p.delta, 2)}%` : "";
    const a = num(av) ? `, anchor ${av.toFixed(1)} ${unit}` : "";
    const msNote = useMpaths && num(p.ms) ? ` (${p.ms.toFixed(1)} ms)` : "";
    const invNote = p.invalid ? " (path count changed)" : "";
    const fill = p.invalid ? "#111113" : (cur ? "#e6e6e9" : "#a1a1aa");
    const stroke = p.invalid ? ` stroke="${cur ? "#e6e6e9" : "#76767f"}" stroke-width="1.4"` : "";
    out += `<circle cx="${x(i).toFixed(1)}" cy="${y(v).toFixed(1)}" r="${cur ? 3.5 : 2.2}" fill="${fill}"${stroke}><title>${esc(`${shortRun(p.run)}: ${v.toFixed(1)} ${unit}${msNote}${a}${d}${invNote}`)}</title></circle>`;
  });
  const firstAt = String(plotPts[0].run.created_at), lastAt = String(plotPts[plotPts.length - 1].run.created_at);
  const sameDay = firstAt.slice(0, 10) === lastAt.slice(0, 10);
  const firstLbl = sameDay ? firstAt.slice(0, 16).replace("T", " ") + "Z" : firstAt.slice(0, 10);
  const lastLbl = sameDay ? lastAt.slice(11, 16) + "Z" : lastAt.slice(0, 10);
  out += `<text x="${L}" y="${H - 5}">${esc(firstLbl)}</text>`;
  out += `<text x="${W - R}" y="${H - 5}" text-anchor="end">${esc(lastLbl)}</text>`;
  return `<svg class="trendbig" width="100%" viewBox="0 0 ${W} ${H}" style="max-width:100%" role="img">${out}</svg>`;
}

//

function runTraversalKey(run) {
  const ts = [...new Set(run.cases.map(caseTraversal).filter(Boolean))].sort();
  return ts.length ? ts.join("+") : null;
}
function renderHeader(run) {
  const head = $("head");
  if (!run) {
    head.innerHTML = `<span class="title">FLux Benchmarks</span><span id="env">0 runs</span>`;
    return;
  }
  const runOpts = RUNS.map((r) => `<option value="${esc(r.run_id)}">${esc(runLabel(r))}</option>`).join("");
  const vsOpts = RUNS.filter((r) => r.run_id !== state.run).map((r) => `<option value="${esc(r.run_id)}">${esc(shortRun(r))}</option>`).join("");
  const env = run.environment || {};
  const envText = [
    env.gpu_name,
    env.nvidia_driver_version && "driver " + env.nvidia_driver_version,
    env.cuda_version && "CUDA " + env.cuda_version,
    env.build_type,
  ].filter(Boolean).join(" · ");
  head.innerHTML = `<span class="title">FLux Benchmarks</span>` +
    `<label>Run <select id="run">${runOpts}</select></label>` +
    `<label title="Compare against another recorded run">vs <select id="vs" class="${state.vs ? "" : "is-anchor"}"><option value="">anchor</option>${vsOpts}</select></label>` +
    `<span id="env" title="${esc(envText)}">${esc(envText)}</span>` +
    `<button id="helpbtn" title="Shortcuts &amp; policy (?)">?</button>`;
  const p = run.policy || {};
  const pRows = [
    num(p.abba_blocks) && ["Blocks", `${p.abba_blocks}× ABBA`],
    num(p.warn_pct) && ["Warn", `≥ ${p.warn_pct}%`],
    num(p.fail_pct) && ["Fail", `≥ ${p.fail_pct}%`],
    num(p.max_spread_pct) && ["Max spread", `${p.max_spread_pct}%`],
    num(p.adaptive_path_warn_pct) && ["Path delta", `≥ ${p.adaptive_path_warn_pct}%`],
  ].filter(Boolean);
  $("helppolicywrap").hidden = !pRows.length;
  $("helppolicy").innerHTML = pRows.map(([k, v]) => `<tr><td>${esc(k)}</td><td>${esc(v)}</td></tr>`).join("");
  $("run").value = state.run;
  $("vs").value = state.vs || "";
  $("run").addEventListener("change", (e) => {
    state.run = e.target.value;
    if (state.vs === state.run) state.vs = null;
    state.filter = "ALL";
    state.mode = "ALL";
    state.hideUnchanged = false;
    $("hide").checked = false;
    view.key = "";
    renderAll();
  });
  $("vs").addEventListener("change", (e) => {
    state.vs = e.target.value || null;
    view.key = "";
    renderAll();
  });
  $("helpbtn").addEventListener("click", (e) => {
    e.stopPropagation();
    const h = $("help");
    h.hidden = !h.hidden;
    if (!h.hidden) {
      const r = $("helpbtn").getBoundingClientRect();
      h.style.top = Math.max(44, Math.ceil(r.bottom + 6)) + "px";
    }
  });
}
function statCell(label, valueHtml, cls, tip, subline, extraAttrs) {
  const sub = subline ? `<div class="subline">${esc(subline)}</div>` : "";
  return `<div class="stat${extraAttrs && extraAttrs.cls ? " " + extraAttrs.cls : ""}"${extraAttrs && extraAttrs.dataMode ? ` data-modecard="${extraAttrs.dataMode}"` : ""}${tip ? ` title="${esc(tip)}"` : ""}><div class="k">${label}</div><div class="v${cls ? " " + cls : ""}">${valueHtml}</div>${sub}</div>`;
}
function buildModeSummaryCard(label, modeKey, cases, run, vsRun) {
  const policy = run.policy || {};
  const dim = modeKey && state.mode !== "ALL" && state.mode !== modeKey;
  const attrs = modeKey ? { cls: `clickable${dim ? " dim" : ""}`, dataMode: modeKey } : null;
  const kHtml = modeKey ? `<span>${esc(label)}</span>${modeBadge(modeKey)}` : esc(label);

  if (vsRun) {
    const matched = cases.map((c) => ({
      c, m: model(run, c, vsRun), shifted: isVsPathShifted(run, c, vsRun), noisy: isVsNoisy(c, vsRun),
    })).filter((x) => num(x.m.delta));
    const noisyCount = matched.filter((x) => x.noisy).length;
    const shiftedCount = matched.filter((x) => !x.noisy && x.shifted).length;
    const trusted = matched.filter((x) => !x.noisy && !x.shifted);
    const ds = trusted.map((x) => x.m.delta);
    const excl = [];
    if (noisyCount) excl.push(`${noisyCount} noisy`);
    if (shiftedCount) excl.push(`${shiftedCount} path-changed`);
    const tip = excl.length
      ? `Unpaired throughput geomean of ${ds.length}/${matched.length} matched cases (excludes ${excl.join(", ")})`
      : `Unpaired throughput geomean of ${ds.length} matched cases`;
    const geo = ds.length ? geomeanDeltaPct(ds) : null;
    const warnPct = policy.warn_pct;
    let note = "";
    if (num(geo) && num(warnPct)) {
      if (Math.abs(geo) < warnPct) note = "within noise";
      else note = geo > 0 ? "faster" : "slower";
    }
    const valHtml = num(geo)
      ? `${esc(`${signed(geo, 2)}%`)}${note ? `<span class="note">${esc(note)}</span>` : ""}`
      : "&mdash;";
    return statCell(kHtml, valHtml, "big quiet", tip, formatRangePct(ds) || "", attrs);
  }

  const timedCases = cases.filter((c) => num(pairedThroughputDeltaPct(c.timing)));
  const noisyTimed = timedCases.filter((c) => c.verdict === "NOISY");
  const pathShifted = timedCases.filter((c) => c.verdict !== "NOISY" && isAdaptivePathShifted(c));
  const trustedCases = timedCases.filter((c) => c.verdict !== "NOISY" && !isAdaptivePathShifted(c));
  const deltas = trustedCases.map((c) => pairedThroughputDeltaPct(c.timing));
  const excl = [];
  if (noisyTimed.length) excl.push(`${noisyTimed.length} noisy`);
  if (pathShifted.length) excl.push(`${pathShifted.length} path-changed`);
  const tip = timedCases.length
    ? (excl.length
      ? `Throughput geomean of ${deltas.length}/${timedCases.length} timed cases (excludes ${excl.join(", ")})`
      : `Throughput geomean of ${deltas.length} timed cases`)
    : "No trusted paired timing";

  if (!deltas.length) {
    return statCell(kHtml, "&mdash;", "big quiet", tip, "", attrs);
  }

  const anyFail = trustedCases.some(isTimingFail);
  const regressed = trustedCases.filter((c) => isTimingReg(c, policy)).length;
  const improved = trustedCases.filter((c) => c.verdict === "PASS" && c.improved).length;

  const geo = geomeanDeltaPct(deltas);
  const minFast = num(policy.warn_pct) ? policy.warn_pct : 0;
  const hasSlowSignal = anyFail || regressed > 0;
  const hasFastSignal = improved > 0 && !hasSlowSignal && geo >= minFast && geo > 0;
  let heroCls = "quiet";
  let heroNote = "within noise";
  if (hasSlowSignal || hasFastSignal) {
    if (geo < 0 && hasSlowSignal) {
      heroCls = anyFail ? "fail" : "warn";
      heroNote = "slower";
    } else if (geo > 0 && hasFastSignal) {
      heroCls = "pass";
      heroNote = "faster";
    } else if (hasSlowSignal) {
      heroNote = "mixed";
    }
  }
  const valHtml = `${esc(`${signed(geo, 2)}%`)}<span class="note">${esc(heroNote)}</span>`;
  return statCell(kHtml, valHtml, `big ${heroCls}`, tip, formatRangePct(deltas) || "", attrs);
}
function formatIssueToken(countVal, label, cases, cls, showModes) {
  if (!countVal) return null;
  if (!showModes) return `<span class="${cls}">${countVal} ${esc(label)}</span>`;
  const ms = [...new Set(cases.map(caseScheduling).filter(Boolean))];
  const suffix = ms.length === 1 ? ` (${ms[0].toUpperCase()})` : "";
  return `<span class="${cls}">${countVal} ${esc(label)}${esc(suffix)}</span>`;
}
function compareEnvDiffs(run, vsRun) {
  const diffs = [];
  const checks = [
    ["GPU", get(run, "environment", "gpu_name"), get(vsRun, "environment", "gpu_name")],
    ["driver", get(run, "environment", "nvidia_driver_version"), get(vsRun, "environment", "nvidia_driver_version")],
    ["CUDA", get(run, "environment", "cuda_version"), get(vsRun, "environment", "cuda_version")],
    ["build", get(run, "environment", "build_type"), get(vsRun, "environment", "build_type")],
    ["traversal", runTraversalKey(run), runTraversalKey(vsRun)],
  ];
  for (const [lbl, a, b] of checks) {
    if (a && b && a !== b) diffs.push(`${lbl} differs`);
  }
  return diffs;
}
function renderCompareSummary(el, run, vsRun) {
  const git = run.git || {};
  const vsGit = vsRun.git || {};
  const pairHtml = `<b>${esc(git.short_sha || "?")}</b>${git.dirty ? ' <span class="warn">dirty</span>' : ""} vs <b>${esc(vsGit.short_sha || "?")}</b>${vsGit.dirty ? ' <span class="warn">dirty</span>' : ""} &middot; ${esc(shortRun(vsRun))}`;
  const dual = hasBothModes(run);
  const scoped = state.mode === "ALL" ? run.cases : run.cases.filter((c) => caseScheduling(c) === state.mode);
  const matched = scoped.map((c) => ({
    c, m: model(run, c, vsRun), noisy: isVsNoisy(c, vsRun), shifted: isVsPathShifted(run, c, vsRun),
  })).filter((x) => num(x.m.delta));
  const noisyCount = matched.filter((x) => x.noisy).length;
  const shiftedCount = matched.filter((x) => !x.noisy && x.shifted).length;
  const trustedCount = matched.length - noisyCount - shiftedCount;
  const excl = [];
  if (noisyCount) excl.push(`${noisyCount} noisy`);
  if (shiftedCount) excl.push(`${shiftedCount} path-changed`);
  const matchTip = excl.length
    ? `Trusted matched cases (excludes ${excl.join(", ")})`
    : `Trusted matched cases`;
  const envDiffs = compareEnvDiffs(run, vsRun);
  const envBadge = envDiffs.length ? ` <span class="warn" title="${esc(envDiffs.join(" · "))}">${esc(envDiffs.join(" · "))}</span>` : "";

  const cards = [];
  if (dual) {
    cards.push(buildModeSummaryCard("Wavefront", "wf", run.cases.filter((c) => caseScheduling(c) === "wf"), run, vsRun));
    cards.push(buildModeSummaryCard("Megakernel", "mk", run.cases.filter((c) => caseScheduling(c) === "mk"), run, vsRun));
    cards.push(statCell(state.mode === "ALL" ? "Matched" : `Matched (${state.mode.toUpperCase()})`, esc(`${trustedCount} / ${scoped.length}`), "", matchTip));
  } else {
    cards.push(buildModeSummaryCard("Throughput", null, run.cases, run, vsRun));
    cards.push(statCell("Matched", esc(`${trustedCount} / ${scoped.length}`), "", matchTip));
  }
  el.innerHTML = `<div class="toprow"><div class="pair"><span class="tag-aa">UNPAIRED</span><span title="${esc(`${git.sha || ""} ${git.branch || ""}`)}">${pairHtml}</span>${envBadge}</div></div>` +
    `<div class="stats${cards.length === 3 ? " three" : ""}">${cards.join("")}</div>`;
  bindModeCards(el);
}
function bindModeCards(el) {
  el.querySelectorAll("[data-modecard]").forEach((card) => {
    card.addEventListener("click", () => {
      const m = card.dataset.modecard;
      state.mode = state.mode === m ? "ALL" : m;
      renderAll();
    });
  });
}
function renderSummary(run) {
  const el = $("summary");
  if (!run) {
    el.innerHTML = `<div id="empty">0 runs in <code>${esc(DATA.store)}/runs</code>.</div>`;
    return;
  }
  const vsRun = runById(state.vs);
  if (vsRun) {
    renderCompareSummary(el, run, vsRun);
    return;
  }

  const dual = hasBothModes(run);
  const policy = run.policy || {};
  const git = run.git || {};
  const anchor = run.anchor;
  const pairHtml = anchor
    ? `<b>${esc(git.short_sha || "?")}</b>${git.dirty ? ' <span class="warn">dirty</span>' : ""} vs <b>${esc(anchor.short_sha || "?")}</b>${anchor.name ? " &middot; " + esc(anchor.name) : ""}`
    : `<b>${esc(git.short_sha || "?")}</b>${git.dirty ? ' <span class="warn">dirty</span>' : ""} &middot; ${esc(run.mode || "snapshot")}`;

  const scoped = dual && state.mode !== "ALL"
    ? run.cases.filter((c) => caseScheduling(c) === state.mode)
    : run.cases;
  const showModesOnIssues = dual && state.mode === "ALL";

  const trustedCases = scoped.filter((c) => num(pairedThroughputDeltaPct(c.timing)) && c.verdict !== "NOISY" && !isAdaptivePathShifted(c));
  const timingRegCases = trustedCases.filter((c) => isTimingReg(c, policy));
  const anyTimingFail = trustedCases.some(isTimingFail);
  const compilerCases = scoped.filter((c) => compilerRegressionsOfCase(c).length > 0);
  const imgFailCases = scoped.filter(hasImageFailure);
  const noisyCases = scoped.filter((c) => c.verdict === "NOISY");
  const pathShiftCases = scoped.filter((c) => c.verdict !== "NOISY" && isAdaptivePathShifted(c));
  const accounted = new Set([...timingRegCases, ...compilerCases, ...imgFailCases, ...noisyCases, ...pathShiftCases]);
  const otherIssueCases = scoped.filter((c) => c.verdict !== "PASS" && !accounted.has(c));
  const otherFail = otherIssueCases.some((c) => c.verdict === "FAIL");
  const improvedCases = scoped.filter((c) => c.verdict === "PASS" && c.improved);

  const issueTokens = [
    formatIssueToken(timingRegCases.length, "timing", timingRegCases, anyTimingFail ? "fail" : "warn", showModesOnIssues),
    formatIssueToken(compilerCases.length, "compiler", compilerCases, "warn", showModesOnIssues),
    formatIssueToken(imgFailCases.length, "image", imgFailCases, "fail", showModesOnIssues),
    formatIssueToken(pathShiftCases.length, "paths", pathShiftCases, "warn", showModesOnIssues),
    formatIssueToken(noisyCases.length, "noisy", noisyCases, "noisy", showModesOnIssues),
    formatIssueToken(otherIssueCases.length, "other", otherIssueCases, otherFail ? "fail" : "warn", showModesOnIssues),
    formatIssueToken(improvedCases.length, "faster", improvedCases, "pass", showModesOnIssues),
  ].filter(Boolean);

  const hasIssues = scoped.some((c) => c.verdict !== "PASS");
  const issueLabel = showModesOnIssues || !dual ? (hasIssues ? "Issues" : improvedCases.length ? "Improved" : "Issues")
    : `${hasIssues ? "Issues" : improvedCases.length ? "Improved" : "Issues"} (${state.mode.toUpperCase()})`;
  const issueCard = issueTokens.length
    ? statCell(issueLabel, issueTokens.join(""), "tokens")
    : statCell(issueLabel, `<span class="pass">None</span>`, "tokens", `${scoped.length} cases passed`);

  const cards = [];
  if (dual) {
    cards.push(buildModeSummaryCard("Wavefront", "wf", run.cases.filter((c) => caseScheduling(c) === "wf"), run, null));
    cards.push(buildModeSummaryCard("Megakernel", "mk", run.cases.filter((c) => caseScheduling(c) === "mk"), run, null));
    cards.push(issueCard);
  } else {
    const modes = runModes(run);
    const label = modes.length === 1 ? MODE_LABELS[modes[0]] : "Throughput";
    const timed = run.cases.filter((c) => num(pairedThroughputDeltaPct(c.timing)));
    if (timed.length) {
      cards.push(buildModeSummaryCard(label, null, run.cases, run, null));
    } else {
      cards.push(statCell("Cases", esc(`${run.cases.length}`), ""));
    }
    cards.push(issueCard);
  }

  const rerunCmd = (DATA.rerun_cmds || {})[run.run_id] || "";
  const allNoisyCount = run.cases.filter((c) => c.verdict === "NOISY").length;
  const rerunLabel = allNoisyCount ? `Rerun ${allNoisyCount} noisy` : "Copy rerun";
  const actionsHtml = rerunCmd
    ? `<div class="actions"><button id="copyrerun" title="${esc(rerunCmd)}">${esc(rerunLabel)}</button><span class="rstat" id="rerunstat"></span></div>`
    : "";

  el.innerHTML = `<div class="toprow"><div class="pair">${pill(run.overall_verdict)}<span title="${esc(`${git.sha || ""} ${git.branch || ""}`)}">${pairHtml}</span></div>${actionsHtml}</div>` +
    `<div class="stats${cards.length === 3 ? " three" : ""}">${cards.join("")}</div>`;
  bindModeCards(el);
  const copyBtn = $("copyrerun");
  if (copyBtn) {
    copyBtn.addEventListener("click", () => copyText(rerunCmd, (ok) => {
      const st = $("rerunstat");
      if (st) st.textContent = ok ? "Copied" : "Copy failed";
    }));
  }
}

//

function renderFilters(run, rows) {
  const dual = hasBothModes(run);
  if (dual) {
    const wfN = run.cases.filter((c) => caseScheduling(c) === "wf").length;
    const mkN = run.cases.filter((c) => caseScheduling(c) === "mk").length;
    $("modefilters").innerHTML = [
      ["ALL", "All", run.cases.length],
      ["wf", "WF", wfN],
      ["mk", "MK", mkN],
    ].map(([k, lbl, cnt]) =>
      `<button data-modefilter="${k}" aria-pressed="${state.mode === k}">${lbl} <span class="muted">${cnt}</span></button>`
    ).join("");
  } else {
    $("modefilters").innerHTML = "";
  }

  const scoped = state.mode === "ALL" ? run.cases : run.cases.filter((c) => caseScheduling(c) === state.mode);
  const counts = { ALL: scoped.length };
  VERDICTS.forEach((v) => { counts[v] = scoped.filter((c) => c.verdict === v).length; });
  const activeVerdicts = VERDICTS.filter((v) => counts[v] > 0 || state.filter === v);
  if (activeVerdicts.length <= 1 && state.filter === "ALL") {
    $("filters").innerHTML = "";
  } else {
    const tabs = ["ALL", ...activeVerdicts];
    $("filters").innerHTML = tabs.map((v) =>
      `<button data-filter="${v}" aria-pressed="${state.filter === v}">${v === "ALL" ? "All" : v[0] + v.slice(1).toLowerCase()} <span class="muted">${counts[v]}</span></button>`
    ).join("");
  }
  const modeRows = state.mode === "ALL" ? rows : rows.filter((r) => r.mode === state.mode);
  const noteworthyCount = modeRows.filter(isNoteworthy).length;
  $("hidewrap").hidden = !(noteworthyCount > 0 && noteworthyCount < modeRows.length) && !state.hideUnchanged;
}
function compilerSummary(r) {
  const c = r.c;
  const checks = compilerChecksOfCase(c);
  const tipParts = [
    num(r.regs) && `regs ${r.regs}${num(r.ancRegs) && r.regs !== r.ancRegs ? ` (anchor ${r.ancRegs})` : ""}`,
    ((num(r.css) && r.css > 0) || (num(r.ancCss) && r.ancCss > 0)) && `cont stack ${r.css ?? 0} B${num(r.ancCss) && r.css !== r.ancCss ? ` (anchor ${r.ancCss} B)` : ""}`,
    ((num(r.spills) && r.spills > 0) || (num(r.ancSpills) && r.ancSpills > 0)) && `spills ${r.spills ?? 0} B${num(r.ancSpills) && r.spills !== r.ancSpills ? ` (anchor ${r.ancSpills} B)` : ""}`,
    num(r.direct) && `direct stack ${r.direct} B${num(r.ancDirect) && r.direct !== r.ancDirect ? ` (anchor ${r.ancDirect} B)` : ""}`,
    ((num(r.dss) && r.dss > 0) || (num(r.ancDss) && r.ancDss > 0)) && `shader stack ${r.dss ?? 0} B${num(r.ancDss) && r.dss !== r.ancDss ? ` (anchor ${r.ancDss} B)` : ""}`,
    num(r.compileMs) && `compile ${r.compileMs.toFixed(0)} ms`,
  ].filter(Boolean);
  const title = tipParts.join(" · ");
  if (!num(r.regs)) return `<td class="n na">&mdash;</td>`;
  const useContStack = (num(r.css) && r.css > 0) || (num(r.ancCss) && r.ancCss > 0);
  const stackVal = useContStack ? r.css : r.direct;
  const ancStackVal = useContStack ? r.ancCss : r.ancDirect;
  const stackKind = useContStack ? "B" : "B dir";
  const regDelta = num(r.ancRegs) && r.regs !== r.ancRegs ? ` (${r.regs > r.ancRegs ? "+" : ""}${r.regs - r.ancRegs})` : "";
  const stackDelta = num(stackVal) && num(ancStackVal) && stackVal !== ancStackVal
    ? ` (${stackVal > ancStackVal ? "+" : ""}${stackVal - ancStackVal})` : "";
  const primaryIdx = useContStack ? 1 : 3;
  const otherChanged = checks.filter((_, idx) => idx !== 0 && idx !== primaryIdx)
    .filter(([, v, av]) => num(v) && num(av) && v !== av);
  const cls = compilerRegressionsOfCase(c).length ? " warn" : hasCompilerChange(c) ? " changed" : "";
  const line1 = num(stackVal) && (stackVal > 0 || (num(ancStackVal) && ancStackVal > 0))
    ? `${r.regs}${regDelta} reg · ${stackVal}${stackDelta} ${stackKind}`
    : `${r.regs}${regDelta} reg`;
  let line2 = "";
  if (otherChanged.length) {
    const [lbl, v, av, unit] = otherChanged[0];
    line2 = `${lbl} ${v > av ? "+" : ""}${v - av}${unit}` + (otherChanged.length > 1 ? ` +${otherChanged.length - 1} more` : "");
  }
  return `<td class="n sub${cls}" title="${esc(title)}">${esc(line1)}${line2 ? `<span class="sub2">${esc(line2)}</span>` : ""}</td>`;
}
function imageSummary(r) {
  const thr = get(r.c, "image", "reference_thresholds") || {};
  const srcNote = r.metricsVs === "anchor" ? "vs anchor (no reference limit)" : r.metricsVs === "reference" ? "vs reference" : "";
  const srcShort = r.metricsVs === "reference" ? "ref" : r.metricsVs === "anchor" ? "anc" : "";
  const tipParts = [
    srcNote,
    num(r.rmse) && `RMSE ${sci2(r.rmse)}${num(thr.rmse) ? " / " + sci2(thr.rmse) : ""}`,
    num(r.mae) && `MAE ${sci2(r.mae)}${num(thr.mae) ? " / " + sci2(thr.mae) : ""}`,
    num(r.relmse) && `RelMSE ${sci2(r.relmse)}`,
    num(r.bias) && `Bias ${sciSigned(r.bias)}`,
  ].filter(Boolean);
  const title = tipParts.join(" · ");
  if (r.nan || r.inf) {
    const parts = [];
    if (r.nan) parts.push(`${r.nan} NaN`);
    if (r.inf) parts.push(`${r.inf} Inf`);
    return `<td class="n sub fail" title="${esc(title)}">${esc(parts.join(", "))}</td>`;
  }
  const tagHtml = srcShort ? `<span class="srctag">${srcShort}</span>` : "";
  if (r.limitRatio !== null) {
    const fail = r.limitRatio > 1.0;
    const val = r.limitMetric === "MAE" ? r.mae : r.rmse;
    const lim = r.limitMetric === "MAE" ? thr.mae : thr.rmse;
    if (fail) {
      return `<td class="n sub fail" title="${esc(title)}">${esc(`${r.limitMetric} ${sci2(val)}`)}${tagHtml}<span class="sub2">${esc(`/ ${sci2(lim)}`)}</span></td>`;
    }
    return `<td class="n sub" title="${esc(title)}">${esc(`${r.limitMetric} ${sci2(val)}`)}${tagHtml}</td>`;
  }
  if (num(r.rmse)) {
    return `<td class="n sub" title="${esc(title)}">${esc(`RMSE ${sci2(r.rmse)}`)}${tagHtml}</td>`;
  }
  return `<td class="n na">&mdash;</td>`;
}
function intervalSummary(run, r, deltaCls) {
  const policy = run.policy || {};
  const isInvalid = deltaCls === "invalid";
  const isNoisy = !isInvalid && num(r.spread) && num(policy.max_spread_pct) && r.spread >= policy.max_spread_pct;
  const cls = isInvalid ? "col-interval spread invalid" : isNoisy ? "col-interval spread spread-noisy" : "col-interval spread";
  if (num(r.tpLow) && num(r.tpHigh)) {
    const text = `${signed(r.tpLow, 1)} to ${signed(r.tpHigh, 1)}%`;
    const tip = `Block throughput delta ${signed(r.tpLow, 2)}% to ${signed(r.tpHigh, 2)}%` +
      (num(r.spread) ? ` (time spread ${r.spread.toFixed(2)}%)` : "");
    return cell(text, cls, tip);
  }
  if (num(r.spread)) {
    return cell(`${r.spread.toFixed(2)}%`, cls, `Block time ratio spread ${r.spread.toFixed(2)}%`);
  }
  return cell(null, "col-interval spread");
}
function throughputSummary(r, deltaCls, vsRun) {
  const am = fixed(r.ancMpaths, 1), cm = fixed(r.candMpaths, 1);
  const aMs = fixed(r.anchorMs, 1), cMs = fixed(r.candMs, 1);
  const cls = deltaCls === "invalid"
    ? "tpcell invalid"
    : (deltaCls === "fail" || deltaCls === "warn" || deltaCls === "pass" ? "tpcell sig" : "tpcell");
  const msSub = aMs && cMs ? `${aMs} → ${cMs} ms` : cMs ? `${cMs} ms` : "";
  if (am && cm) {
    const pairLbl = vsRun
      ? `Other run ${am} → Current ${cm} Mpaths/s`
      : `Anchor ${am} → Candidate ${cm} Mpaths/s`;
    const tip = msSub ? `${pairLbl} (${msSub})` : pairLbl;
    return `<td class="n ${cls}" title="${esc(tip)}"><span class="anc">${esc(am)}</span><span class="arr">&rarr;</span><span class="cnd">${esc(cm)}</span>${msSub ? `<span class="ms-sub">${esc(msSub)}</span>` : ""}</td>`;
  }
  if (cm) {
    const tip = msSub ? `${cm} Mpaths/s (${msSub})` : `${cm} Mpaths/s`;
    return `<td class="n ${cls}" title="${esc(tip)}"><span class="cnd">${esc(cm)}</span>${msSub ? `<span class="ms-sub">${esc(msSub)}</span>` : ""}</td>`;
  }
  if (aMs && cMs) {
    const pairLbl = vsRun ? `Other run ${aMs} ms → Current ${cMs} ms` : `Anchor ${aMs} ms → Candidate ${cMs} ms`;
    return `<td class="n ${cls}" title="${esc(pairLbl)}"><span class="anc">${esc(aMs)}</span><span class="arr">&rarr;</span><span class="cnd">${esc(cMs)}</span><span class="ms-sub">ms</span></td>`;
  }
  if (cMs) return `<td class="n ${cls}"><span class="cnd">${esc(cMs)}</span><span class="ms-sub">ms</span></td>`;
  return `<td class="n na">&mdash;</td>`;
}
function wfMkSummary(r, wfMkMap) {
  const entry = r.mode === "wf" ? wfMkMap.get(r.sceneId) : null;
  if (!entry) return `<td class="n col-wfmk na"></td>`;
  const ratio = entry.ratio;
  const cls = entry.uncertain ? "wfmk uncertain" : ratio >= 1.05 ? "wfmk fast" : ratio <= 0.95 ? "wfmk slow" : "wfmk";
  const pct = (ratio - 1) * 100;
  const note = entry.uncertain ? ", noisy/path-changed" : "";
  const tip = `Current run WF / MK: ${entry.wfMp.toFixed(1)} / ${entry.mkMp.toFixed(1)} Mpaths/s (${signed(pct, 1)}%, unpaired across cases${note})`;
  return cell(`${ratio.toFixed(2)}×`, `col-wfmk ${cls}`, tip);
}
function visibleColumnCount() {
  const tbl = $("casestable");
  let cols = 10;
  if (tbl.classList.contains("no-mode")) cols -= 1;
  if (tbl.classList.contains("no-interval")) cols -= 1;
  if (tbl.classList.contains("no-wfmk")) cols -= 1;
  if (tbl.classList.contains("no-trend") || window.matchMedia("(max-width: 1060px)").matches) cols -= 1;
  return cols;
}
function syncStickyOffsets() {
  const bar = $("triagebar");
  const h = bar && !bar.hidden ? Math.ceil(bar.getBoundingClientRect().height) : 38;
  document.documentElement.style.setProperty("--triage-h", h + "px");
}
function rowHtml(run, r, showTrend, showMode, wfMkMap, vsRun, prevExpanded) {
  const c = r.c;
  const vc = vsRun ? (isVsNoisy(c, vsRun) ? "noisy" : isVsPathShifted(run, c, vsRun) ? "invalid" : "") : timingDeltaClass(c);
  const why = formatRowTags(c);
  const fullWhy = formatReasonsFull(run, c);
  const whyCls = c.verdict === "FAIL" ? "why fail" : c.verdict === "WARN" ? "why warn" : c.verdict === "NOISY" ? "why noisy" : "why";
  const thumbSrc = fileUrl(run, get(c, "image", "files", "render_png"));
  const ghostThumb = r.pairPos === "second" && !prevExpanded;
  const thumb = thumbSrc && !ghostThumb
    ? `<span class="thumb"><img src="${esc(thumbSrc)}" alt=""></span>`
    : `<span class="thumb${ghostThumb ? " ghost" : ""}"></span>`;
  const pts = showTrend ? trendPoints(r.id) : [];
  const deltaText = num(r.delta) ? `${signed(r.delta, 2)}%` : null;
  const deltaTip = vc === "invalid"
    ? "Throughput delta invalidated by adaptive path count change"
    : vsRun && vc === "noisy"
    ? "Excluded from geomean (noisy in one of the compared runs)"
    : num(r.tpLow) && num(r.tpHigh)
    ? `Throughput ${signed(r.delta, 2)}% (${signed(r.tpLow, 2)}% to ${signed(r.tpHigh, 2)}%)`
    : "";
  const displayName = (showMode || state.mode !== "ALL") ? r.sceneId : r.id;
  const isOpenHere = state.open && state.selected === r.id;
  const pairCls = r.pairPos === "first" && isOpenHere ? "" : r.pairPos === "second" && prevExpanded ? "" : (r.pairPos ? ` pair-${r.pairPos}` : "");
  return `<tr class="row${pairCls}${state.selected === r.id ? " sel" : ""}" data-id="${esc(r.id)}">` +
    `<td>${pill(c.verdict, true)}</td>` +
    `<td class="case" title="${esc([r.id, c.scene, ...fullWhy].filter(Boolean).join("\n"))}"><div class="casecell">${thumb}<div class="casemeta"><span class="cid">${esc(displayName)}</span>${why.length ? `<span class="${whyCls}">${esc(why.join(" · "))}</span>` : ""}</div></div></td>` +
    `<td class="col-mode modecell">${modeBadge(r.mode)}</td>` +
    cell(deltaText, `delta${vc ? " " + vc : ""}`, deltaTip) +
    intervalSummary(run, r, vc) +
    throughputSummary(r, vc, vsRun) +
    wfMkSummary(r, wfMkMap) +
    compilerSummary(r) +
    imageSummary(r) +
    `<td class="trend">${pts.length >= 2 ? sparkline(pts, run.run_id) : ""}</td></tr>`;
}
function renderTable(run) {
  const vsRun = runById(state.vs);
  const rows = run.cases.map((c) => model(run, c, vsRun));
  const wfMkMap = buildWfMkMap(rows);
  for (const r of rows) {
    const entry = r.mode === "wf" ? wfMkMap.get(r.sceneId) : null;
    if (entry) r.wfMk = entry.ratio;
  }
  renderFilters(run, rows);
  const dual = hasBothModes(run);
  const showMode = dual && state.mode === "ALL";
  const showInterval = !vsRun && run.mode === "abba";
  const showWfMk = showMode && !vsRun && wfMkMap.size > 0;
  if (state.sort) {
    const k = state.sort.key;
    if ((k === "mode" && !showMode) || (k === "wfMk" && !showWfMk) || (k === "spread" && !showInterval)) {
      state.sort = null;
    }
  }
  const filtered = rows.filter(matches);
  shown = sortRows(run, filtered, showMode && !state.sort);

  if (state.selected && !shown.some((r) => r.id === state.selected)) {
    state.selected = null;
    state.open = false;
  }
  const hasTrend = run.cases.some((c) => trendPoints(c.id).length >= 2);
  const tbl = $("casestable");
  tbl.classList.toggle("no-mode", !showMode);
  tbl.classList.toggle("no-interval", !showInterval);
  tbl.classList.toggle("no-wfmk", !showWfMk);
  tbl.classList.toggle("no-trend", !hasTrend);
  const colCount = visibleColumnCount();

  let html = "";
  let prevExpanded = false;
  for (const r of shown) {
    html += rowHtml(run, r, hasTrend, showMode, wfMkMap, vsRun, prevExpanded);
    const expanded = state.open && r.id === state.selected;
    if (expanded) html += `<tr class="detail"><td colspan="${colCount}" id="inspcell"></td></tr>`;
    prevExpanded = expanded;
  }
  $("rows").innerHTML = html;
  $("showing").textContent = shown.length === run.cases.length ? "" : `${shown.length} of ${run.cases.length}`;
  $("nomatch").hidden = shown.length > 0;
  $("nomatch").textContent = run.cases.length ? "No matching cases." : "No cases in this run.";
  $("casehead").textContent = (showMode || state.mode !== "ALL") ? "Scene" : "Case";
  $("tphead").title = vsRun
    ? "Other run to current throughput in Mpaths/s (render time in ms below)"
    : "Anchor to candidate throughput in Mpaths/s (render time in ms below)";
  $("deltahead").title = vsRun
    ? "Unpaired throughput change vs selected run (+ = faster, - = slower)"
    : "Throughput change vs anchor (+ = faster, - = slower)";
  document.querySelectorAll("th[data-sort]").forEach((th) => {
    th.querySelector(".arrow")?.remove();
    if (state.sort && state.sort.key === th.dataset.sort) th.insertAdjacentHTML("beforeend", `<span class="arrow">${state.sort.dir > 0 ? " ↑" : " ↓"}</span>`);
  });
  syncStickyOffsets();
  const cellEl = $("inspcell");
  if (cellEl) renderInspector(cellEl, run, caseIn(run, state.selected));
}
function renderAll() {
  const run = runById(state.run);
  if (run && !hasBothModes(run)) state.mode = "ALL";
  renderHeader(run);
  renderSummary(run);
  $("triagebar").hidden = !run;
  $("tablewrap").hidden = !run;
  if (run) renderTable(run);
  writeHash();
}

//

function primaryPair(c) {
  if (nonEmpty(get(c, "image", "reference_metrics")) || get(c, "image", "exrs", "reference")) return "reference";
  return nonEmpty(get(c, "image", "anchor_metrics")) ? "anchor" : null;
}
function pairsOf(c) {
  const f = get(c, "image", "files") || {};
  const x = get(c, "image", "exrs") || {};
  const primary = primaryPair(c);
  const pairs = [];
  if (primary === "reference") pairs.push("reference");
  if (primary === "anchor" || f.anchor_png || f.ab_diff_abs_png || f.ab_diff_bias_png || x.anchor) pairs.push("anchor");
  if (caseIn(runById(state.vs), c.id)) pairs.push("run");
  return pairs;
}
function sources(run, c) {
  const f = get(c, "image", "files") || {};
  const x = get(c, "image", "exrs") || {};
  const s = { cand: fileUrl(run, f.render_png), candExr: x.candidate || null, b: null, abs: null, bias: null, bExr: null, bName: PAIR_NAMES[view.pair] || "Reference" };
  if (view.pair === "reference") {
    Object.assign(s, { b: fileUrl(run, f.reference_png), abs: fileUrl(run, f.diff_abs_png), bias: fileUrl(run, f.diff_bias_png), bExr: x.reference || null });
  } else if (view.pair === "anchor") {
    Object.assign(s, { b: fileUrl(run, f.anchor_png), abs: fileUrl(run, f.ab_diff_abs_png), bias: fileUrl(run, f.ab_diff_bias_png), bExr: x.anchor || null });
  }
  if (view.pair === "run") {
    const vsRun = runById(state.vs);
    const other = caseIn(vsRun, c.id);
    s.b = fileUrl(vsRun, get(other, "image", "files", "render_png"));
    s.bExr = get(other, "image", "exrs", "candidate") || null;
    s.bName = "Run " + shortRun(vsRun);
  }
  return s;
}
function shellQuote(s) { return /^[\w@%+=:,./-]+$/.test(s) ? s : "'" + s.replace(/'/g, "'\\''") + "'"; }
function table(head, rows, leftCols) {
  const th = head.map((h, i) => `<th${i < leftCols ? ' class="l"' : ""}>${h}</th>`).join("");
  return `<div class="tscroll"><table><tr>${th}</tr>${rows.map((r) => `<tr>${r.join("")}</tr>`).join("")}</table></div>`;
}
const labelCell = (text, cls) => `<td class="l${cls ? " " + cls : ""}">${esc(text)}</td>`;
function abbaHtml(c) {
  const t = c.timing;
  const blocks = get(t, "blocks");
  const hasAnyTiming = nonEmpty(t) && (num(t.candidate_mpaths_per_second) || num(t.candidate_median_ms));
  if (!hasAnyTiming && (!Array.isArray(blocks) || !blocks.length)) {
    return `<h3>Throughput (Mpaths/s)</h3><p>No timing recorded.</p>`;
  }
  const deltaCls = timingDeltaClass(c);
  const tpDelta = pairedThroughputDeltaPct(t);
  const am = fixed(t.anchor_mpaths_per_second, 1);
  const cm = fixed(t.candidate_mpaths_per_second, 1);
  const aMs = fixed(t.anchor_median_ms, 1);
  const cMs = fixed(t.candidate_median_ms, 1);

  let mainHtml = "";
  if (am && cm) {
    mainHtml = `<span class="anc">${esc(am)}</span><span class="arr">&rarr;</span><span>${esc(cm)}</span><span class="unit">Mpaths/s</span>`;
  } else if (cm) {
    mainHtml = `<span>${esc(cm)}</span><span class="unit">Mpaths/s</span>`;
  } else if (aMs && cMs) {
    mainHtml = `<span class="anc">${esc(aMs)}</span><span class="arr">&rarr;</span><span>${esc(cMs)}</span><span class="unit">ms</span>`;
  } else if (cMs) {
    mainHtml = `<span>${esc(cMs)}</span><span class="unit">ms</span>`;
  }
  if (num(tpDelta)) {
    mainHtml += `<span class="tpdelta${deltaCls ? " " + deltaCls : ""}">${esc(signed(tpDelta, 2))}%</span>`;
  }

  const hasBlocks = Array.isArray(blocks) && blocks.length > 0;
  const heading = cm ? "Throughput (Mpaths/s)" : "Render time (ms)";
  const subParts = [];
  const sppVal = num(c.timing_spp) ? c.timing_spp : c.spp;
  if (num(sppVal)) {
    subParts.push(num(c.timing_spp) && num(c.spp) && c.timing_spp !== c.spp ? `${sppVal} spp timing` : `${sppVal} spp`);
  }
  if (cm && aMs && cMs) subParts.push(`${hasBlocks ? "median " : ""}${aMs} → ${cMs} ms`);
  else if (cm && cMs) subParts.push(`${hasBlocks ? "median " : ""}${cMs} ms`);
  const heroHtml = `<div class="tphero"><span class="tpmain">${mainHtml}</span>${subParts.length ? `<span class="tpsub">${esc(subParts.join(" · "))}</span>` : ""}</div>`;

  if (!hasBlocks) {
    return `<h3>${heading}</h3>${heroHtml}<p>No paired blocks recorded.</p>`;
  }
  const showPaths = Boolean(c.adaptive) || blocks.some((b) => {
    const all = [b.a1_paths, b.b1_paths, b.b2_paths, b.a2_paths].filter(num);
    return all.length > 1 && !all.every((p) => p === all[0]);
  });
  const rows = blocks.map((b) => {
    const bt = blockThroughput(b);
    const ancMsTip = num(b.a1_ms) && num(b.a2_ms) ? `Anc 1: ${b.a1_ms.toFixed(2)} ms, Anc 2: ${b.a2_ms.toFixed(2)} ms` : "";
    const candMsTip = num(b.b1_ms) && num(b.b2_ms) ? `Cand 1: ${b.b1_ms.toFixed(2)} ms, Cand 2: ${b.b2_ms.toFixed(2)} ms` : "";
    const deltaStr = num(bt.tpDelta) ? `${signed(bt.tpDelta, 2)}%` : null;
    const cols = [
      cell(b.block ?? null),
      cell(fixed(bt.ancMpaths, 1), "text2"),
      cell(fixed(bt.candMpaths, 1)),
      cell(deltaStr, deltaCls === "invalid" ? "delta invalid" : "text2"),
      cell(fixed(bt.ancMs, 1), "muted", ancMsTip),
      cell(fixed(bt.candMs, 1), "muted", candMsTip),
    ];
    if (showPaths) {
      const all = [b.a1_paths, b.b1_paths, b.b2_paths, b.a2_paths];
      const same = all.every((p) => p === b.a1_paths);
      let paths = null;
      if (all.every(num)) paths = same ? count(b.a1_paths) : `${count((b.a1_paths + b.a2_paths) / 2)} → ${count((b.b1_paths + b.b2_paths) / 2)}`;
      cols.push(cell(paths, same ? "text2" : "warn"));
    }
    return cols;
  });
  const head = showPaths
    ? ["Block", "Anc Mpaths/s", "Cand Mpaths/s", "Δ%", "Anc ms", "Cand ms", "Paths"]
    : ["Block", "Anc Mpaths/s", "Cand Mpaths/s", "Δ%", "Anc ms", "Cand ms"];
  const pathNote = num(t.path_delta_pct) && Math.abs(t.path_delta_pct) >= 0.01
    ? `<p class="mono warn">paths ${signed(t.path_delta_pct, 2)}%</p>` : "";
  return `<h3>${heading}</h3>${heroHtml}${table(head, rows, 0)}${pathNote}`;
}
const NVML_BITS = [
  [0x001, "GPU idle"], [0x002, "App clocks"], [0x004, "SW power cap"],
  [0x008, "HW slowdown"], [0x010, "Sync boost"], [0x020, "SW thermal"],
  [0x040, "HW thermal"], [0x080, "HW power brake"], [0x100, "Display clock"],
  [0x200, "Board limit"], [0x400, "Reliability"],
];
function decodeMaskNames(hex) {
  if (typeof hex !== "string" || !/^0x[0-9a-f]+$/i.test(hex)) return hex ?? null;
  const val = parseInt(hex, 16);
  if (!Number.isFinite(val)) return hex;
  if (val === 0) return "none";
  const names = [];
  let rem = val;
  for (const [bit, label] of NVML_BITS) {
    if (rem & bit) { names.push(label); rem &= ~bit; }
  }
  if (rem) names.push("other");
  return names.join(", ");
}
function telemetryHtml(c) {
  const t = c.telemetry;
  if (!nonEmpty(t)) return `<h3>GPU telemetry</h3><p>No telemetry recorded.</p>`;
  const hasMask = typeof t.abnormal_throttle_mask === "string";
  const abnormal = hasMask && /[1-9a-f]/i.test(t.abnormal_throttle_mask);
  const swThermal = num(t.sw_thermal_duty_pct) && t.sw_thermal_duty_pct > 0;
  const clkRange = num(t.sm_clock_min_mhz) && num(t.sm_clock_max_mhz)
    ? (t.sm_clock_min_mhz === t.sm_clock_max_mhz ? `${t.sm_clock_max_mhz} MHz` : `${t.sm_clock_median_mhz ?? t.sm_clock_max_mhz} MHz (range ${t.sm_clock_min_mhz}–${t.sm_clock_max_mhz})`)
    : null;
  if (!abnormal && !swThermal) {
    const parts = [
      num(t.temp_max_c) ? `Peak ${t.temp_max_c} °C` : null,
      clkRange ? `SM ${clkRange}` : null,
      hasMask ? "No HW/thermal throttle" : null,
    ].filter(Boolean);
    return `<h3>GPU telemetry</h3><div class="telbar">${esc(parts.length ? parts.join(" · ") : "No telemetry details")}</div>`;
  }
  const rows = [
    [labelCell("Peak temp (°C)"), cell(t.temp_max_c ?? null)],
    [labelCell("SM clock (MHz)"), cell(clkRange ? clkRange.replace(" MHz", "") : null)],
    [labelCell("Throttle"), cell(decodeMaskNames(t.abnormal_throttle_mask), abnormal ? "noisy wrapval" : "text2")],
    [labelCell("SW thermal (%)"), cell(fixed(t.sw_thermal_duty_pct, 1), swThermal ? "noisy" : "")],
  ];
  return `<h3>GPU telemetry${abnormal ? ' <span class="key warn">THROTTLED</span>' : ""}</h3>${table(["Metric", "Value"], rows, 1)}`;
}
function compilerHtml(c) {
  const comp = c.compiler;
  if (!nonEmpty(comp)) return `<h3>OptiX compiler</h3><p>No compiler statistics recorded.</p>`;
  const a = comp.anchor || {}, k = comp.candidate || {};
  const hasAnc = nonEmpty(a);
  const costRows = [];
  const buildRows = [];
  const f = (v, d) => (num(v) ? v.toFixed(d) : null);
  const deltaCell = (av, kv, d) => {
    const diff = num(av) && num(kv) ? kv - av : null;
    return cell(diff === null ? null : (diff > 0 ? "+" : "") + diff.toFixed(d), diff ? "text2" : "muted");
  };
  const addRow = (rows, label, path, digits, omitZero) => {
    const av = get(a, ...path), kv = get(k, ...path);
    if (omitZero && (!num(av) || av === 0) && (!num(kv) || kv === 0)) return;
    const row = [labelCell(label)];
    if (hasAnc) row.push(cell(f(av, digits), "text2"));
    row.push(cell(f(kv, digits), rows === costRows && num(av) && num(kv) && kv > av ? "warn" : ""));
    if (hasAnc) row.push(deltaCell(av, kv, digits));
    rows.push(row);
  };

  addRow(costRows, "Raygen registers", ["raygen_properties", "register_count"], 0, false);
  addRow(costRows, "Raygen direct stack (B)", ["raygen_properties", "direct_stack_bytes"], 0, false);
  addRow(costRows, "Raygen continuation stack (B)", ["raygen_properties", "continuation_stack_bytes"], 0, true);
  addRow(costRows, "Raygen continuation spills (B)", ["raygen_properties", "continuation_spills_bytes"], 0, true);
  addRow(costRows, "Max shader direct stack (B)", ["max_shader_direct_stack_bytes"], 0, false);

  addRow(buildRows, "Raygen direct spills (B)", ["raygen_properties", "direct_spills_bytes"], 0, true);
  addRow(buildRows, "Raygen basic blocks", ["raygen_properties", "basic_blocks"], 0, false);
  addRow(buildRows, "Raygen instructions", ["raygen_properties", "instructions"], 0, false);
  for (const [label, key, opt] of [
    ["Cold compile wall", "wall_ms", false],
    ["Slang", "slang_ms", true],
    ["NVRTC", "nvrtc_ms", true],
    ["Shader modules", "shader_module_ms", true],
    ["Kernel module", "megakernel_module_ms", false],
    ["Link", "link_ms", false],
  ]) addRow(buildRows, `${label} (ms)`, ["compile_stats", key], 1, opt);

  const head = hasAnc ? ["Metric", "Anchor", "Candidate", "Δ"] : ["Metric", "Value"];
  const buildBlock = buildRows.length
    ? `<h3 class="subh">Build stats</h3>${table(head, buildRows, 1)}` : "";
  return `<h3>OptiX compiler</h3>${table(head, costRows, 1)}${buildBlock}`;
}
function shadersHtml(c) {
  const comp = c.compiler || {};
  const aS = get(comp, "anchor", "compile_stats", "shaders") || [], kS = get(comp, "candidate", "compile_stats", "shaders") || [];
  if (!aS.length && !kS.length) return "";
  const hasAnc = aS.length > 0;
  const names = [...new Set([...aS, ...kS].map((s) => s.name))].sort();
  const find = (list, n) => list.find((s) => s.name === n) || {};
  const rows = names.map((n) => {
    const a = find(aS, n), k = find(kS, n);
    if (hasAnc) {
      return [labelCell(n, "mono"), cell(a.bsdf_direct_stack_bytes ?? null, "text2"), cell(k.bsdf_direct_stack_bytes ?? null),
        cell(a.edf_direct_stack_bytes ?? null, "text2"), cell(k.edf_direct_stack_bytes ?? null),
        cell(fixed(a.nvrtc_ms, 1), "text2"), cell(fixed(k.nvrtc_ms, 1))];
    }
    return [labelCell(n, "mono"), cell(k.bsdf_direct_stack_bytes ?? null),
      cell(k.edf_direct_stack_bytes ?? null), cell(fixed(k.nvrtc_ms, 1))];
  });
  const head = hasAnc
    ? ["Shader", "BSDF anc (B)", "BSDF cand (B)", "EDF anc (B)", "EDF cand (B)", "NVRTC anc (ms)", "NVRTC cand (ms)"]
    : ["Shader", "BSDF (B)", "EDF (B)", "NVRTC (ms)"];
  return `<h3>Shader callables</h3>${table(head, rows, 1)}`;
}
function imageHtml(c) {
  const img = c.image || {};
  const ref = img.reference_metrics || {}, anc = img.anchor_metrics || {}, candOnly = img.candidate_metrics || {};
  const pix = primaryImageMetrics(c);
  const thr = img.reference_thresholds || {};
  if (!nonEmpty(ref) && !nonEmpty(anc) && !nonEmpty(candOnly)) return `<h3>Image metrics</h3><p>No image metrics recorded.</p>`;
  const hasRef = nonEmpty(ref);
  const hasAnc = nonEmpty(anc);
  const over = (v, t) => (num(v) && num(t) && v > t ? "fail" : "");
  const metricsSpec = [
    ["RMSE", "rmse", sci2], ["MAE", "mae", sci2], ["RelMSE", "relmse", sci2], ["Trimmed RelMSE", "trimmed_relmse", sci2],
    ["Mean bias", "mean_bias", sciSigned], ["Max error", "max_error", sci2],
  ];
  const head = ["Metric"];
  if (hasRef) head.push("vs ref", "Limit");
  if (hasAnc) head.push("vs anchor");
  const diffRows = metricsSpec.map(([label, key, f]) => {
    const cols = [labelCell(label)];
    if (hasRef) {
      cols.push(cell(f(ref[key]), over(ref[key], thr[key])));
      cols.push(cell(thr[key] === undefined ? null : sci2(thr[key]), "text2"));
    }
    if (hasAnc) cols.push(cell(f(anc[key])));
    return cols;
  });
  const anomalies = [
    num(pix.nan_count) && pix.nan_count > 0 && `<span class="nowrap fail">${pix.nan_count} NaN</span>`,
    num(pix.inf_count) && pix.inf_count > 0 && `<span class="nowrap fail">${pix.inf_count} Inf</span>`,
    num(pix.neg_count) && pix.neg_count > 0 && `<span class="nowrap warn">${pix.neg_count} neg</span>`,
  ].filter(Boolean);
  const peakStr = formatPeak(pix.max_linear);
  const metaParts = [
    pix.width && pix.height && `${pix.width}×${pix.height}`,
    peakStr && `peak ${peakStr}`,
  ].filter(Boolean).join(" · ");
  return `<h3>Image metrics${metaParts ? ` <span class="key">${esc(metaParts)}</span>` : ""}</h3>` +
    (head.length > 1 ? table(head, diffRows, 1) : "") +
    (anomalies.length ? `<div class="pixstats">${anomalies.join(" · ")}</div>` : "");
}
function logLabel(key) {
  if (key === "anchor_cold") return "Anchor log";
  if (key === "candidate_cold") return "Candidate log";
  if (key === "render") return "Render log";
  return `${key.replace(/_/g, " ")} log`;
}
function renderInspector(cellEl, run, c) {
  const key = `${run.run_id}|${state.vs || ""}|${c.id}`;
  const pairs = pairsOf(c);
  if (view.key !== key) {
    view.key = key;
    view.needFit = true;
    view.iw = 0;
    view.ih = 0;
    view.held = 0;
    view.copy = "";
    if (!pairs.includes(view.pair)) view.pair = pairs[0] || null;
    const f = get(c, "image", "files") || {};
    const hasDiff = view.pair === "reference" ? Boolean(f.diff_abs_png) : view.pair === "anchor" ? Boolean(f.ab_diff_abs_png) : false;
    view.mode = hasImageFailure(c) && hasDiff ? 3 : 1;
    view.wipe = false;
    const m = primaryImageMetrics(c);
    if (num(m.width) && num(m.height)) { view.iw = m.width; view.ih = m.height; }
  }
  const pairButtons = pairs.length > 1
    ? `<span class="lbl">vs</span>` + pairs.map((p) => `<button data-pair="${p}">${esc(p === "run" ? shortRun(runById(state.vs)) : PAIR_NAMES[p])}</button>`).join("")
    : pairs.length === 1 ? `<span class="lbl">vs ${esc(PAIR_NAMES[pairs[0]])}</span>` : "";
  const logs = Object.entries(c.logs || {}).filter(([, p]) => typeof p === "string" && p.length > 0).sort()
    .map(([k, p]) => `<a class="loglink" href="${esc(fileUrl(run, p))}">${esc(logLabel(k))}</a>`).join(" ");
  const sched = caseScheduling(c);
  const backendLabel = c.backend === "optix" ? "OptiX" : c.backend === "embree" ? "Embree" : c.backend;
  const facts = [
    c.scene && `<span class="mono">${esc(c.scene)}</span>`,
    backendLabel && esc(backendLabel),
    sched && esc(MODE_LABELS[sched]),
    num(c.spp) && `${c.spp} spp`,
    logs,
  ].filter(Boolean).join(" · ");

  const pts = trendPoints(c.id);
  const useMpathsTrend = pts.filter((p) => num(p.mpaths)).length >= 2;
  const trendPlotPts = useMpathsTrend ? pts.filter((p) => num(p.mpaths)) : pts.filter((p) => num(p.ms));
  const hasAnchors = trendPlotPts.some((p) => num(useMpathsTrend ? p.anchorMpaths : p.anchorMs));
  const hasBreaks = segments(trendPlotPts).length > 1;
  const legendItems = ["— candidate", hasAnchors && "-- anchor", hasBreaks && "┊ env change"].filter(Boolean).join("   ");
  const trendTitle = useMpathsTrend ? "Throughput history (Mpaths/s)" : "History (ms)";
  const trendSvg = trendPlotPts.length >= 2 ? trendChart(trendPlotPts, run.run_id, useMpathsTrend) : "";
  const trendBlock = trendSvg
    ? `<div class="wide"><h3>${trendTitle}<span class="key">${esc(legendItems)}</span></h3>${trendSvg}</div>`
    : "";

  const imgBanner = (() => {
    if (!hasImageFailure(c)) return "";
    const ref = get(c, "image", "reference_metrics") || {}, thr = get(c, "image", "reference_thresholds") || {};
    const items = [];
    if (num(ref.rmse) && num(thr.rmse) && ref.rmse > thr.rmse) {
      items.push(`RMSE ${sci2(ref.rmse)} / ${sci2(thr.rmse)}`);
    }
    if (num(ref.mae) && num(thr.mae) && ref.mae > thr.mae) {
      items.push(`MAE ${sci2(ref.mae)} / ${sci2(thr.mae)}`);
    }
    if (num(ref.mean_bias)) items.push(`bias ${sciSigned(ref.mean_bias)}`);
    const pix = primaryImageMetrics(c);
    if (pix.nan_count > 0) items.push(`${pix.nan_count} NaN`);
    if (pix.inf_count > 0) items.push(`${pix.inf_count} Inf`);
    if (isIdenticalToAnchor(c)) items.push("same as anchor");
    return items.length ? `<div class="imgbanner">${esc(items.join(" · "))}</div>` : "";
  })();

  const viewerBlock = `<div class="viewer-block">${imgBanner}` +
    `<div class="toolbar">` +
    [1, 2, 3, 4].map((m) => `<button data-mode="${m}">${m === 2 ? "B" : VIEW_NAMES[m - 1]}<kbd>${m}</kbd></button>`).join("") +
    `<span class="gap"></span><button data-act="wipe">Wipe<kbd>W</kbd></button>${pairButtons}` +
    `<span class="zoom"></span><button data-act="fit">Fit<kbd>F</kbd></button><button data-act="one">1:1<kbd>0</kbd></button></div>` +
    `<div class="viewport"><div class="stage"><img class="lb" alt="" draggable="false"><img class="lt" alt="" draggable="false"></div>` +
    `<div class="divider" hidden></div><div class="ph" hidden></div><span class="tag l"></span><span class="tag r" hidden></span></div>` +
    `<div class="legend"></div>` +
    `<div class="tev"><button data-act="copy">Copy tev command</button><input id="tevfallback" readonly hidden><span class="status"></span></div>` +
    `</div>`;

  const shaders = shadersHtml(c);
  const shadersBlock = shaders ? `<div class="wide">${shaders}</div>` : "";
  const factsBlock = `<div class="facts">` +
    `<div class="col"><div>${abbaHtml(c)}</div><div>${imageHtml(c)}</div></div>` +
    `<div class="col"><div>${compilerHtml(c)}</div><div>${telemetryHtml(c)}</div></div>` +
    `${shadersBlock}${trendBlock}</div>`;

  const evidenceFirst = c.verdict !== "PASS" && !hasImageFailure(c);
  cellEl.innerHTML = `<div class="insp">` +
    `<div class="caption"><span class="cid">${esc(caseSceneId(c))}</span>${modeBadge(sched)}${pill(c.verdict)}<span>${facts}</span></div>` +
    `${evidenceFirst ? factsBlock + viewerBlock : viewerBlock + factsBlock}` +
    `</div>`;
  bindInspector(cellEl.querySelector(".insp"));
  paint();
}
function bindInspector(root) {
  const vp = root.querySelector(".viewport");
  root.querySelectorAll("img").forEach((img) => {
    img.addEventListener("load", () => {
      if (img.naturalWidth !== view.iw || img.naturalHeight !== view.ih) {
        view.iw = img.naturalWidth;
        view.ih = img.naturalHeight;
        view.needFit = true;
      }
      paint();
    });
    img.addEventListener("error", () => {
      failedSrc.add(img.getAttribute("src"));
      paint();
    });
  });
  root.querySelector(".toolbar").addEventListener("click", (e) => {
    const b = e.target.closest("button");
    if (!b) return;
    if (b.dataset.mode) setMode(Number(b.dataset.mode));
    if (b.dataset.pair) { view.pair = b.dataset.pair; view.copy = ""; paint(); }
    if (b.dataset.act === "wipe") toggleWipe();
    if (b.dataset.act === "fit") { fit(); paint(); }
    if (b.dataset.act === "one") { zoomTo(1); paint(); }
  });
  root.querySelector("[data-act=copy]").addEventListener("click", copyCommand);
  let drag = null;
  vp.addEventListener("pointerdown", (e) => {
    if (e.button !== 0) return;
    e.preventDefault();
    drag = { wipe: e.target.classList.contains("divider"), x: e.clientX, y: e.clientY };
    vp.setPointerCapture(e.pointerId);
    vp.classList.add(drag.wipe ? "drag-wipe" : "drag");
  });
  vp.addEventListener("pointermove", (e) => {
    if (!drag) return;
    if (drag.wipe) {
      const r = vp.getBoundingClientRect();
      view.wipeAt = Math.min(1, Math.max(0, (e.clientX - r.left) / r.width));
    } else {
      view.px += e.clientX - drag.x;
      view.py += e.clientY - drag.y;
    }
    drag.x = e.clientX;
    drag.y = e.clientY;
    applyTransform();
  });
  const end = () => { drag = null; vp.classList.remove("drag", "drag-wipe"); };
  vp.addEventListener("pointerup", end);
  vp.addEventListener("pointercancel", end);
  vp.addEventListener("wheel", (e) => {
    e.preventDefault();
    const r = vp.getBoundingClientRect();
    zoomTo(view.z * (e.deltaY < 0 ? 1.1 : 1 / 1.1), e.clientX - r.left, e.clientY - r.top);
    applyTransform();
  }, { passive: false });
}
function fit() {
  const vp = document.querySelector(".viewport");
  if (!vp || !view.iw || !view.ih) return;
  const w = vp.clientWidth, h = vp.clientHeight;
  view.z = Math.min(1, w / view.iw, h / view.ih);
  view.px = (w - view.iw * view.z) / 2;
  view.py = (h - view.ih * view.z) / 2;
  view.needFit = false;
}
function zoomTo(z, cx, cy) {
  const vp = document.querySelector(".viewport");
  if (!vp) return;
  z = Math.min(64, Math.max(1 / 64, z));
  if (cx === undefined) { cx = vp.clientWidth / 2; cy = vp.clientHeight / 2; }
  view.px = cx - ((cx - view.px) * z) / view.z;
  view.py = cy - ((cy - view.py) * z) / view.z;
  view.z = z;
}
function applyTransform() {
  const root = document.querySelector(".insp");
  if (!root) return;
  const stage = root.querySelector(".stage"), vp = root.querySelector(".viewport");
  stage.style.width = view.iw + "px";
  stage.style.height = view.ih + "px";
  stage.style.transform = `translate(${view.px}px, ${view.py}px) scale(${view.z})`;
  stage.classList.toggle("px", view.z > 1);
  root.querySelector(".zoom").textContent = view.iw ? `${view.iw}×${view.ih}  ${Math.round(view.z * 100)}%` : "";
  const divider = root.querySelector(".divider");
  const sx = view.wipeAt * vp.clientWidth;
  divider.style.left = sx + "px";
  const frac = view.iw ? Math.min(1, Math.max(0, (sx - view.px) / view.z / view.iw)) : view.wipeAt;
  root.querySelector(".lt").style.clipPath = view.wipe ? `inset(0 ${((1 - frac) * 100).toFixed(3)}% 0 0)` : "";
}
function setSrc(img, src) {
  if (img.getAttribute("src") !== src) img.setAttribute("src", src);
  img.hidden = false;
}
function missing(s, which, c) {
  if (which === "cand") return c.verdict === "FAIL" ? "No image produced (case failed)" : "No image produced";
  if (!view.pair) return "No reference or anchor image for this case";
  if (which === "b") return `No ${s.bName.toLowerCase()} image archived`;
  if (view.pair === "run") return "No diff image between runs. Compare the EXRs in tev.";
  return `No ${which === "abs" ? "abs" : "bias"} diff against the ${s.bName.toLowerCase()} archived`;
}
function paint() {
  const root = document.querySelector(".insp");
  if (!root) return;
  const run = runById(state.run), c = caseIn(run, state.selected);
  const s = sources(run, c);
  const top = root.querySelector(".lt"), bottom = root.querySelector(".lb");
  const ph = root.querySelector(".ph"), tagL = root.querySelector(".tag.l"), tagR = root.querySelector(".tag.r");
  let msg = null;
  const show = (img, src, which) => {
    if (!src) { msg = msg || missing(s, which, c); return; }
    if (failedSrc.has(src)) { msg = msg || `Image file not found: ${decodeURI(src)} (open index.html alongside runs/)`; return; }
    setSrc(img, src);
  };
  top.hidden = true;
  bottom.hidden = true;
  if (view.wipe) {
    show(bottom, s.b, "b");
    show(top, s.cand, "cand");
    tagL.textContent = "Candidate";
    tagR.textContent = s.bName;
  } else {
    const which = ["cand", "b", "abs", "bias"][view.mode - 1];
    show(bottom, s[which], which);
    tagL.textContent = [VIEW_NAMES[0], s.bName, `Abs diff vs ${s.bName.toLowerCase()}`, `Bias vs ${s.bName.toLowerCase()}`][view.mode - 1];
  }
  if (msg) { top.hidden = true; bottom.hidden = true; }
  ph.hidden = !msg;
  ph.textContent = msg || "";
  tagR.hidden = !view.wipe || Boolean(msg);
  root.querySelector(".divider").hidden = !view.wipe || Boolean(msg);
  if (view.needFit && view.iw) fit();
  applyTransform();

  root.querySelectorAll("[data-mode]").forEach((b) => {
    b.setAttribute("aria-pressed", String(!view.wipe && Number(b.dataset.mode) === view.mode));
    if (b.dataset.mode === "2") b.innerHTML = `${esc(view.pair === "run" ? "Other run" : s.bName)}<kbd>2</kbd>`;
  });
  root.querySelectorAll("[data-pair]").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.pair === view.pair)));
  root.querySelector("[data-act=wipe]").setAttribute("aria-pressed", String(view.wipe));
  const lgEl = root.querySelector(".legend");
  const lgHtml = legendHtml(run, view.wipe ? 1 : view.mode, c);
  lgEl.innerHTML = lgHtml;
  lgEl.hidden = !lgHtml;

  const copy = root.querySelector("[data-act=copy]");
  const fb = root.querySelector("#tevfallback");
  view.tevCmd = s.candExr ? ["tev", ...(s.bExr ? [s.bExr] : []), s.candExr].map(shellQuote).join(" ") : "";
  copy.disabled = !view.tevCmd;
  copy.title = view.tevCmd || "No EXR archived";
  if (fb) {
    fb.value = view.tevCmd;
    fb.hidden = !(view.copy === "Copy failed" && view.tevCmd);
  }
  root.querySelector(".tev .status").textContent = view.copy;
}
function legendHtml(run, mode, c) {
  const pix = primaryImageMetrics(c);
  const hasNonFinite = (pix.nan_count || 0) > 0 || (pix.inf_count || 0) > 0;
  if (mode <= 2) return hasNonFinite ? `<span class="fail">magenta = NaN/Inf</span>` : "";
  const sc = run.diagnostic_scales || {};
  const W = 300, X = 30, Y = 4, BH = 10;
  const grad = (id, stops) => `<defs><linearGradient id="${id}">${stops.map((col, i) => `<stop offset="${(i / (stops.length - 1)).toFixed(3)}" stop-color="${esc(col)}"/>`).join("")}</linearGradient></defs>`;
  const tick = (x, label, anchor) => `<line x1="${x}" y1="${Y + BH}" x2="${x}" y2="${Y + BH + 3}" stroke="#a1a1aa"/><text x="${x}" y="${Y + BH + 13}" text-anchor="${anchor || "middle"}">${esc(label)}</text>`;
  if (mode === 3) {
    if (!num(sc.abs_min) || !num(sc.abs_max) || sc.abs_min <= 0 || sc.abs_max <= sc.abs_min) return "";
    if (!Array.isArray(sc.abs_stops) || sc.abs_stops.length < 2) return "";
    const lmin = Math.log10(sc.abs_min), lmax = Math.log10(sc.abs_max);
    let ticks = "";
    for (let d = Math.ceil(lmin - 1e-9); d <= Math.floor(lmax + 1e-9); d++) {
      const x = X + ((d - lmin) / (lmax - lmin)) * W;
      const v = Math.pow(10, d);
      const label = d === Math.floor(lmax + 1e-9) && Math.abs(d - lmax) < 1e-9 ? "≥" + (d >= 0 ? v.toFixed(1) : `1e${d}`) : d >= 0 ? v.toFixed(1) : `1e${d}`;
      ticks += tick(x.toFixed(1), label, x > X + W - 1 ? "end" : "middle");
    }
    const nanBox = hasNonFinite ? `<rect x="${X + W + 16}" y="${Y}" width="14" height="${BH}" fill="#00ffff"/>${tick(X + W + 23, "NaN")}` : "";
    const svgW = X + W + (hasNonFinite ? 52 : 12);
    return `<svg width="${svgW}" height="32" viewBox="0 0 ${svgW} 32" role="img">${grad("lg-magma", sc.abs_stops)}` +
      `<rect x="0" y="${Y}" width="14" height="${BH}" fill="#0c0c10" stroke="#27272c"/>${tick(7, "0")}` +
      `<rect x="${X}" y="${Y}" width="${W}" height="${BH}" fill="url(#lg-magma)"/>${ticks}${nanBox}</svg>` +
      `<span>|diff|</span>`;
  }
  if (!num(sc.bias_min) || !num(sc.bias_max) || sc.bias_max <= sc.bias_min) return "";
  if (!Array.isArray(sc.bias_stops) || sc.bias_stops.length < 2) return "";
  const zx = X + ((0 - sc.bias_min) / (sc.bias_max - sc.bias_min)) * W;
  const nanBox = hasNonFinite ? `<rect x="${X + W + 16}" y="${Y}" width="14" height="${BH}" fill="#ff00ff"/>${tick(X + W + 23, "NaN")}` : "";
  const svgW = X + W + (hasNonFinite ? 52 : 12);
  return `<svg width="${svgW}" height="32" viewBox="0 0 ${svgW} 32" role="img">${grad("lg-coolwarm", sc.bias_stops)}` +
    `<rect x="${X}" y="${Y}" width="${W}" height="${BH}" fill="url(#lg-coolwarm)"/>` +
    tick(X, `${sc.bias_min}`, "start") + tick(zx.toFixed(1), "0") + tick(X + W, `+${sc.bias_max}`, "end") +
    `${nanBox}</svg><span>bias</span>`;
}
function setMode(m) {
  view.mode = m;
  view.wipe = false;
  paint();
}
function toggleWipe() {
  view.wipe = !view.wipe;
  paint();
}
function copyText(text, onDone) {
  const fallback = () => {
    const ta = document.createElement("textarea");
    ta.value = text;
    ta.style.position = "fixed";
    ta.style.opacity = "0";
    document.body.appendChild(ta);
    ta.select();
    let ok = false;
    try { ok = document.execCommand("copy"); } catch (err) { ok = false; }
    ta.remove();
    onDone(ok);
  };
  if (navigator.clipboard && window.isSecureContext) navigator.clipboard.writeText(text).then(() => onDone(true), fallback);
  else fallback();
}
function copyCommand() {
  if (!view.tevCmd) return;
  copyText(view.tevCmd, (ok) => {
    view.copy = ok ? "Copied" : "Copy failed";
    paint();
    if (!ok) {
      const fb = document.getElementById("tevfallback");
      if (fb) { fb.focus(); fb.select(); }
    }
  });
}

//

function select(id, scroll) {
  state.selected = id;
  renderTable(runById(state.run));
  writeHash();
  const row = [...document.querySelectorAll("tr.row")].find((tr) => tr.dataset.id === id);
  if (row && scroll) row.scrollIntoView({ block: state.open ? "start" : "nearest" });
}
function move(step) {
  if (!shown.length) return;
  const i = shown.findIndex((r) => r.id === state.selected);
  const next = i < 0 ? 0 : Math.min(shown.length - 1, Math.max(0, i + step));
  select(shown[next].id, true);
}
function toggleOpen(id) {
  if (state.selected === id) state.open = !state.open;
  else state.open = true;
  select(id, state.open);
}
function closeHelpOrInspector() {
  if (!$("help").hidden) { $("help").hidden = true; return true; }
  if (state.open) { view.held = 0; state.open = false; select(state.selected, false); return true; }
  return false;
}
function setQuery(q) {
  state.query = q;
  $("search").value = q;
  renderTable(runById(state.run));
}
function resetHeld() {
  if (!view.held) return;
  view.mode = Math.abs(view.held);
  view.wipe = view.held < 0;
  view.held = 0;
  paint();
}
function isTypingTarget(t) {
  if (!(t instanceof Element)) return false;
  if (t.matches("select, textarea")) return true;
  if (t.matches("input")) return t.type !== "checkbox" && t.type !== "radio" && !t.readOnly;
  return false;
}
document.addEventListener("keydown", (e) => {
  if (e.ctrlKey || e.metaKey || e.altKey || !runById(state.run)) return;
  const t = e.target;
  const typing = isTypingTarget(t);
  if (e.key === "Escape") {
    if (typing) {
      if (t.id === "search" && t.value) setQuery("");
      else t.blur();
      e.preventDefault();
      return;
    }
    if (!closeHelpOrInspector() && state.query) setQuery("");
    return;
  }
  if (typing) return;
  if (e.key === "Enter" && t instanceof Element && t.matches("button, a")) return;
  const k = e.key.length === 1 ? e.key.toLowerCase() : e.key;
  let handled = true;
  if (k === "/") $("search").focus();
  else if (k === "?") $("help").hidden = !$("help").hidden;
  else if (k === "j" || k === "ArrowDown") move(1);
  else if (k === "k" || k === "ArrowUp") move(-1);
  else if (k === "Enter") {
    if (state.selected) toggleOpen(state.selected);
    else if (shown.length) toggleOpen(shown[0].id);
  } else if (!state.open || !document.querySelector(".insp")) handled = false;
  else if (k >= "1" && k <= "4") setMode(Number(k));
  else if (k === "v") {
    if (!e.repeat && !view.held) { view.held = view.wipe ? -view.mode : view.mode; view.wipe = false; view.mode = 2; paint(); }
  } else if (k === " ") setMode(view.mode === 1 ? 2 : 1);
  else if (k === "w") toggleWipe();
  else if (k === "+" || k === "=") { zoomTo(view.z * 1.25); paint(); }
  else if (k === "-" || k === "_") { zoomTo(view.z / 1.25); paint(); }
  else if (k === "0") { zoomTo(1); paint(); }
  else if (k === "f") { fit(); paint(); }
  else if (k === "r") { view.wipeAt = 0.5; fit(); paint(); }
  else handled = false;
  if (handled) e.preventDefault();
});
document.addEventListener("keyup", (e) => {
  if (e.key.toLowerCase() === "v") resetHeld();
});
window.addEventListener("blur", resetHeld);
window.addEventListener("resize", () => {
  syncStickyOffsets();
  const cellEl = $("inspcell");
  if (cellEl) cellEl.colSpan = visibleColumnCount();
  applyTransform();
});
window.addEventListener("hashchange", () => {
  readHash();
  view.key = "";
  renderAll();
});

//

if (DATA.warnings.length) {
  $("warnbar").hidden = false;
  $("warninner").innerHTML = DATA.warnings.map((w) => `<div title="${esc(w)}">${esc(w)}</div>`).join("");
}
$("search").addEventListener("input", (e) => {
  state.query = e.target.value;
  renderTable(runById(state.run));
});
$("hide").addEventListener("change", (e) => {
  state.hideUnchanged = e.target.checked;
  renderTable(runById(state.run));
});
$("modefilters").addEventListener("click", (e) => {
  const b = e.target.closest("button");
  if (!b) return;
  state.mode = b.dataset.modefilter;
  renderAll();
});
$("filters").addEventListener("click", (e) => {
  const b = e.target.closest("button");
  if (!b) return;
  state.filter = b.dataset.filter;
  renderTable(runById(state.run));
});
document.querySelector("table.cases thead").addEventListener("click", (e) => {
  const th = e.target.closest("th[data-sort]");
  if (!th) return;
  const key = th.dataset.sort;
  if (key === "verdict") state.sort = null;
  else if (state.sort && state.sort.key === key) state.sort = { key, dir: -state.sort.dir };
  else state.sort = { key, dir: key === "id" || key === "mode" ? 1 : -1 };
  renderTable(runById(state.run));
});
$("rows").addEventListener("click", (e) => {
  const row = e.target.closest("tr.row");
  if (row) toggleOpen(row.dataset.id);
});
document.addEventListener("click", (e) => {
  const h = $("help");
  if (!h.hidden && !(e.target instanceof Element && e.target.closest("#help, #helpbtn"))) {
    h.hidden = true;
  }
});
readHash();
renderAll();

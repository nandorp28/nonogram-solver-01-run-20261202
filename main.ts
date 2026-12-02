// Nonogram solver: exact line solving (forward/backward DP over block
// placements) + constraint propagation + loopy belief propagation over
// the row/column factor graph for branching decisions. BP marginals pick
// the most predictable unknown cell and its majority value first, which
// keeps the backtracking tree small on the random planted puzzles.
// No clock, no randomness, no environment reads: all work budgets are
// functions of puzzle size only, so two runs write identical bytes.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// ---- scratch ------------------------------------------------------------
// Reused across calls (single-threaded, calls never nest).
const MAXN = 128;
const MAXM = 64;
const STRIDE = MAXM + 1;
const sF = new Uint8Array((MAXN + 1) * STRIDE);
const sB = new Uint8Array((MAXN + 1) * STRIDE);
const sPF = new Uint8Array(MAXN);
const sPrefE = new Int32Array(MAXN + 1);
const sLine = new Int8Array(MAXN);
const sForced = new Int8Array(MAXN);
// BP scratch
const wF = new Float64Array(MAXN);
const wE = new Float64Array(MAXN);
const wKnown = new Int8Array(MAXN);
const bF = new Float64Array((MAXN + 1) * STRIDE);
const bB = new Float64Array((MAXN + 1) * STRIDE);
const bFill = new Float64Array(MAXN);
const bDiff = new Float64Array(MAXN + 1);
const bPreF = new Float64Array(MAXN + 1);
const bPrefE = new Int32Array(MAXN + 1);

// ---- exact line solving -------------------------------------------------
// forced[p] is 0 (no new info), FILLED or EMPTY for cells the clue pins
// down given the known cells in `line`. Returns false on contradiction.
function solveLine(line, n, clue, forced) {
  const m = clue.length;
  if (m === 0) {
    for (let p = 0; p < n; p++) {
      if (line[p] === FILLED) return false;
      forced[p] = line[p] === UNKNOWN ? EMPTY : 0;
    }
    return true;
  }
  for (let i = 0; i <= n; i++) sPrefE[i] = 0;
  for (let i = 0; i < n; i++) sPrefE[i + 1] = sPrefE[i] + (line[i] === EMPTY ? 1 : 0);
  const noEmpty = (a, b) => sPrefE[b] - sPrefE[a] === 0;
  const W = m + 1;
  sF.fill(0, 0, (n + 1) * W);
  sF[0] = 1;
  for (let i = 1; i <= n; i++) {
    sF[i * W] = sF[(i - 1) * W] && line[i - 1] !== FILLED ? 1 : 0;
  }
  for (let k = 1; k <= m; k++) {
    const b = clue[k - 1];
    for (let i = 1; i <= n; i++) {
      let v = 0;
      if (sF[(i - 1) * W + k] && line[i - 1] !== FILLED) v = 1;
      else if (i >= b && noEmpty(i - b, i)) {
        const s = i - b;
        if (s === 0 ? k === 1 : line[s - 1] !== FILLED && sF[(s - 1) * W + k - 1]) v = 1;
      }
      sF[i * W + k] = v;
    }
  }
  if (!sF[n * W + m]) return false;
  sB.fill(0, 0, (n + 1) * W);
  sB[n * W] = 1;
  for (let i = n - 1; i >= 0; i--) {
    sB[i * W] = sB[(i + 1) * W] && line[i] !== FILLED ? 1 : 0;
  }
  for (let k = 1; k <= m; k++) {
    const b = clue[m - k];
    for (let i = n - 1; i >= 0; i--) {
      let v = 0;
      if (sB[(i + 1) * W + k] && line[i] !== FILLED) v = 1;
      else if (i + b <= n && noEmpty(i, i + b)) {
        const e = i + b;
        if (e === n ? k === 1 : line[e] !== FILLED && sB[(e + 1) * W + k - 1]) v = 1;
      }
      sB[i * W + k] = v;
    }
  }
  sPF.fill(0, 0, n);
  for (let j = 0; j < m; j++) {
    const b = clue[j];
    for (let s = 0; s + b <= n; s++) {
      if (!noEmpty(s, s + b)) continue;
      const before = s === 0 ? j === 0 : line[s - 1] !== FILLED && sF[(s - 1) * W + j];
      if (!before) continue;
      const e = s + b;
      const after = e === n ? j === m - 1 : line[e] !== FILLED && sB[(e + 1) * W + m - j - 1];
      if (!after) continue;
      for (let p = s; p < e; p++) sPF[p] = 1;
    }
  }
  for (let p = 0; p < n; p++) {
    let pe = 0;
    for (let k = 0; k <= m; k++) {
      if (sF[p * W + k] && sB[(p + 1) * W + m - k]) { pe = 1; break; }
    }
    const pf = sPF[p];
    if (!pe && !pf) return false;
    if (pf && !pe) forced[p] = FILLED;
    else if (pe && !pf) forced[p] = EMPTY;
    else forced[p] = 0;
  }
  return true;
}

// Count consistent placements of a line, capped at `cap`.
function countPlacements(line, n, clue, cap) {
  const m = clue.length;
  if (m === 0) return 1;
  for (let i = 0; i <= n; i++) sPrefE[i] = 0;
  for (let i = 0; i < n; i++) sPrefE[i + 1] = sPrefE[i] + (line[i] === EMPTY ? 1 : 0);
  const noEmpty = (a, b) => sPrefE[b] - sPrefE[a] === 0;
  const W = m + 1;
  const cnt = new Float64Array((n + 1) * W);
  cnt[0] = 1;
  for (let i = 1; i <= n; i++) cnt[i * W] = cnt[(i - 1) * W] && line[i - 1] !== FILLED ? 1 : 0;
  for (let k = 1; k <= m; k++) {
    const b = clue[k - 1];
    for (let i = 1; i <= n; i++) {
      let v = 0;
      if (line[i - 1] !== FILLED) v += cnt[(i - 1) * W + k];
      if (i >= b && noEmpty(i - b, i)) {
        const ss = i - b;
        if (ss === 0) { if (k === 1) v += 1; }
        else if (line[ss - 1] !== FILLED) v += cnt[(ss - 1) * W + k - 1];
      }
      cnt[i * W + k] = v > cap ? cap : v;
    }
  }
  return cnt[n * W + m];
}

// ---- propagation --------------------------------------------------------
// Propagate line solving from the initially-dirty lines until fixed
// point. `dirty` holds line ids: rows 0..H-1, columns H..H+W-1.
// Returns [status, unknown]: 'solved' | 'stuck' | 'contradiction'.
function propagate(grid, W, H, rows, cols, dirty, unknown) {
  const q = dirty.slice();
  const inQ = new Uint8Array(W + H);
  for (const id of q) inQ[id] = 1;
  let head = 0;
  while (head < q.length) {
    const id = q[head++];
    inQ[id] = 0;
    const isRow = id < H;
    const n = isRow ? W : H;
    const clue = isRow ? rows[id] : cols[id - H];
    for (let p = 0; p < n; p++) {
      sLine[p] = isRow ? grid[id * W + p] : grid[p * W + (id - H)];
    }
    if (!solveLine(sLine, n, clue, sForced)) return ['contradiction', unknown];
    for (let p = 0; p < n; p++) {
      const f = sForced[p];
      if (!f) continue;
      const idx = isRow ? id * W + p : p * W + (id - H);
      if (grid[idx] === UNKNOWN) {
        grid[idx] = f;
        unknown--;
        const cross = isRow ? H + p : p;
        if (!inQ[cross]) { q.push(cross); inQ[cross] = 1; }
      }
    }
  }
  return [unknown === 0 ? 'solved' : 'stuck', unknown];
}

function allLines(W, H) {
  const d = [];
  for (let i = 0; i < W + H; i++) d.push(i);
  return d;
}

// ---- belief propagation -------------------------------------------------
// Weighted line DP: wF[p]/wE[p] are the weights of cell p being filled /
// empty (the other factor's messages), wKnown[p] the fixed value or
// UNKNOWN. Returns { total, fill }: total weight of all placements and,
// per cell, the weight of placements filling it.
function weightedLine(n, clue) {
  const m = clue.length;
  const W = m + 1;
  for (let i = 0; i <= n; i++) bPrefE[i] = 0;
  for (let i = 0; i < n; i++) bPrefE[i + 1] = bPrefE[i] + (wKnown[i] === EMPTY ? 1 : 0);
  const noEmpty = (a, b) => bPrefE[b] - bPrefE[a] === 0;
  bPreF[0] = 1;
  for (let i = 0; i < n; i++) bPreF[i + 1] = bPreF[i] * wF[i];
  const blockW = (a, b) => bPreF[b] / bPreF[a];
  bF.fill(0, 0, (n + 1) * W);
  bB.fill(0, 0, (n + 1) * W);
  bF[0] = 1;
  for (let i = 1; i <= n; i++) {
    bF[i * W] = wKnown[i - 1] !== FILLED ? bF[(i - 1) * W] * wE[i - 1] : 0;
  }
  for (let k = 1; k <= m; k++) {
    const b = clue[k - 1];
    for (let i = 1; i <= n; i++) {
      let v = 0;
      if (wKnown[i - 1] !== FILLED) v += bF[(i - 1) * W + k] * wE[i - 1];
      if (i >= b && noEmpty(i - b, i)) {
        const s = i - b;
        if (s === 0) { if (k === 1) v += blockW(0, i); }
        else if (wKnown[s - 1] !== FILLED) v += bF[(s - 1) * W + k - 1] * wE[s - 1] * blockW(s, i);
      }
      bF[i * W + k] = v;
    }
  }
  bB[n * W] = 1;
  for (let i = n - 1; i >= 0; i--) {
    bB[i * W] = wKnown[i] !== FILLED ? bB[(i + 1) * W] * wE[i] : 0;
  }
  for (let k = 1; k <= m; k++) {
    const b = clue[m - k];
    for (let i = n - 1; i >= 0; i--) {
      let v = 0;
      if (wKnown[i] !== FILLED) v += bB[(i + 1) * W + k] * wE[i];
      if (i + b <= n && noEmpty(i, i + b)) {
        const e = i + b;
        if (e === n) { if (k === 1) v += blockW(i, n); }
        else if (wKnown[e] !== FILLED) v += bB[(e + 1) * W + k - 1] * wE[e] * blockW(i, e);
      }
      bB[i * W + k] = v;
    }
  }
  const total = bF[n * W + m];
  bDiff.fill(0, 0, n + 1);
  for (let j = 0; j < m; j++) {
    const b = clue[j];
    for (let s = 0; s + b <= n; s++) {
      if (!noEmpty(s, s + b)) continue;
      const before = s === 0 ? (j === 0 ? 1 : 0)
        : (wKnown[s - 1] !== FILLED ? bF[(s - 1) * W + j] * wE[s - 1] : 0);
      if (!before) continue;
      const e = s + b;
      const after = e === n ? (j === m - 1 ? 1 : 0)
        : (wKnown[e] !== FILLED ? bB[(e + 1) * W + m - j - 1] * wE[e] : 0);
      if (!after) continue;
      const ways = before * blockW(s, e) * after;
      bDiff[s] += ways;
      bDiff[e] -= ways;
    }
  }
  let acc = 0;
  for (let p = 0; p < n; p++) { acc += bDiff[p]; bFill[p] = acc; }
  return { total, fill: bFill };
}

// One BP sweep over all rows then all columns. qR/qC are the messages
// (P(filled)) from row / column factors, updated in place with damping.
// Messages are clamped to [1e-3, 1-1e-3] so placement weights never
// underflow a Float64.
function bpSweep(grid, W, H, rows, cols, qR, qC) {
  const clamp = (x) => (x < 0.001 ? 0.001 : x > 0.999 ? 0.999 : x);
  for (let r = 0; r < H; r++) {
    let unk = 0;
    for (let c = 0; c < W; c++) {
      const i = r * W + c;
      if (grid[i] !== UNKNOWN) { wF[c] = 1; wE[c] = 1; }
      else { wF[c] = clamp(qC[i]); wE[c] = 1 - wF[c]; unk++; }
      wKnown[c] = grid[i];
    }
    if (unk === 0) continue;
    const { total, fill } = weightedLine(W, rows[r]);
    if (total <= 0) continue;
    for (let c = 0; c < W; c++) {
      const i = r * W + c;
      if (grid[i] !== UNKNOWN) continue;
      const fc = fill[c] / wF[c];
      const ec = (total - fill[c]) / wE[c];
      qR[i] = 0.5 * qR[i] + 0.5 * clamp(fc / (fc + ec));
    }
  }
  for (let c = 0; c < W; c++) {
    let unk = 0;
    for (let r = 0; r < H; r++) {
      const i = r * W + c;
      if (grid[i] !== UNKNOWN) { wF[r] = 1; wE[r] = 1; }
      else { wF[r] = clamp(qR[i]); wE[r] = 1 - wF[r]; unk++; }
      wKnown[r] = grid[i];
    }
    if (unk === 0) continue;
    const { total, fill } = weightedLine(H, cols[c]);
    if (total <= 0) continue;
    for (let r = 0; r < H; r++) {
      const i = r * W + c;
      if (grid[i] !== UNKNOWN) continue;
      const fc = fill[r] / wF[r];
      const ec = (total - fill[r]) / wE[r];
      qC[i] = 0.5 * qC[i] + 0.5 * clamp(fc / (fc + ec));
    }
  }
}

function beliefAt(qR, qC, i) {
  const a = qR[i] * qC[i];
  const d = (1 - qR[i]) * (1 - qC[i]);
  return a / (a + d);
}

// Pick the branch cell for one of three deterministic orderings:
//   0 = first unknown cell of the most constrained line (fewest placements)
//   1 = most extreme BP cell inside that line
//   2 = globally most extreme BP cell
// The value to try first always follows the BP belief majority.
// Different orderings solve different hard instances, so the solver tries
// them in turn (a deterministic portfolio).
function pickBranch(grid, W, H, rows, cols, qR, qC, ordering) {
  if (ordering === 2) {
    let bi = -1;
    let bestScore = -1;
    for (let i = 0; i < W * H; i++) {
      if (grid[i] !== UNKNOWN) continue;
      const sc = Math.abs(beliefAt(qR, qC, i) - 0.5);
      if (sc > bestScore) { bestScore = sc; bi = i; }
    }
    if (bi < 0) return null;
    return { bi, first: beliefAt(qR, qC, bi) >= 0.5 ? FILLED : EMPTY };
  }
  const line = new Int8Array(Math.max(W, H));
  let best = null;
  for (let r = 0; r < H; r++) {
    let u = 0;
    for (let p = 0; p < W; p++) { line[p] = grid[r * W + p]; if (line[p] === UNKNOWN) u++; }
    if (!u) continue;
    const c = countPlacements(line, W, rows[r], 4096);
    if (best === null || c < best.count) { best = { isRow: true, index: r, count: c }; if (c <= 2) break; }
  }
  if (best === null || best.count > 4096) {
    for (let c0 = 0; c0 < W; c0++) {
      let u = 0;
      for (let p = 0; p < H; p++) { line[p] = grid[p * W + c0]; if (line[p] === UNKNOWN) u++; }
      if (!u) continue;
      const c = countPlacements(line, H, cols[c0], 4096);
      if (best === null || c < best.count) { best = { isRow: false, index: c0, count: c }; if (c <= 2) break; }
    }
  }
  let bi = -1;
  if (best) {
    if (ordering === 0) {
      const n = best.isRow ? W : H;
      for (let p = 0; p < n; p++) {
        const idx = best.isRow ? best.index * W + p : p * W + best.index;
        if (grid[idx] === UNKNOWN) { bi = idx; break; }
      }
    } else {
      let bestScore = -1;
      const n = best.isRow ? W : H;
      for (let p = 0; p < n; p++) {
        const idx = best.isRow ? best.index * W + p : p * W + best.index;
        if (grid[idx] !== UNKNOWN) continue;
        const sc = Math.abs(beliefAt(qR, qC, idx) - 0.5);
        if (sc > bestScore) { bestScore = sc; bi = idx; }
      }
    }
  }
  if (bi < 0) {
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) { bi = i; break; }
  }
  if (bi < 0) return null;
  return { bi, first: beliefAt(qR, qC, bi) >= 0.5 ? FILLED : EMPTY };
}

// ---- search -------------------------------------------------------------
// state: { nodes, nodeBudget, exhausted }
function search(grid, W, H, rows, cols, unknown, qR, qC, state, depth, dirty, ordering) {
  state.nodes++;
  if (state.nodes > state.nodeBudget) { state.exhausted = true; return null; }
  let [st, unk] = propagate(grid, W, H, rows, cols, dirty, unknown);
  if (st === 'solved') return grid;
  if (st === 'contradiction') return null;
  unknown = unk;
  // Refresh BP every few levels along the current path (beliefs change
  // slowly as cells are fixed); warm-started sweeps, more at the root
  // where messages start from 0.5.
  if (depth === 0 || depth % 3 === 0) {
    const sweeps = depth === 0 ? 25 : 3;
    for (let s = 0; s < sweeps; s++) bpSweep(grid, W, H, rows, cols, qR, qC);
  }
  const pick = pickBranch(grid, W, H, rows, cols, qR, qC, ordering);
  if (!pick) return null;
  const { bi, first } = pick;
  const r = (bi / W) | 0;
  const c = bi - r * W;
  for (const val of [first, first === FILLED ? EMPTY : FILLED]) {
    const next = grid.slice();
    next[bi] = val;
    const got = search(next, W, H, rows, cols, unknown - 1, qR.slice(), qC.slice(), state, depth + 1, [r, H + c], ordering);
    if (got) return got;
    if (state.exhausted) return null;
  }
  return null;
}

// Shared deterministic work budget for the whole set (functions of size
// only, never of the clock): the sum over puzzles is capped so the run
// stays inside the wall even if every puzzle exhausts its allowance.
const BUDGET = { total: 0, limit: 7000 };
function solvePuzzle(width, height, rows, cols) {
  const cells = width * height;
  // Per-ordering node budgets by size (deterministic, never clock-based).
  const per = cells > 2500 ? 500 : cells > 900 ? 400 : 300;
  let totalNodes = 0;
  let lastGrid = new Int8Array(cells);
  for (let ordering = 0; ordering < 3; ordering++) {
    const grid = new Int8Array(cells);
    const state = {
      nodes: 0,
      nodeBudget: Math.min(per, Math.max(0, BUDGET.limit - BUDGET.total - totalNodes)),
      exhausted: false,
    };
    const qR = new Float64Array(cells).fill(0.5);
    const qC = new Float64Array(cells).fill(0.5);
    const got = search(grid, width, height, rows, cols, cells, qR, qC, state, 0, allLines(width, height), ordering);
    totalNodes += state.nodes;
    if (got) {
      BUDGET.total += totalNodes;
      return { grid: got, solved: true, nodes: totalNodes, exhausted: false };
    }
    lastGrid = grid;
  }
  BUDGET.total += totalNodes;
  const out = lastGrid;
  for (let i = 0; i < out.length; i++) if (out[i] === UNKNOWN) out[i] = EMPTY;
  return { grid: out, solved: false, nodes: totalNodes, exhausted: true };
}

// ---- I/O ----------------------------------------------------------------
function parsePuzzle(text) {
  const lines = text.split('\n');
  const [width, height] = lines[0].trim().split(/\s+/).map(Number);
  const clue = (l) => {
    const t = (l ?? '').trim();
    return t === '' || t === '0' ? [] : t.split(/\s+/).map(Number);
  };
  const rows = [];
  for (let r = 0; r < height; r++) rows.push(clue(lines[1 + r]));
  const cols = [];
  for (let c = 0; c < width; c++) cols.push(clue(lines[1 + height + c]));
  return { width, height, rows, cols };
}

function main() {
  const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
  const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
  for (const id of readdirSync(I).sort()) {
    const { width, height, rows, cols } = parsePuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
    const { grid } = solvePuzzle(width, height, rows, cols);
    const out = [];
    for (let r = 0; r < height; r++) {
      let s = '';
      for (let c = 0; c < width; c++) s += grid[r * width + c] === FILLED ? '#' : '.';
      out.push(s);
    }
    mkdirSync(join(O, id), { recursive: true });
    writeFileSync(join(O, id, 'solution.txt'), out.join('\n') + '\n');
  }
}

main();

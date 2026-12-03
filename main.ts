// Nonogram solver for make.fun "Build the best nonogram solver, 2 Dec 2026".
// One program answers 10 puzzles in one run: reads /input/<id>/puzzle.txt,
// writes /output/<id>/solution.txt ('#' filled, '.' empty, one line per row).
// Deterministic: every budget is counted in work (line solves / search nodes),
// never in wall-clock time, and no randomness is used except a fixed seed.
// Node 22 runs this file directly (plain JavaScript in a .ts file).
//
// Method:
//  - Exact line solving: for each row/column, a forward/backward DP over the
//    clue's block placements finds the cells every consistent placement agrees
//    on. Propagated to a fixed point over dirty lines.
//  - Probing (small/medium puzzles): try each unknown cell both ways; a value
//    that contradicts is ruled out, and cells both trials agree on are set.
//  - Backtracking search with the line that has the fewest consistent
//    placements, branching over that line's placements (or over a single cell
//    when the count is huge), ordered by damped belief-propagation marginals.
//  - Belief propagation: weighted line-DP marginals iterated row<->column
//    with damping, giving per-cell fill probabilities used only to order
//    branches (never to fix cells outright).
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// ---------- puzzle IO ----------

/** Parse puzzle.txt: "<width> <height>", then row clues, then column clues. */
function readPuzzle(text) {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0].split(' ').map(Number);
  const clue = (l) => (l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number));
  const rows = lines.slice(1, 1 + height).map(clue);
  const cols = lines.slice(1 + height, 1 + height + width).map(clue);
  return { width, height, rows, cols };
}

/** solution.txt text for a grid: '#' filled, '.' anything else. */
function gridText(puzzle, grid) {
  const out = [];
  for (let y = 0; y < puzzle.height; y++) {
    let row = '';
    for (let x = 0; x < puzzle.width; x++) row += grid[y * puzzle.width + x] === FILLED ? '#' : '.';
    out.push(row);
  }
  return out.join('\n') + '\n';
}

/** Whether a fully known grid satisfies every clue. */
function verify(puzzle, grid) {
  const { width: W, height: H, rows, cols } = puzzle;
  const clueOf = (cells) => {
    const o = [];
    let r = 0;
    for (const c of cells) {
      if (c === FILLED) r++;
      else if (r > 0) { o.push(r); r = 0; }
    }
    if (r > 0) o.push(r);
    return o;
  };
  const same = (a, b) => a.length === b.length && a.every((v, i) => v === b[i]);
  for (let y = 0; y < H; y++) if (!same(clueOf(grid.subarray(y * W, (y + 1) * W)), rows[y])) return false;
  for (let x = 0; x < W; x++) {
    if (!same(clueOf(Array.from({ length: H }, (_, y) => grid[y * W + x])), cols[x])) return false;
  }
  return true;
}

// ---------- exact line solving ----------

// Scratch buffers reused by every line solve of one puzzle (no allocation in
// the hot loop). Sized for the puzzle's longest line and longest clue.
function makeScratch(maxL, maxK) {
  return {
    emptyBefore: new Int32Array(maxL + 1),
    filledBefore: new Int32Array(maxL + 1),
    fwd: new Uint8Array((maxK + 1) * (maxL + 1)),
    bwd: new Uint8Array((maxK + 1) * (maxL + 2)),
    canEmpty: new Uint8Array(maxL),
    fillMark: new Int32Array(maxL + 1),
    fwdC: new Float64Array((maxK + 1) * (maxL + 1)),
    rowBuf: new Int8Array(maxL),
    rowOut: new Int8Array(maxL),
    colBuf: new Int8Array(maxL),
    colOut: new Int8Array(maxL),
    tmp: new Int8Array(maxL),
  };
}

/**
 * One line solved exactly: `line` (cells) against `clue`. Writes the cells
 * every consistent placement agrees on into `out`, answers true; answers
 * false when no placement fits (a contradiction).
 */
function solveLine(line, clue, out, s) {
  const L = line.length;
  const k = clue.length;
  const { emptyBefore, filledBefore, fwd, bwd, canEmpty, fillMark } = s;
  // The DP tables are reused across calls: zero the ranges this call uses
  // (fwd[j][0] and bwd[j][L] are read but never written by the recurrences).
  const W1 = L + 1;
  const W2 = L + 2;
  fwd.fill(0, 0, (k + 1) * W1);
  bwd.fill(0, 0, (k + 1) * W2);
  canEmpty.fill(0, 0, L);
  fillMark.fill(0, 0, L + 1);
  for (let i = 0; i < L; i++) {
    emptyBefore[i + 1] = emptyBefore[i] + (line[i] === EMPTY ? 1 : 0);
    filledBefore[i + 1] = filledBefore[i] + (line[i] === FILLED ? 1 : 0);
  }
  const noEmpty = (a, b) => emptyBefore[b] - emptyBefore[a] === 0;
  const noFilled = (a, b) => filledBefore[b] - filledBefore[a] === 0;
  for (let i = 0; i <= L; i++) fwd[i] = noFilled(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    for (let i = 1; i <= L; i++) {
      let ok = fwd[j * W1 + i - 1] === 1 && line[i - 1] !== FILLED;
      const st = i - len;
      if (!ok && st >= 0 && noEmpty(st, i)) {
        if (j === 1) ok = fwd[st] === 1;
        else ok = st >= 1 && line[st - 1] !== FILLED && fwd[(j - 1) * W1 + st - 1] === 1;
      }
      fwd[j * W1 + i] = ok ? 1 : 0;
    }
  }
  if (fwd[k * W1 + L] !== 1) return false;
  for (let i = 0; i <= L; i++) bwd[k * W2 + i] = noFilled(i, L) ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    for (let i = L - 1; i >= 0; i--) {
      let ok = line[i] !== FILLED && bwd[j * W2 + i + 1] === 1;
      const e = i + len;
      if (!ok && e <= L && noEmpty(i, e)) {
        if (j === k - 1) ok = bwd[k * W2 + e] === 1;
        else ok = e < L && line[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1;
      }
      bwd[j * W2 + i] = ok ? 1 : 0;
    }
  }
  for (let c = 0; c < L; c++) {
    if (line[c] === FILLED) { canEmpty[c] = 0; continue; }
    let ce = 0;
    for (let j = 0; j <= k; j++) {
      if (fwd[j * W1 + c] === 1 && bwd[j * W2 + c + 1] === 1) { ce = 1; break; }
    }
    canEmpty[c] = ce;
  }
  for (let i = 0; i <= L; i++) fillMark[i] = 0;
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let st = 0; st + len <= L; st++) {
      if (!noEmpty(st, st + len)) continue;
      const left = j === 0 ? fwd[st] === 1 : st >= 1 && line[st - 1] !== FILLED && fwd[j * W1 + st - 1] === 1;
      if (!left) continue;
      const e = st + len;
      const right = j === k - 1 ? bwd[k * W2 + e] === 1 : e < L && line[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1;
      if (!right) continue;
      fillMark[st]++;
      fillMark[e]--;
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += fillMark[c];
    const f = run > 0;
    const e = canEmpty[c] === 1;
    if (!f && !e) return false;
    out[c] = f && e ? UNKNOWN : f ? FILLED : EMPTY;
  }
  return true;
}

/**
 * Line solving to a fixed point on `grid` (changed in place), from the dirty
 * lines given (all of them by default). Returns 'solved' | 'stuck' |
 * 'contradiction'. `stats.lines` counts the line solves spent.
 */
function propagate(puzzle, grid, s, stats, dirtyRows, dirtyCols) {
  const { width: W, height: H, rows, cols } = puzzle;
  const rowDirty = dirtyRows ?? new Uint8Array(H).fill(1);
  const colDirty = dirtyCols ?? new Uint8Array(W).fill(1);
  const { rowBuf, rowOut, colBuf, colOut } = s;
  for (let more = true; more;) {
    more = false;
    for (let y = 0; y < H; y++) {
      if (!rowDirty[y]) continue;
      rowDirty[y] = 0;
      let unknown = 0;
      for (let x = 0; x < W; x++) { rowBuf[x] = grid[y * W + x]; if (rowBuf[x] === UNKNOWN) unknown++; }
      if (unknown === 0) continue;
      stats.lines++;
      // NB: pass views of the exact line length: the scratch buffers are
      // sized maxL, and solveLine takes L from line.length.
      if (!solveLine(rowBuf.subarray(0, W), rows[y], rowOut.subarray(0, W), s)) return 'contradiction';
      for (let x = 0; x < W; x++) {
        if (rowOut[x] !== rowBuf[x]) { grid[y * W + x] = rowOut[x]; colDirty[x] = 1; more = true; }
      }
    }
    for (let x = 0; x < W; x++) {
      if (!colDirty[x]) continue;
      colDirty[x] = 0;
      let unknown = 0;
      for (let y = 0; y < H; y++) { colBuf[y] = grid[y * W + x]; if (colBuf[y] === UNKNOWN) unknown++; }
      if (unknown === 0) continue;
      stats.lines++;
      if (!solveLine(colBuf.subarray(0, H), cols[x], colOut.subarray(0, H), s)) return 'contradiction';
      for (let y = 0; y < H; y++) {
        if (colOut[y] !== colBuf[y]) { grid[y * W + x] = colOut[y]; rowDirty[y] = 1; more = true; }
      }
    }
  }
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 'stuck';
  return verify(puzzle, grid) ? 'solved' : 'contradiction';
}

// ---------- placement counting and enumeration ----------

/** Number of placements of `clue` consistent with `line`'s known cells (capped). */
function countPlacements(line, clue, cap, s) {
  const L = line.length;
  const k = clue.length;
  const W = L + 1;
  const fwd = s.fwdC;
  fwd.fill(0, 0, (k + 1) * W); // reused across calls; fwd[j][0] is read, never written
  const emptyOk = (a, b) => { for (let i = a; i < b; i++) if (line[i] === EMPTY) return false; return true; };
  const filledOk = (a, b) => { for (let i = a; i < b; i++) if (line[i] === FILLED) return false; return true; };
  for (let i = 0; i <= L; i++) fwd[i] = filledOk(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    for (let i = 1; i <= L; i++) {
      let v = 0;
      if (fwd[j * W + i - 1] && line[i - 1] !== FILLED) v += fwd[j * W + i - 1];
      const st = i - len;
      if (st >= 0 && emptyOk(st, i)) {
        if (j === 1) v += fwd[st];
        else if (st >= 1 && line[st - 1] !== FILLED) v += fwd[(j - 1) * W + st - 1];
      }
      fwd[j * W + i] = Math.min(cap, v);
    }
  }
  return fwd[k * W + L];
}

/** All placements of `clue` consistent with `line`'s known cells (up to cap). */
function enumPlacements(line, clue, cap) {
  const L = line.length;
  const k = clue.length;
  const out = [];
  const cur = new Int8Array(L).fill(EMPTY);
  function rec(j, pos) {
    if (out.length >= cap) return;
    if (j === k) {
      for (let i = pos; i < L; i++) if (line[i] === FILLED) return;
      out.push(cur.slice());
      return;
    }
    const len = clue[j];
    let rem = 0;
    for (let t = j + 1; t < k; t++) rem += clue[t] + 1;
    for (let st = pos; st + len + rem <= L; st++) {
      let ok = true;
      for (let i = pos; i < st; i++) if (line[i] === FILLED) { ok = false; break; }
      if (!ok) break;
      for (let i = st; i < st + len; i++) if (line[i] === EMPTY) { ok = false; break; }
      if (!ok) continue;
      if (st + len < L && line[st + len] === FILLED) continue;
      for (let i = st; i < st + len; i++) cur[i] = FILLED;
      rec(j + 1, st + len + 1);
      for (let i = st; i < st + len; i++) cur[i] = EMPTY;
      if (out.length >= cap) return;
    }
  }
  rec(0, 0);
  return out;
}

// ---------- probing ----------

/** Line solving with one cell set, on a copy: the copy and its status. */
function trial(puzzle, grid, s, stats, cell, value, budget) {
  const g = grid.slice();
  g[cell] = value;
  const { width: W, height: H } = puzzle;
  const dr = new Uint8Array(H);
  const dc = new Uint8Array(W);
  dr[(cell / W) | 0] = 1;
  dc[cell % W] = 1;
  const st = { lines: 0 };
  const r = propagate(puzzle, g, s, st, dr, dc);
  stats.lines += st.lines;
  return { grid: g, status: r, work: st.lines };
}

/**
 * Probing on `grid` (changed in place): line solving, then each unknown cell
 * tried filled and empty; a value that contradicts is ruled out, the cells
 * both trials agree on are set, until a full pass moves nothing. Stops at
 * `budget` line solves with status 'stuck'. Returns {status, work}.
 */
function probe(puzzle, grid, s, stats, budget) {
  let work = 0;
  let st = { lines: 0 };
  let r = propagate(puzzle, grid, s, st);
  work += st.lines;
  stats.lines += st.lines;
  if (r !== 'stuck' || work > budget) return { status: r, work };
  for (let moved = true; moved;) {
    moved = false;
    for (let cell = 0; cell < grid.length; cell++) {
      if (grid[cell] !== UNKNOWN) continue;
      const a = trial(puzzle, grid, s, stats, cell, FILLED, budget - work);
      work += a.work;
      if (a.status === 'solved') { grid.set(a.grid); return { status: 'solved', work }; }
      const b = trial(puzzle, grid, s, stats, cell, EMPTY, budget - work);
      work += b.work;
      if (work > budget) return { status: 'stuck', work };
      if (b.status === 'solved' && a.status === 'contradiction') {
        grid.set(b.grid);
        return { status: 'solved', work };
      }
      if (a.status === 'contradiction' && b.status === 'contradiction') return { status: 'contradiction', work };
      let changed = false;
      if (a.status === 'contradiction') { grid.set(b.grid); changed = true; }
      else if (b.status === 'contradiction') { grid.set(a.grid); changed = true; }
      else {
        for (let i = 0; i < grid.length; i++) {
          if (grid[i] === UNKNOWN && a.grid[i] !== UNKNOWN && a.grid[i] === b.grid[i]) {
            grid[i] = a.grid[i];
            changed = true;
          }
        }
        if (changed) {
          st = { lines: 0 };
          r = propagate(puzzle, grid, s, st);
          work += st.lines;
          stats.lines += st.lines;
          if (r !== 'stuck') return { status: r, work };
        }
      }
      if (changed) moved = true;
    }
  }
  return { status: 'stuck', work };
}

// ---------- plain search (small/medium puzzles) ----------

/** The unknown cell to branch on: first unknown cell of the sparsest line. */
function branchCell(puzzle, grid) {
  const { width: W, height: H } = puzzle;
  let best = -1;
  let bestCount = Infinity;
  for (let y = 0; y < H; y++) {
    let n = 0;
    let first = -1;
    for (let x = 0; x < W; x++) if (grid[y * W + x] === UNKNOWN) { n++; if (first < 0) first = y * W + x; }
    if (n > 0 && n < bestCount) { bestCount = n; best = first; }
  }
  for (let x = 0; x < W; x++) {
    let n = 0;
    let first = -1;
    for (let y = 0; y < H; y++) if (grid[y * W + x] === UNKNOWN) { n++; if (first < 0) first = y * W + x; }
    if (n > 0 && n < bestCount) { bestCount = n; best = first; }
  }
  return best;
}

/** Depth-first search over line solving; at most `limit` solutions, `budget` nodes. */
function searchPlain(puzzle, s, stats, start, limit, nodeBudget) {
  const solutions = [];
  let nodes = 0;
  let out = false;
  const visit = (grid) => {
    if (out || solutions.length >= limit) return;
    nodes++;
    if (nodes > nodeBudget) { out = true; return; }
    const st = { lines: 0 };
    const status = propagate(puzzle, grid, s, st);
    stats.lines += st.lines;
    if (status === 'contradiction') return;
    if (status === 'solved') { solutions.push(grid); return; }
    const cell = branchCell(puzzle, grid);
    if (cell < 0) return;
    for (const v of [FILLED, EMPTY]) {
      const g = grid.slice();
      g[cell] = v;
      visit(g);
      if (out || solutions.length >= limit) return;
    }
  };
  visit(start ? start.slice() : new Int8Array(puzzle.width * puzzle.height));
  return { solutions, nodes, complete: !out };
}

// ---------- belief propagation (weighted line marginals) ----------

const NEG = -1e100;
function logAdd(a, b) {
  if (a === NEG) return b;
  if (b === NEG) return a;
  const m = Math.max(a, b);
  return m + Math.log(Math.exp(a - m) + Math.exp(b - m));
}

/**
 * Weighted line marginals: P(cell filled) over the line's placements, where a
 * placement's weight is exp(sum of logOdds over its filled cells). `fixed`
 * holds known cells (0 unknown, 1 filled, 2 empty). Exact forward/backward
 * DP in log space; null when no placement fits.
 */
function lineMarginals(clue, L, logOdds, fixed) {
  const k = clue.length;
  const W = L + 1;
  const fwd = new Float64Array((k + 1) * W).fill(NEG);
  const bwd = new Float64Array((k + 1) * W).fill(NEG);
  const fillW = new Float64Array(L);
  for (let i = 0; i < L; i++) {
    if (fixed[i] === 2) fillW[i] = NEG;
    else fillW[i] = logOdds[i];
  }
  const fillPref = new Float64Array(L + 1);
  for (let i = 0; i < L; i++) fillPref[i + 1] = fillPref[i] + fillW[i];
  const blockW = (a, b) => {
    for (let i = a; i < b; i++) if (fixed[i] === 2) return NEG;
    return fillPref[b] - fillPref[a];
  };
  fwd[0] = 0;
  for (let i = 1; i <= L; i++) fwd[i] = fixed[i - 1] === 1 ? NEG : fwd[i - 1];
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    for (let i = 1; i <= L; i++) {
      let v = NEG;
      if (fixed[i - 1] !== 1) v = logAdd(v, fwd[j * W + i - 1]);
      const st = i - len;
      if (st >= 0) {
        const bw = blockW(st, i);
        if (bw !== NEG) {
          if (j === 1) {
            if (st === 0) v = logAdd(v, bw);
            else if (fixed[st - 1] !== 1) v = logAdd(v, fwd[st - 1] + bw);
          } else if (st >= 1 && fixed[st - 1] !== 1) {
            v = logAdd(v, fwd[(j - 1) * W + st - 1] + bw);
          }
        }
      }
      fwd[j * W + i] = v;
    }
  }
  const logZ = fwd[k * W + L];
  if (logZ === NEG) return null;
  for (let i = 0; i <= L; i++) {
    let bad = false;
    for (let t = i; t < L; t++) if (fixed[t] === 1) { bad = true; break; }
    bwd[k * W + i] = bad ? NEG : 0;
  }
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    for (let i = L - 1; i >= 0; i--) {
      let v = NEG;
      if (fixed[i] !== 1) v = logAdd(v, bwd[j * W + i + 1]);
      const e = i + len;
      if (e <= L) {
        const bw = blockW(i, e);
        if (bw !== NEG) {
          if (j === k - 1) {
            if (e === L) v = logAdd(v, bw);
            else if (fixed[e] !== 1) v = logAdd(v, bw + bwd[(j + 1) * W + e + 1]);
          } else if (e < L && fixed[e] !== 1) {
            v = logAdd(v, bw + bwd[(j + 1) * W + e + 1]);
          }
        }
      }
      bwd[j * W + i] = v;
    }
  }
  const marg = new Float64Array(L).fill(0);
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let st = 0; st + len <= L; st++) {
      const bw = blockW(st, st + len);
      if (bw === NEG) continue;
      const e = st + len;
      let left;
      let right;
      if (j === 0) left = st === 0 ? 0 : fixed[st - 1] !== 1 ? fwd[st - 1] : NEG;
      else left = st >= 1 && fixed[st - 1] !== 1 ? fwd[j * W + st - 1] : NEG;
      if (left === NEG) continue;
      if (j === k - 1) right = e === L ? 0 : fixed[e] !== 1 ? bwd[k * W + e] : NEG;
      else right = e < L && fixed[e] !== 1 ? bwd[(j + 1) * W + e + 1] : NEG;
      if (right === NEG) continue;
      const w = Math.exp(left + bw + right - logZ);
      for (let c = st; c < e; c++) marg[c] += w;
    }
  }
  return marg;
}

/** Damped belief propagation: iterate row/col marginals, return P(filled) per cell. */
function bpDamped(puzzle, fixed, rounds, damp) {
  const { width: W, height: H, rows, cols } = puzzle;
  const rowMsg = new Float64Array(W * H);
  const colMsg = new Float64Array(W * H);
  const tmp = new Float64Array(Math.max(W, H));
  for (let r = 0; r < rounds; r++) {
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) tmp[x] = colMsg[y * W + x];
      const f = new Int8Array(W);
      for (let x = 0; x < W; x++) f[x] = fixed[y * W + x];
      const m = lineMarginals(rows[y], W, tmp, f);
      if (!m) return null;
      for (let x = 0; x < W; x++) {
        const q = Math.min(0.999999, Math.max(0.000001, m[x]));
        const lo = Math.log(q / (1 - q));
        rowMsg[y * W + x] = damp * rowMsg[y * W + x] + (1 - damp) * lo;
      }
    }
    for (let x = 0; x < W; x++) {
      for (let y = 0; y < H; y++) tmp[y] = rowMsg[y * W + x];
      const f = new Int8Array(H);
      for (let y = 0; y < H; y++) f[y] = fixed[y * W + x];
      const m = lineMarginals(cols[x], H, tmp, f);
      if (!m) return null;
      for (let y = 0; y < H; y++) {
        const q = Math.min(0.999999, Math.max(0.000001, m[y]));
        const lo = Math.log(q / (1 - q));
        colMsg[y * W + x] = damp * colMsg[y * W + x] + (1 - damp) * lo;
      }
    }
  }
  const marg = new Float64Array(W * H);
  for (let i = 0; i < W * H; i++) {
    const lo = rowMsg[i] + colMsg[i];
    marg[i] = 1 / (1 + Math.exp(-lo));
  }
  return marg;
}

// ---------- BP-guided search (large puzzles) ----------

/**
 * Depth-first search for large puzzles: at each node propagate, then branch
 * on the line with the fewest consistent placements (exact DP count). When
 * that count is small, branch over the line's placements, most likely under
 * the BP marginals first; when it is huge, branch on the line's most
 * uncertain unknown cell, likely value first. Bounded by `nodeBudget` nodes.
 */
function searchBig(puzzle, s, stats, marg, nodeBudget) {
  const { width: W, height: H } = puzzle;
  const lo = new Float64Array(W * H);
  for (let i = 0; i < W * H; i++) {
    const q = Math.min(0.999, Math.max(0.001, marg[i]));
    lo[i] = Math.log(q / (1 - q));
  }
  let nodes = 0;
  let out = false;
  const dfs = (g) => {
    nodes++;
    if (nodes > nodeBudget) { out = true; return null; }
    const st = { lines: 0 };
    const status = propagate(puzzle, g, s, st);
    stats.lines += st.lines;
    if (status === 'contradiction') return null;
    if (status === 'solved') return g;
    // Line with fewest consistent placements (exact counts, ties: fewer unknowns).
    let best = null;
    const tmp = s.tmp;
    const consider = (isRow, idx, L, clue) => {
      for (let i = 0; i < L; i++) tmp[i] = isRow ? g[idx * W + i] : g[i * W + idx];
      let unk = 0;
      for (let i = 0; i < L; i++) if (tmp[i] === UNKNOWN) unk++;
      if (unk === 0) return;
      const c = countPlacements(tmp.subarray(0, L), clue, 1e12, s);
      if (c < 2) return;
      if (!best || c < best.count || (c === best.count && unk < best.unk)) best = { isRow, idx, count: c, unk };
    };
    for (let y = 0; y < H; y++) consider(true, y, W, puzzle.rows[y]);
    for (let x = 0; x < W; x++) consider(false, x, H, puzzle.cols[x]);
    if (!best) return null;
    const L = best.isRow ? W : H;
    const line = new Int8Array(L);
    if (best.isRow) for (let x = 0; x < W; x++) line[x] = g[best.idx * W + x];
    else for (let y = 0; y < H; y++) line[y] = g[y * W + best.idx];
    const clue = best.isRow ? puzzle.rows[best.idx] : puzzle.cols[best.idx];
    if (best.count > 200) {
      // Single-cell branch: most uncertain unknown cell of this line.
      let bi = -1;
      let bd = Infinity;
      for (let i = 0; i < L; i++) {
        if (line[i] !== UNKNOWN) continue;
        const d = Math.abs(marg[best.isRow ? best.idx * W + i : i * W + best.idx] - 0.5);
        if (d < bd) { bd = d; bi = i; }
      }
      if (bi < 0) return null;
      const cell = best.isRow ? best.idx * W + bi : bi * W + best.idx;
      const first = marg[cell] >= 0.5 ? FILLED : EMPTY;
      for (const v of [first, 3 - first]) {
        const g2 = g.slice();
        g2[cell] = v;
        const r = dfs(g2);
        if (r) return r;
        if (out) return null;
      }
      return null;
    }
    const pls = enumPlacements(line, clue, 100000);
    const scored = pls.map((pl) => {
      let sc = 0;
      if (best.isRow) {
        for (let x = 0; x < W; x++) { const i = best.idx * W + x; sc += pl[x] === FILLED ? lo[i] : -lo[i]; }
      } else {
        for (let y = 0; y < H; y++) { const i = y * W + best.idx; sc += pl[y] === FILLED ? lo[i] : -lo[i]; }
      }
      return { pl, sc };
    });
    scored.sort((a, b) => b.sc - a.sc);
    for (const { pl } of scored) {
      const g2 = g.slice();
      if (best.isRow) for (let x = 0; x < W; x++) g2[best.idx * W + x] = pl[x];
      else for (let y = 0; y < H; y++) g2[y * W + best.idx] = pl[y];
      const r = dfs(g2);
      if (r) return r;
      if (out) return null;
    }
    return null;
  };
  const sol = dfs(new Int8Array(W * H));
  return { solution: sol, nodes, complete: !out };
}

// ---------- per-puzzle driver ----------

// Work budgets (deterministic: counted in line solves / nodes, never time).
// Sized so the whole 10-puzzle set finishes well inside the 60 s wall even
// on a slower grading machine: the big puzzles do not solve at 6k nodes or
// at 20k, so their budget is kept small; the small puzzles settle in far
// less than these caps on the practice set.
const PROBE_BUDGET_SMALL = 300000;  // line solves, small/medium puzzles
const SEARCH_NODES_SMALL = 20000;   // plain-search nodes, small/medium
const BP_ROUNDS = 10;
const BP_DAMP = 0.8;
const SEARCH_NODES_BIG = 600;       // BP-guided search nodes, large puzzles
const SMALL_CELLS = 2500;           // at most 50x50 counts as small/medium

/** Solve one puzzle; always returns a grid (possibly partial). */
function solvePuzzle(puzzle) {
  const { width: W, height: H, rows, cols } = puzzle;
  let maxK = 0;
  for (const c of rows) if (c.length > maxK) maxK = c.length;
  for (const c of cols) if (c.length > maxK) maxK = c.length;
  const s = makeScratch(Math.max(W, H), maxK);
  const stats = { lines: 0 };
  const grid = new Int8Array(W * H);
  if (W * H <= SMALL_CELLS) {
    // Probe hard, then finish with plain search. This solves the practice
    // set's puzzles up to 50 a side.
    const pr = probe(puzzle, grid, s, stats, PROBE_BUDGET_SMALL);
    if (pr.status === 'solved') return { grid, solved: true, stats };
    if (pr.status === 'stuck') {
      const sr = searchPlain(puzzle, s, stats, grid, 1, SEARCH_NODES_SMALL);
      if (sr.solutions.length > 0) return { grid: sr.solutions[0], solved: true, stats };
    }
    return { grid, solved: false, stats };
  }
  // Large puzzles: belief propagation once, then BP-guided search.
  const marg = bpDamped(puzzle, grid, BP_ROUNDS, BP_DAMP);
  if (marg) {
    const br = searchBig(puzzle, s, stats, marg, SEARCH_NODES_BIG);
    if (br.solution) return { grid: br.solution, solved: true, stats };
  }
  // Fallback: plain propagation's partial grid (valid format, may score 0).
  const st = { lines: 0 };
  propagate(puzzle, grid, s, st);
  stats.lines += st.lines;
  return { grid, solved: false, stats };
}

// ---------- main ----------

for (const id of readdirSync(INPUT_DIR).sort()) {
  const puzzle = readPuzzle(readFileSync(join(INPUT_DIR, id, 'puzzle.txt'), 'utf8'));
  const { grid } = solvePuzzle(puzzle);
  mkdirSync(join(OUTPUT_DIR, id), { recursive: true });
  writeFileSync(join(OUTPUT_DIR, id, 'solution.txt'), gridText(puzzle, grid));
}

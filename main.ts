// Nonogram solver — Douglas-Rachford divide-and-concur.
//
// One real-valued grid x is relaxed between the two halves of the puzzle:
// project x onto the column clues, reflect, project onto the row clues,
// then step x toward the difference of the two projections with a
// decaying step size beta. When the two projections agree on every cell,
// the rounded grid satisfies every clue and is verified independently.
// Attempts are driven by a fixed iteration budget only (no clock, no
// Math.random): a small seeded LCG supplies every random draw, so two
// runs produce byte-identical output.
//
// Schedule (per puzzle, in instance order):
//   small (side <= 30):  cap 500,  seeds 1..2
//   mid   (side <= 50):  cap 3000, seeds 1..3
//   large (side <= 70):  cap 3000, seeds 1..3
// Cold attempts run round-robin by seed — every puzzle gets seed 1 before
// any puzzle gets seed 2 — so one hopeless puzzle cannot starve the rest
// of the set of their lottery shots. Warm restarts (large only, after all
// cold rounds) retry from the best grid seen so far plus +-0.1 noise,
// cap 3000; round 1 needs best agreement >= 98%, round 2 >= 99%.
// Global budget 28000 iterations; an attempt is never started unless the
// full cap fits in the remaining budget (a truncated attempt almost never
// solves). beta follows a sqrt decay 0.5 -> 0.05 over each attempt. When the best
// agreement stalls for more than 150 iterations, disagreeing cells are
// re-randomised with probability 0.5 plus 2% of all cells (seeded kick).
//
// Node 22+, stdlib only. Reads MAKEFUN_INPUT_DIR (default /input), writes
// MAKEFUN_OUTPUT_DIR (default /output), one solution.txt per instance.

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

// ---------------------------------------------------------------------------
// Deterministic RNG: 32-bit LCG, uniform draws in [0, 1).
// ---------------------------------------------------------------------------
function makeRng(seed) {
  let s = seed >>> 0;
  return function () {
    s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
    return s / 4294967296;
  };
}

// ---------------------------------------------------------------------------
// Puzzle parsing. puzzle.txt: "W H", then H row clue lines, then W column
// clue lines; an empty clue is written as "0".
// ---------------------------------------------------------------------------
function parsePuzzle(text) {
  const lines = text.split('\n');
  const dims = lines[0].trim().split(/\s+/).map(Number);
  const W = dims[0];
  const H = dims[1];
  const clue = (line) => {
    const parts = line.trim().split(/\s+/).filter((t) => t.length > 0);
    if (parts.length === 1 && parts[0] === '0') return [];
    return parts.map(Number);
  };
  const rows = [];
  const cols = [];
  for (let i = 0; i < H; i++) rows.push(clue(lines[1 + i] || '0'));
  for (let j = 0; j < W; j++) cols.push(clue(lines[1 + H + j] || '0'));
  return { W, H, rows, cols };
}

// ---------------------------------------------------------------------------
// Line projection: nearest binary pattern satisfying `blocks`, minimising
// sum (v[i] - p[i])^2. Since sum v[i]^2 is constant for the line, this is
// the same as minimising sum over filled cells of w[i] = 1 - 2*v[i].
//
// Dynamic program over blocks with pruned feasible ranges: block j may
// only end inside [lo[j], hi[j]], where lo/hi come from the block lengths
// and the line length. dp[j][i] is the best cost of placing the first j
// blocks inside the first i cells; ch records whether block j ends at i.
// The line's values are read from `src` at base + i*stride and the binary
// result is written to `out` at outBase + i*outStride, so callers pass
// their grids directly with no temporary copies.
// `scr` carries reusable scratch arrays so no allocation happens per line.
// ---------------------------------------------------------------------------
function projectLine(src, base, stride, n, blocks, out, outBase, outStride, scr) {
  const m = blocks.length;
  const W = n + 1;
  const P = scr.P;
  const dp = scr.dp;
  const ch = scr.ch;
  P[0] = 0;
  for (let i = 0; i < n; i++) P[i + 1] = P[i] + (1 - 2 * src[base + i * stride]);
  for (let k = 0; k < n; k++) out[outBase + k * outStride] = 0;
  if (m === 0) return;
  // Prefix sums of block lengths, for the feasible end ranges.
  let sum = 0;
  const sums = scr.sums;
  sums[0] = 0;
  for (let j = 0; j < m; j++) {
    sum += blocks[j];
    sums[j + 1] = sum;
  }
  const total = sums[m];
  // Row 0 (no blocks placed): cost 0 everywhere.
  for (let i = 0; i <= n; i++) dp[i] = 0;
  for (let j = 1; j <= m; j++) {
    const row = j * W;
    const prevRow = (j - 1) * W;
    const b = blocks[j - 1];
    // Earliest exclusive end of block j, latest exclusive end of block j.
    const lo = sums[j] + (j - 1);
    const hi = n - (total - sums[j] + (m - j));
    // prevBest holds dp[j][i-1] from the previous step (Infinity before
    // the first feasible i); the empty transition just carries it.
    let prevBest = Infinity;
    for (let i = lo; i <= hi; i++) {
      let best = prevBest;
      // Block j ends at i: it starts at prev, cell prev-1 (if any) is the
      // mandatory empty gap, and the block costs P[i] - P[prev].
      const prev = i - b;
      const baseCost = dp[prevRow + (prev > 0 ? prev - 1 : 0)];
      const cand = baseCost + (P[i] - P[prev]);
      let c = 0;
      if (cand < best) {
        best = cand;
        c = 1;
      }
      dp[row + i] = best;
      ch[row + i] = c;
      prevBest = best;
    }
  }
  // Backtrack from the end of the line: for each block, walk down over
  // empty cells until the recorded block end, place the block, then
  // continue before its mandatory gap cell.
  let i = n;
  for (let j = m; j >= 1; j--) {
    const row = j * W;
    const b = blocks[j - 1];
    const lo = sums[j] + (j - 1);
    const hi = n - (total - sums[j] + (m - j));
    if (i > hi) i = hi;
    while (i >= lo && ch[row + i] !== 1) i--;
    const prev = i - b;
    for (let k = prev; k < i; k++) out[outBase + k * outStride] = 1;
    i = prev > 0 ? prev - 1 : 0;
  }
}

// ---------------------------------------------------------------------------
// Independent verification: does binary grid `g` satisfy every row and
// column clue exactly?
// ---------------------------------------------------------------------------
function runsOf(line, n) {
  const runs = [];
  let cur = 0;
  for (let i = 0; i < n; i++) {
    if (line[i] === 1) cur++;
    else if (cur > 0) {
      runs.push(cur);
      cur = 0;
    }
  }
  if (cur > 0) runs.push(cur);
  return runs;
}

function verifyGrid(g, W, H, rows, cols) {
  for (let i = 0; i < H; i++) {
    const runs = runsOf(g.subarray(i * W, i * W + W), W);
    const clue = rows[i];
    if (runs.length !== clue.length) return false;
    for (let k = 0; k < runs.length; k++) if (runs[k] !== clue[k]) return false;
  }
  for (let j = 0; j < W; j++) {
    const col = new Uint8Array(H);
    for (let i = 0; i < H; i++) col[i] = g[i * W + j];
    const runs = runsOf(col, H);
    const clue = cols[j];
    if (runs.length !== clue.length) return false;
    for (let k = 0; k < runs.length; k++) if (runs[k] !== clue[k]) return false;
  }
  return true;
}

// ---------------------------------------------------------------------------
// One Douglas-Rachford attempt.
//   cap   : iteration cap for this attempt
//   seed  : LCG seed for all randomness in this attempt
//   warmFrom: binary grid to restart from (warm restart) or null (cold)
// Returns { solved, grid, agree, iters } where grid is the best-agreement
// binary grid seen (the row projection at that moment), agree is the best
// agreement fraction, and iters is the number of iterations actually run.
// ---------------------------------------------------------------------------
function drAttempt(W, H, rows, cols, cap, seed, warmFrom) {
  const n = W * H;
  const x = new Float64Array(n);
  const y = new Float64Array(n); // column projection (binary 0/1)
  const z = new Float64Array(n); // row projection (binary 0/1)
  const bestGrid = new Uint8Array(n);
  const rng = makeRng(seed);
  if (warmFrom) {
    for (let k = 0; k < n; k++) {
      let v = warmFrom[k] + (rng() * 2 - 1) * 0.1;
      if (v < 0) v = 0;
      else if (v > 1) v = 1;
      x[k] = v;
    }
  } else {
    for (let k = 0; k < n; k++) x[k] = rng();
  }

  // Scratch shared by every line projection in this attempt.
  const maxN = Math.max(W, H);
  let maxB = 0;
  for (const c of rows) if (c.length > maxB) maxB = c.length;
  for (const c of cols) if (c.length > maxB) maxB = c.length;
  const scr = {
    P: new Float64Array(maxN + 1),
    dp: new Float64Array((maxB + 1) * (maxN + 1)),
    ch: new Uint8Array((maxB + 1) * (maxN + 1)),
    sums: new Int32Array(maxB + 1),
  };
  const v = new Float64Array(maxN);

  let bestAgree = -1;
  let lastImprove = 0;
  let solved = false;
  let iters = 0;
  for (let it = 0; it < cap; it++) {
    iters = it + 1;
    const beta = 0.5 - 0.45 * Math.sqrt(it / cap);
    // Project onto the column clues, straight out of x into y.
    for (let j = 0; j < W; j++) {
      projectLine(x, j, W, H, cols[j], y, j, W, scr);
    }
    // Reflect, then project onto the row clues.
    for (let i = 0; i < H; i++) {
      const base = i * W;
      for (let j = 0; j < W; j++) v[j] = 2 * y[base + j] - x[base + j];
      projectLine(v, 0, 1, W, rows[i], z, base, 1, scr);
    }
    // Agreement between the two projections, fused with the
    // Douglas-Rachford update of x.
    let agree = 0;
    for (let k = 0; k < n; k++) {
      if (y[k] === z[k]) agree++;
      x[k] += beta * (z[k] - y[k]);
    }
    if (agree > bestAgree) {
      bestAgree = agree;
      for (let k = 0; k < n; k++) bestGrid[k] = z[k];
      lastImprove = it;
      if (agree === n && verifyGrid(bestGrid, W, H, rows, cols)) {
        solved = true;
        break;
      }
    }
    // Stall kick: re-randomise disagreeing cells (p = 0.5) plus 2% of
    // all cells, all draws from the seeded stream.
    if (it - lastImprove > 150) {
      for (let k = 0; k < n; k++) {
        if (y[k] !== z[k] && rng() < 0.5) x[k] = rng();
      }
      for (let k = 0; k < n; k++) {
        if (rng() < 0.02) x[k] = rng();
      }
      lastImprove = it;
    }
  }
  return { solved, grid: bestGrid, agree: bestAgree / n, iters };
}

// ---------------------------------------------------------------------------
// Driver: solve every instance in the input directory under one global
// iteration budget, and write one solution.txt per instance.
// ---------------------------------------------------------------------------
const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
const GLOBAL_BUDGET = 28000;

function seedFor(idx, num) {
  return (((idx + 1) * 1000003) ^ (num * 9176) ^ 0x12345) >>> 0;
}

function main() {
  let budget = GLOBAL_BUDGET;
  const ids = readdirSync(INPUT_DIR).sort();
  const puzzles = ids.map((id, idx) => {
    const text = readFileSync(join(INPUT_DIR, id, 'puzzle.txt'), 'utf8');
    const { W, H, rows, cols } = parsePuzzle(text);
    const maxSide = Math.max(W, H);
    const tier = maxSide <= 30 ? 'small' : maxSide <= 50 ? 'mid' : 'large';
    const cap = tier === 'small' ? 500 : 3000;
    const seeds = tier === 'small' ? [1, 2] : [1, 2, 3];
    return { id, idx, W, H, rows, cols, tier, cap, seeds, solved: false, bestGrid: null, bestAgree: -1 };
  });

  // Cold attempts, round-robin by seed: every puzzle gets seed 1 before
  // any puzzle gets seed 2, so one hopeless puzzle cannot starve the
  // rest of the set of their first (or second) lottery shot.
  for (let round = 0; round < 3; round++) {
    for (const p of puzzles) {
      if (p.solved) continue;
      if (round >= p.seeds.length) continue;
      if (budget < p.cap) continue;
      const r = drAttempt(p.W, p.H, p.rows, p.cols, p.cap, seedFor(p.idx, p.seeds[round]), null);
      budget -= r.iters;
      if (r.agree > p.bestAgree) {
        p.bestAgree = r.agree;
        p.bestGrid = r.grid;
      }
      if (r.solved) {
        p.solved = true;
        p.bestGrid = r.grid;
      }
    }
  }

  // Warm restarts for large near-misses only, in instance order.
  for (const p of puzzles) {
    if (p.solved || p.tier !== 'large') continue;
    for (let round = 1; round <= 2; round++) {
      const thresh = round === 1 ? 0.98 : 0.99;
      if (p.bestAgree < thresh) break;
      if (budget < 3000) break;
      const r = drAttempt(p.W, p.H, p.rows, p.cols, 3000, seedFor(p.idx, 100 + round), p.bestGrid);
      budget -= r.iters;
      if (r.agree > p.bestAgree) {
        p.bestAgree = r.agree;
        p.bestGrid = r.grid;
      }
      if (r.solved) {
        p.solved = true;
        p.bestGrid = r.grid;
        break;
      }
    }
  }

  for (const p of puzzles) {
    // Always emit a well-formed grid (all '.' if nothing ran).
    const grid = p.bestGrid || new Uint8Array(p.W * p.H);
    const lines = [];
    for (let i = 0; i < p.H; i++) {
      let line = '';
      for (let j = 0; j < p.W; j++) line += grid[i * p.W + j] === 1 ? '#' : '.';
      lines.push(line);
    }
    mkdirSync(join(OUTPUT_DIR, p.id), { recursive: true });
    writeFileSync(join(OUTPUT_DIR, p.id, 'solution.txt'), lines.join('\n') + '\n');
  }
}

main();

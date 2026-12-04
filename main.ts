// cand10 — parameterised Douglas–Rachford divide-and-concur nonogram solver.
// Written fresh in this session from design prose only (cand6 NOTE/CANDIDATE
// docs + GPT handoff + kit rules). No prior solver implementation was read.
// Node 22, stdlib only: node:fs, node:path. Deterministic: seeded LCG only,
// no clock, no Math.random. Winning parameters are hard-coded literals
// (final submission version — no NG_* env-var configuration).
import { mkdirSync, readFileSync, readdirSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { pathToFileURL } from 'node:url';

// ---------------------------------------------------------------- knobs
// Final submission version: the winning parameter set, hard-coded as
// literals. No environment-variable reads for configuration (the NG_*
// env knobs are gone); betaStart 0.4 is the measured winning value
// (was 0.5 in the parameterised version).
const NG = {
  betaStart: 0.4,
  betaEnd: 0.05,
  kickStall: 150,
  kickP: 0.5,
  kickFrac: 0.02,
  smallCap: 500,
  smallSeeds: 2,
  largeCap: 3000,
  warmGate1: 0.98,
  warmGate2: 0.99,
  warmCap: 3000,
  warmNoise: 0.1,
  budget: 28000,
  warm3: 1,
  warm3Gate: 0.995,
  warm3Cap: 6000,
  probe: 0,
  probeCap: 1500,
  probeAgree: 0.95,
  coldSeeds: 3,
  warmTrunc: 0,
  warmMin: 500,
  skipHopeless: 0,
  skipAgree: 0.95,
};
const DEBUG = false;

// ---------------------------------------------------------------- LCG
export function makeRng(seed: number): () => number {
  let s = seed >>> 0;
  if (s === 0) s = 0x12345678;
  return () => {
    s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
    return s / 4294967296;
  };
}
function seedFor(idx: number, seedNo: number): number {
  let s = (Math.imul(idx + 1, 0x9e3779b1) ^ Math.imul(seedNo + 1, 0x85ebca6b) ^ 0x12345678) >>> 0;
  return s === 0 ? 1 : s;
}

// ---------------------------------------------------------------- puzzle
export interface Puzzle {
  id: string;
  idx: number;
  W: number;
  H: number;
  rows: number[][];
  cols: number[][];
}
export function parsePuzzle(id: string, idx: number, text: string): Puzzle {
  const lines = text.split('\n').map((l) => l.trim()).filter((l) => l.length > 0);
  const [W, H] = lines[0].split(/\s+/).map(Number);
  const rows: number[][] = [];
  const cols: number[][] = [];
  for (let r = 0; r < H; r++) rows.push(parseClue(lines[1 + r]));
  for (let c = 0; c < W; c++) cols.push(parseClue(lines[1 + H + c]));
  return { id, idx, W, H, rows, cols };
}
function parseClue(line: string | undefined): number[] {
  if (line === undefined) return [];
  const nums = line.split(/\s+/).map(Number).filter((n) => Number.isFinite(n));
  if (nums.length === 1 && nums[0] === 0) return [];
  return nums;
}

// ---------------------------------------------------------------- DP line projection
// projectLine(v, vOff, n, runs, out, oOff, tmp): binary placement of `runs`
// on v[vOff..vOff+n) minimising sum over filled cells of (1 - 2*v[i]). DP
// over (runs placed, cells used); placing run k ending at cell i is an O(1)
// step via prefix sums of (1-2v), so the whole projection is O(m*n).
// Offsets (no subarray views) keep the hot loop allocation-free.
export interface LineTmp {
  pref: Float64Array;
  dpP: Float64Array;
  dpC: Float64Array;
  choice: Uint8Array;
  stride: number;
}
export function makeLineTmp(maxN: number, maxM: number): LineTmp {
  const stride = maxN + 1;
  return {
    pref: new Float64Array(maxN + 1),
    dpP: new Float64Array(maxN + 1),
    dpC: new Float64Array(maxN + 1),
    choice: new Uint8Array((maxM + 1) * stride),
    stride,
  };
}
export function projectLine(
  v: ArrayLike<number>,
  vOff: number,
  n: number,
  runs: number[],
  out: Uint8Array,
  oOff: number,
  tmp: LineTmp,
): void {
  const m = runs.length;
  if (m === 0) {
    out.fill(0, oOff, oOff + n);
    return;
  }
  const { pref, choice, stride } = tmp;
  // Two DP rows, alternated by parity of k (no swapping). Row 0 (dpA) is the
  // all-zero "0 runs placed" row. For k runs, minLen(k) = sum(runs[0..k)) +
  // (k-1); cells before it cannot hold k runs, so the i-loop starts there
  // and the feasibility checks of the naive form are provably always true:
  // k==1 reads prev[s] (=0), k>1 reads prev[s-1] with s-1 >= minLen(k-1).
  const dpA = tmp.dpP;
  const dpB = tmp.dpC;
  pref[0] = 0;
  for (let i = 0; i < n; i++) pref[i + 1] = pref[i] + (1 - 2 * v[vOff + i]);
  for (let i = 0; i <= n; i++) dpA[i] = 0;
  const INF = Infinity;
  let sumLen = 0;
  for (let k = 1; k <= m; k++) {
    const len = runs[k - 1];
    sumLen += len;
    const minLen = sumLen + k - 1;
    const prev = k & 1 ? dpA : dpB;
    const cur = k & 1 ? dpB : dpA;
    const chBase = k * stride;
    cur.fill(INF, 0, minLen);
    if (k === 1) {
      for (let i = minLen; i <= n; i++) {
        let best = cur[i - 1]; // cell i-1 empty
        let ch = 0;
        const s = i - len;
        const cand = prev[s] + (pref[i] - pref[s]);
        if (cand < best) {
          best = cand;
          ch = 1;
        }
        cur[i] = best;
        choice[chBase + i] = ch;
      }
    } else {
      for (let i = minLen; i <= n; i++) {
        let best = cur[i - 1]; // cell i-1 empty
        let ch = 0;
        const s = i - len;
        const cand = prev[s - 1] + (pref[i] - pref[s]); // one forced gap
        if (cand < best) {
          best = cand;
          ch = 1;
        }
        cur[i] = best;
        choice[chBase + i] = ch;
      }
    }
  }
  out.fill(0, oOff, oOff + n);
  let i = n;
  let k = m;
  while (k >= 1 && i >= 0) {
    if (choice[k * stride + i]) {
      const len = runs[k - 1];
      const s = i - len;
      for (let t = s; t < i; t++) out[oOff + t] = 1;
      i = k === 1 ? s : s - 1;
      k--;
    } else {
      i--;
    }
  }
}

// Project all columns of row-major x (R rows x C cols) into y (0/1 floats).
// Column c is read strided (x[r*C+c]); a reusable gather buffer holds it.
export function projectColumns(
  x: Float64Array,
  R: number,
  C: number,
  colClues: number[][],
  y: Float64Array,
  tmp: LineTmp,
  gather: Float64Array,
  lineOut: Uint8Array,
): void {
  for (let c = 0; c < C; c++) {
    for (let r = 0; r < R; r++) gather[r] = x[r * C + c];
    projectLine(gather, 0, R, colClues[c], lineOut, 0, tmp);
    for (let r = 0; r < R; r++) y[r * C + c] = lineOut[r];
  }
}
// Project all rows of (2y - x) into z (0/1 floats). The reflected row values
// are formed in a reusable buffer, one row at a time.
export function projectRows(
  x: Float64Array,
  y: Float64Array,
  R: number,
  C: number,
  rowClues: number[][],
  z: Float64Array,
  tmp: LineTmp,
  rowBuf: Float64Array,
  lineOut: Uint8Array,
): void {
  for (let r = 0; r < R; r++) {
    const base = r * C;
    for (let c = 0; c < C; c++) rowBuf[c] = 2 * y[base + c] - x[base + c];
    projectLine(rowBuf, 0, C, rowClues[r], lineOut, 0, tmp);
    for (let c = 0; c < C; c++) z[base + c] = lineOut[c];
  }
}

// ---------------------------------------------------------------- verify
export function lineRunsMatch(grid: Uint8Array, R: number, C: number, puz: Puzzle): boolean {
  // rows
  for (let r = 0; r < R; r++) {
    if (!runsEqual(scanLine(grid, r * C, 1, C), puz.rows[r])) return false;
  }
  for (let c = 0; c < C; c++) {
    if (!runsEqual(scanLine(grid, c, C, R), puz.cols[c])) return false;
  }
  return true;
}
function scanLine(grid: Uint8Array, start: number, step: number, n: number): number[] {
  const runs: number[] = [];
  let cur = 0;
  for (let i = 0; i < n; i++) {
    if (grid[start + i * step]) cur++;
    else if (cur > 0) {
      runs.push(cur);
      cur = 0;
    }
  }
  if (cur > 0) runs.push(cur);
  return runs;
}
function runsEqual(a: number[], b: number[]): boolean {
  if (a.length !== b.length) return false;
  for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) return false;
  return true;
}

// ---------------------------------------------------------------- DR attempt state
export interface AttemptState {
  x: Float64Array;
  bestX: Float64Array | null;
  bestAgree: number;
  lastImprove: number;
  it: number; // iterations done in the current phase
  solved: boolean;
  solvedGrid: Uint8Array | null;
}
export interface AttemptCtx {
  puz: Puzzle;
  y: Float64Array;
  z: Float64Array;
  tmp: LineTmp;
  gather: Float64Array;
  rowBuf: Float64Array;
  lineOut: Uint8Array;
  grid: Uint8Array;
}
export function makeCtx(puz: Puzzle): AttemptCtx {
  const maxN = Math.max(puz.W, puz.H);
  let maxM = 0;
  for (const cl of [...puz.rows, ...puz.cols]) maxM = Math.max(maxM, cl.length);
  const N = puz.W * puz.H;
  return {
    puz,
    y: new Float64Array(N),
    z: new Float64Array(N),
    tmp: makeLineTmp(maxN, Math.max(maxM, 1)),
    gather: new Float64Array(Math.max(puz.W, puz.H)),
    rowBuf: new Float64Array(Math.max(puz.W, puz.H)),
    lineOut: new Uint8Array(maxN),
    grid: new Uint8Array(N),
  };
}
export function makeState(xInit: Float64Array): AttemptState {
  return { x: xInit, bestX: null, bestAgree: -1, lastImprove: 0, it: 0, solved: false, solvedGrid: null };
}

// One DR phase: run state.it up to `cap` iterations (or until solved / the
// shared work budget runs out). Beta decays sqrt-wise over this phase's cap.
// Returns iterations actually spent.
export function advance(
  ctx: AttemptCtx,
  st: AttemptState,
  cap: number,
  rng: () => number,
  budget: { remaining: number },
): number {
  const { puz, y, z, tmp, gather, rowBuf, lineOut, grid } = ctx;
  const { W, H } = puz;
  const N = W * H;
  const x = st.x;
  let spent = 0;
  while (st.it < cap && budget.remaining > 0 && !st.solved) {
    const it = st.it;
    const beta = NG.betaStart + (NG.betaEnd - NG.betaStart) * Math.sqrt(it / cap);
    projectColumns(x, H, W, puz.cols, y, tmp, gather, lineOut);
    projectRows(x, y, H, W, puz.rows, z, tmp, rowBuf, lineOut);
    let agreeCount = 0;
    for (let i = 0; i < N; i++) {
      if (y[i] === z[i]) agreeCount++;
      x[i] += beta * (z[i] - y[i]);
    }
    const agree = agreeCount / N;
    if (agree > st.bestAgree) {
      st.bestAgree = agree;
      st.bestX = Float64Array.from(x);
      st.lastImprove = it;
      // A near-perfect thresholded grid may already satisfy every clue
      // even though the two projections still disagree somewhere.
      if (agree >= 0.98) {
        for (let i = 0; i < N; i++) grid[i] = x[i] >= 0.5 ? 1 : 0;
        if (lineRunsMatch(grid, H, W, puz)) {
          st.solved = true;
          st.solvedGrid = Uint8Array.from(grid);
        }
      }
    }
    if (!st.solved && agree === 1) {
      // y == z everywhere: y satisfies columns, z satisfies rows, so the
      // common grid satisfies everything. Verify independently anyway.
      for (let i = 0; i < N; i++) grid[i] = y[i] >= 0.5 ? 1 : 0;
      if (lineRunsMatch(grid, H, W, puz)) {
        st.solved = true;
        st.solvedGrid = Uint8Array.from(grid);
        st.bestAgree = 1;
        st.bestX = Float64Array.from(x);
      }
    }
    // Stall kick: re-randomise disagreeing cells (p) plus 2% of all cells.
    if (!st.solved && it - st.lastImprove > NG.kickStall) {
      for (let i = 0; i < N; i++) if (y[i] !== z[i] && rng() < NG.kickP) x[i] = rng();
      for (let i = 0; i < N; i++) if (rng() < NG.kickFrac) x[i] = rng();
      st.lastImprove = it;
    }
    st.it++;
    spent++;
    budget.remaining--;
  }
  // End-of-phase check: the best grid, thresholded, may itself be a solution.
  if (!st.solved && st.bestX) {
    for (let i = 0; i < N; i++) grid[i] = st.bestX[i] >= 0.5 ? 1 : 0;
    if (lineRunsMatch(grid, H, W, puz)) {
      st.solved = true;
      st.solvedGrid = Uint8Array.from(grid);
    }
  }
  return spent;
}

// ---------------------------------------------------------------- per-puzzle record
interface Rec {
  puz: Puzzle;
  ctx: AttemptCtx;
  st: AttemptState | null;
  solved: boolean;
  solvedGrid: Uint8Array | null;
  bestAgree: number;
  bestX: Float64Array | null;
  hard: boolean;
  deferred: number[];
  skipCold: boolean;
}
function freshInit(puz: Puzzle, seedNo: number): Float64Array {
  const rng = makeRng(seedFor(puz.idx, seedNo));
  const N = puz.W * puz.H;
  const x = new Float64Array(N);
  for (let i = 0; i < N; i++) x[i] = rng();
  return x;
}
function debugLog(msg: string): void {
  if (DEBUG) process.stderr.write(msg + '\n');
}

function runColdAttempt(
  rec: Rec,
  seedNo: number,
  cap: number,
  budget: { remaining: number },
  label: string,
): void {
  const kickRng = makeRng(seedFor(rec.puz.idx, seedNo) ^ 0x5f3759df);
  const st = makeState(freshInit(rec.puz, seedNo));
  const spent = advance(rec.ctx, st, cap, kickRng, budget);
  mergeState(rec, st);
  debugLog(
    `cand10 ${rec.puz.id} ${label} seed=${seedNo} cap=${cap} iters=${spent} bestAgree=${rec.bestAgree.toFixed(4)} solved=${rec.solved}`,
  );
}

function runWarmAttempt(
  rec: Rec,
  round: number,
  cap: number,
  budget: { remaining: number },
): void {
  const rng = makeRng(seedFor(rec.puz.idx, 1000 + round));
  const N = rec.puz.W * rec.puz.H;
  const x = new Float64Array(N);
  const base = rec.bestX as Float64Array;
  for (let i = 0; i < N; i++) x[i] = base[i] + (rng() * 2 - 1) * NG.warmNoise;
  const st = makeState(x);
  st.bestAgree = rec.bestAgree;
  st.bestX = rec.bestX ? Float64Array.from(rec.bestX) : null;
  const spent = advance(rec.ctx, st, cap, rng, budget);
  mergeState(rec, st);
  debugLog(
    `cand10 ${rec.puz.id} warm round=${round} cap=${cap} iters=${spent} bestAgree=${rec.bestAgree.toFixed(4)} solved=${rec.solved}`,
  );
}

function mergeState(rec: Rec, st: AttemptState): void {
  if (st.bestAgree > rec.bestAgree) {
    rec.bestAgree = st.bestAgree;
    rec.bestX = st.bestX;
  }
  if (st.solved && st.solvedGrid) {
    rec.solved = true;
    rec.solvedGrid = st.solvedGrid;
  }
  rec.st = st;
}

// ---------------------------------------------------------------- main
function main(): void {
  const inputDir = process.env.MAKEFUN_INPUT_DIR ?? '/input';
  const outputDir = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
  const ids = readdirSync(inputDir, { withFileTypes: true })
    .filter((d) => d.isDirectory())
    .map((d) => d.name)
    .sort();
  const budget = { remaining: NG.budget };
  const recs: Rec[] = [];
  for (let i = 0; i < ids.length; i++) {
    const text = readFileSync(join(inputDir, ids[i], 'puzzle.txt'), 'utf8');
    const puz = parsePuzzle(ids[i], i, text);
    recs.push({
      puz,
      ctx: makeCtx(puz),
      st: null,
      solved: false,
      solvedGrid: null,
      bestAgree: -1,
      bestX: null,
      hard: false,
      deferred: [],
      skipCold: false,
    });
  }
  const isSmall = (r: Rec): boolean => Math.max(r.puz.W, r.puz.H) <= 30;
  // Large = 60-70 side (the i007-i010 class). Mid puzzles (40-50 side) are
  // NOT large: the skip-hopeless rule never touches them, same as small.
  const isLarge = (r: Rec): boolean => Math.max(r.puz.W, r.puz.H) >= 60;
  // Skip-hopeless: after a large puzzle's cold seed 1, if its best
  // agreement is below NG.skipAgree, skip its remaining cold seeds
  // (2..NG.coldSeeds) so the budget goes to other puzzles. Warm-restart
  // eligibility is untouched: the warm rounds below judge only on
  // bestAgree vs their gates and remaining budget. Deterministic: the
  // decision depends only on the seed-1 result, no clock, no Math.random.
  const maybeSkipHopeless = (rec: Rec): void => {
    if (!NG.skipHopeless || !isLarge(rec) || rec.solved) return;
    if (rec.bestAgree >= NG.skipAgree) return;
    rec.skipCold = true;
    rec.deferred = [];
    debugLog(
      `cand10 ${rec.puz.id} skip-hopeless seed=1 bestAgree=${rec.bestAgree.toFixed(4)} agree<${NG.skipAgree} skipped cold seeds 2..${NG.coldSeeds}`,
    );
  };
  const coldSeedsFor = (r: Rec): number => (isSmall(r) ? NG.smallSeeds : NG.coldSeeds);
  const coldCapFor = (r: Rec): number => (isSmall(r) ? NG.smallCap : NG.largeCap);
  const maxColdSeeds = Math.max(...recs.map(coldSeedsFor), 0);

  // --- cold rounds, round-robin by seed number (seed 1 for all puzzles,
  // then seed 2, ...) so one hopeless puzzle cannot starve the rest.
  for (let seedNo = 1; seedNo <= maxColdSeeds; seedNo++) {
    for (const rec of recs) {
      if (rec.solved) continue;
      if (seedNo > coldSeedsFor(rec)) continue;
      if (rec.hard) continue; // deferred by probe; retried after warm rounds
      if (rec.skipCold) continue; // skipped as hopeless after seed 1
      const cap = coldCapFor(rec);
      if (budget.remaining < cap) continue;
      if (NG.probe && !isSmall(rec) && seedNo === 1) {
        // Probe phase: short run; a low best agreement marks the puzzle
        // hard and defers its remaining cold seeds until after warm rounds.
        const probeCap = Math.min(NG.probeCap, cap);
        if (budget.remaining < probeCap) continue;
        const kickRng = makeRng(seedFor(rec.puz.idx, seedNo) ^ 0x5f3759df);
        const st = makeState(freshInit(rec.puz, seedNo));
        const spent = advance(rec.ctx, st, probeCap, kickRng, budget);
        mergeState(rec, st);
        debugLog(
          `cand10 ${rec.puz.id} probe seed=${seedNo} cap=${probeCap} iters=${spent} bestAgree=${rec.bestAgree.toFixed(4)} solved=${rec.solved}`,
        );
        if (rec.solved) continue;
        if (rec.bestAgree < NG.probeAgree) {
          rec.hard = true;
          for (let s = 2; s <= NG.coldSeeds; s++) rec.deferred.push(s);
          maybeSkipHopeless(rec);
          continue;
        }
        // Promising probe: continue the same trajectory to the full cap.
        const restCap = cap - probeCap;
        if (restCap > 0 && budget.remaining >= restCap) {
          const st2 = makeState(st.x);
          st2.bestAgree = rec.bestAgree;
          st2.bestX = rec.bestX ? Float64Array.from(rec.bestX) : null;
          const spent2 = advance(rec.ctx, st2, restCap, kickRng, budget);
          mergeState(rec, st2);
          debugLog(
            `cand10 ${rec.puz.id} probe-continue seed=${seedNo} cap=${restCap} iters=${spent2} bestAgree=${rec.bestAgree.toFixed(4)} solved=${rec.solved}`,
          );
        }
      } else {
        runColdAttempt(rec, seedNo, cap, budget, 'cold');
      }
      // After cold seed 1, a hopeless large puzzle skips its later seeds.
      if (seedNo === 1) maybeSkipHopeless(rec);
    }
  }

  // --- warm restarts, large puzzles only, after all cold rounds.
  // Round 1 gate 98%, round 2 gate 99%, round 3 gate 99.5% (cap 6000).
  const warmRounds: { round: number; gate: number; cap: number }[] = [
    { round: 1, gate: NG.warmGate1, cap: NG.warmCap },
    { round: 2, gate: NG.warmGate2, cap: NG.warmCap },
  ];
  if (NG.warm3) warmRounds.push({ round: 3, gate: NG.warm3Gate, cap: NG.warm3Cap });
  for (const wr of warmRounds) {
    for (const rec of recs) {
      if (rec.solved || isSmall(rec)) continue;
      if (rec.bestAgree < wr.gate) continue;
      let cap = wr.cap;
      if (NG.warmTrunc) {
        // Truncated warm round: open whenever at least NG.warmMin budget
        // remains, capped at what is left. Cold rounds are unaffected and
        // still require the full cap to fit.
        if (budget.remaining < NG.warmMin) continue;
        cap = Math.min(wr.cap, budget.remaining);
      } else {
        if (budget.remaining < wr.cap) continue;
      }
      runWarmAttempt(rec, wr.round, cap, budget);
    }
  }

  // --- deferred (probe-hard) cold seeds, only if budget remains.
  // A skip-hopeless puzzle never reaches here with deferred seeds left
  // (maybeSkipHopeless clears them), but guard anyway.
  for (const rec of recs) {
    if (rec.solved) continue;
    if (rec.skipCold) continue;
    for (const seedNo of rec.deferred) {
      if (rec.solved) break;
      const cap = NG.largeCap;
      if (budget.remaining < cap) break;
      runColdAttempt(rec, seedNo, cap, budget, 'deferred');
    }
  }

  // --- write outputs: solved grid, else best grid thresholded at 0.5.
  for (const rec of recs) {
    const { puz } = rec;
    const N = puz.W * puz.H;
    const grid = new Uint8Array(N);
    if (rec.solvedGrid) {
      grid.set(rec.solvedGrid);
    } else if (rec.bestX) {
      for (let i = 0; i < N; i++) grid[i] = rec.bestX[i] >= 0.5 ? 1 : 0;
    }
    const lines: string[] = [];
    for (let r = 0; r < puz.H; r++) {
      let s = '';
      for (let c = 0; c < puz.W; c++) s += grid[r * puz.W + c] ? '#' : '.';
      lines.push(s);
    }
    mkdirSync(join(outputDir, puz.id), { recursive: true });
    writeFileSync(join(outputDir, puz.id, 'solution.txt'), lines.join('\n') + '\n', 'utf8');
  }
  debugLog(`cand10 done budgetRemaining=${budget.remaining}`);
}

const isMain =
  process.argv[1] !== undefined &&
  import.meta.url === pathToFileURL(process.argv[1]).href;
if (isMain) main();

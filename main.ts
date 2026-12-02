// Nonogram solver: exact line solving (forward/backward DP over block placements)
// to a fixed point, then depth-first search branching on the placements of the
// most constrained line (or on one cell when no line is near-determined).
//
// Deterministic by construction: every search limit is counted in work units
// (DP cells processed), never in wall-clock time, so two runs write the same
// bytes. No clock, no randomness, no environment reads beyond /input and /output.
//
// Usage (as the grader runs it): node /bot/main.ts  (reads /input, writes /output)
// Local: MAKEFUN_INPUT_DIR=practice/input MAKEFUN_OUTPUT_DIR=out node main.ts
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// Work budget for the whole set (10 instances), in DP cells processed, and the
// most work any single instance may take. Tuned so a local grade-local run stays
// well inside the 60 s wall budget.
const TOTAL_WORK = 300000000;
const PER_PUZZLE_WORK = 60000000;

/** Parse puzzle.txt: "W H", then H row clues, then W column clues; "0" = empty. */
function parsePuzzle(text) {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0].split(' ').map(Number);
  const clue = (l) => (l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number));
  const rows = lines.slice(1, 1 + height).map(clue);
  const cols = lines.slice(1 + height, 1 + height + width).map(clue);
  return { width, height, rows, cols };
}

/** The clues of a fully-known line of cells. */
function lineClue(cells) {
  const out = [];
  let run = 0;
  for (const c of cells) {
    if (c === FILLED) run++;
    else if (run > 0) { out.push(run); run = 0; }
  }
  if (run > 0) out.push(run);
  return out;
}

function sameClue(a, b) {
  if (a.length !== b.length) return false;
  for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) return false;
  return true;
}

/** Whether a fully-known grid satisfies every clue. */
function verifyGrid(puzzle, grid) {
  const { width: W, height: H, rows, cols } = puzzle;
  for (let y = 0; y < H; y++) {
    if (!sameClue(lineClue(grid.subarray(y * W, (y + 1) * W)), rows[y])) return false;
  }
  for (let x = 0; x < W; x++) {
    const col = new Int8Array(H);
    for (let y = 0; y < H; y++) col[y] = grid[y * W + x];
    if (!sameClue(lineClue(col), cols[x])) return false;
  }
  return true;
}

/**
 * Solve one line exactly: `line` (cells) against `clue`. Writes into `out` the
 * value of every cell all consistent placements agree on (UNKNOWN where they
 * disagree). Returns false when no placement fits the known cells.
 */
function solveLine(line, clue, out) {
  const L = line.length;
  const k = clue.length;
  const fillPre = new Int32Array(L + 1);
  const emptyPre = new Int32Array(L + 1);
  for (let i = 0; i < L; i++) {
    fillPre[i + 1] = fillPre[i] + (line[i] === FILLED ? 1 : 0);
    emptyPre[i + 1] = emptyPre[i] + (line[i] === EMPTY ? 1 : 0);
  }
  const noFill = (a, b) => fillPre[b] - fillPre[a] === 0;
  const noEmpty = (a, b) => emptyPre[b] - emptyPre[a] === 0;
  const W = L + 1;
  // fwd[j*W+i]: blocks 0..j-1 fit inside cells [0, i).
  const fwd = new Uint8Array((k + 1) * W);
  for (let i = 0; i <= L; i++) fwd[i] = noFill(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * W;
    const prev = (j - 1) * W;
    for (let i = 1; i <= L; i++) {
      let ok = fwd[base + i - 1] === 1 && line[i - 1] !== FILLED;
      const s = i - len;
      if (!ok && s >= 0 && noEmpty(s, i)) {
        if (j === 1) ok = fwd[s] === 1;
        else ok = s >= 1 && line[s - 1] !== FILLED && fwd[prev + s - 1] === 1;
      }
      fwd[base + i] = ok ? 1 : 0;
    }
  }
  if (fwd[k * W + L] !== 1) return false;
  // bwd[j*W+i]: blocks j..k-1 fit inside cells [i, L).
  const bwd = new Uint8Array((k + 1) * W);
  for (let i = 0; i <= L; i++) bwd[k * W + i] = noFill(i, L) ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    const base = j * W;
    const next = (j + 1) * W;
    for (let i = L - 1; i >= 0; i--) {
      let ok = line[i] !== FILLED && bwd[base + i + 1] === 1;
      const e = i + len;
      if (!ok && e <= L && noEmpty(i, e)) {
        if (j === k - 1) ok = bwd[k * W + e] === 1;
        else ok = e < L && line[e] !== FILLED && bwd[next + e + 1] === 1;
      }
      bwd[base + i] = ok ? 1 : 0;
    }
  }
  // A cell can be empty when some block boundary falls on it.
  const canEmpty = new Uint8Array(L);
  for (let c = 0; c < L; c++) {
    for (let j = 0; j <= k; j++) {
      if (fwd[j * W + c] === 1 && bwd[j * W + c + 1] === 1) { canEmpty[c] = 1; break; }
    }
  }
  // A cell can be filled when some block placement covers it (difference array).
  const fillDiff = new Int32Array(L + 1);
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= L; s++) {
      if (!noEmpty(s, s + len)) continue;
      const left = j === 0
        ? fwd[s] === 1
        : s >= 1 && line[s - 1] !== FILLED && fwd[j * W + s - 1] === 1;
      if (!left) continue;
      const e = s + len;
      const right = j === k - 1
        ? bwd[k * W + e] === 1
        : e < L && line[e] !== FILLED && bwd[(j + 1) * W + e + 1] === 1;
      if (!right) continue;
      fillDiff[s]++;
      fillDiff[e]--;
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += fillDiff[c];
    const f = run > 0;
    const e = canEmpty[c] === 1;
    if (!f && !e) return false;
    if (line[c] === FILLED && !f) return false;
    if (line[c] === EMPTY && !e) return false;
    out[c] = f && e ? UNKNOWN : f ? FILLED : EMPTY;
  }
  return true;
}

/**
 * Line solving to a fixed point. `dirtyRows`/`dirtyCols` seed which lines need
 * (re)solving; lines are re-solved only when a cell they cross changes.
 * Returns 'solved' | 'stuck' | 'contradiction' | 'budget'.
 */
function propagate(puzzle, grid, ctx, dirtyRows, dirtyCols) {
  const { width: W, height: H, rows, cols } = puzzle;
  const rowBuf = new Int8Array(W);
  const rowOut = new Int8Array(W);
  const colBuf = new Int8Array(H);
  const colOut = new Int8Array(H);
  for (;;) {
    let changed = false;
    for (let y = 0; y < H; y++) {
      if (!dirtyRows[y]) continue;
      dirtyRows[y] = 0;
      let unknown = 0;
      for (let x = 0; x < W; x++) {
        rowBuf[x] = grid[y * W + x];
        if (rowBuf[x] === UNKNOWN) unknown++;
      }
      if (unknown === 0) continue;
      if (ctx.work > ctx.limit) return 'budget';
      ctx.work += (rows[y].length + 1) * (W + 1);
      if (!solveLine(rowBuf, rows[y], rowOut)) return 'contradiction';
      for (let x = 0; x < W; x++) {
        if (rowOut[x] !== UNKNOWN && rowOut[x] !== grid[y * W + x]) {
          grid[y * W + x] = rowOut[x];
          dirtyCols[x] = 1;
          changed = true;
        }
      }
    }
    for (let x = 0; x < W; x++) {
      if (!dirtyCols[x]) continue;
      dirtyCols[x] = 0;
      let unknown = 0;
      for (let y = 0; y < H; y++) {
        colBuf[y] = grid[y * W + x];
        if (colBuf[y] === UNKNOWN) unknown++;
      }
      if (unknown === 0) continue;
      if (ctx.work > ctx.limit) return 'budget';
      ctx.work += (cols[x].length + 1) * (H + 1);
      if (!solveLine(colBuf, cols[x], colOut)) return 'contradiction';
      for (let y = 0; y < H; y++) {
        if (colOut[y] !== UNKNOWN && colOut[y] !== grid[y * W + x]) {
          grid[y * W + x] = colOut[y];
          dirtyRows[y] = 1;
          changed = true;
        }
      }
    }
    if (!changed) break;
  }
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 'stuck';
  return verifyGrid(puzzle, grid) ? 'solved' : 'contradiction';
}

/**
 * All placements of one line consistent with its known cells, as full-line
 * cell arrays. Returns null when more than `cap` placements exist.
 */
function enumerateLine(line, clue, cap) {
  const L = line.length;
  const k = clue.length;
  const out = [];
  const cur = new Int8Array(L).fill(EMPTY);
  const rec = (j, pos) => {
    if (out.length >= cap) return;
    if (j === k) {
      for (let i = 0; i < L; i++) {
        if (line[i] === FILLED && cur[i] !== FILLED) return;
        if (line[i] === EMPTY && cur[i] !== EMPTY) return;
      }
      out.push(cur.slice());
      return;
    }
    const len = clue[j];
    let minRest = 0;
    for (let t = j + 1; t < k; t++) minRest += clue[t] + 1;
    for (let s = pos; s + len + minRest <= L; s++) {
      let bad = false;
      for (let i = pos; i < s; i++) {
        if (line[i] === FILLED) { bad = true; break; }
      }
      if (bad) break; // a filled cell in the gap blocks this block at s or later
      for (let i = s; i < s + len; i++) {
        if (line[i] === EMPTY) { bad = true; break; }
      }
      if (bad) continue;
      for (let i = s; i < s + len; i++) cur[i] = FILLED;
      rec(j + 1, s + len + 1);
      for (let i = s; i < s + len; i++) cur[i] = EMPTY;
      if (out.length >= cap) return;
    }
  };
  rec(0, 0);
  return out.length >= cap ? null : out;
}

/** The line (row or column) with the fewest unknown cells, and its cell values. */
function mostConstrainedLine(puzzle, grid) {
  const { width: W, height: H } = puzzle;
  let best = null;
  for (let y = 0; y < H; y++) {
    let n = 0;
    for (let x = 0; x < W; x++) if (grid[y * W + x] === UNKNOWN) n++;
    if (n > 0 && (!best || n < best.unknowns)) {
      best = { isRow: true, index: y, unknowns: n };
      if (n === 1) return best;
    }
  }
  for (let x = 0; x < W; x++) {
    let n = 0;
    for (let y = 0; y < H; y++) if (grid[y * W + x] === UNKNOWN) n++;
    if (n > 0 && (!best || n < best.unknowns)) {
      best = { isRow: false, index: x, unknowns: n };
      if (n === 1) return best;
    }
  }
  return best;
}

function lineCells(puzzle, grid, line) {
  const { width: W, height: H } = puzzle;
  if (line.isRow) return grid.slice(line.index * W, (line.index + 1) * W);
  const out = new Int8Array(H);
  for (let y = 0; y < H; y++) out[y] = grid[y * W + line.index];
  return out;
}

function lineClueOf(puzzle, line) {
  return line.isRow ? puzzle.rows[line.index] : puzzle.cols[line.index];
}

/** Depth-first search. Returns a solved grid, or null (contradiction/budget). */
function dfs(puzzle, grid, ctx, dirtyRows, dirtyCols) {
  const status = propagate(puzzle, grid, ctx, dirtyRows, dirtyCols);
  if (status === 'solved') return grid;
  if (status !== 'stuck') return null;
  if (ctx.work > ctx.limit) return null;
  const line = mostConstrainedLine(puzzle, grid);
  if (!line) return null;
  const cells = lineCells(puzzle, grid, line);
  const clue = lineClueOf(puzzle, line);
  const { width: W, height: H } = puzzle;

  // Branch on the line's placements when it is near-determined; otherwise on
  // a single cell of that line. Both orders are fixed, so the search is
  // deterministic.
  if (line.unknowns <= 6) {
    const placements = enumerateLine(cells, clue, 65);
    if (placements && placements.length === 1) {
      // Forced line: apply its only placement and keep propagating.
      const p = placements[0];
      const dr = new Uint8Array(H);
      const dc = new Uint8Array(W);
      if (line.isRow) {
        dr[line.index] = 1;
        for (let x = 0; x < W; x++) {
          if (p[x] !== grid[line.index * W + x]) {
            grid[line.index * W + x] = p[x];
            dc[x] = 1;
          }
        }
      } else {
        dc[line.index] = 1;
        for (let y = 0; y < H; y++) {
          if (p[y] !== grid[y * W + line.index]) {
            grid[y * W + line.index] = p[y];
            dr[y] = 1;
          }
        }
      }
      return dfs(puzzle, grid, ctx, dr, dc);
    }
    if (placements && placements.length > 1) {
      ctx.work += placements.length * cells.length;
      for (const p of placements) {
        const g = grid.slice();
        const dr = new Uint8Array(H);
        const dc = new Uint8Array(W);
        if (line.isRow) {
          dr[line.index] = 1;
          for (let x = 0; x < W; x++) {
            if (p[x] !== grid[line.index * W + x]) {
              g[line.index * W + x] = p[x];
              dc[x] = 1;
            }
          }
        } else {
          dc[line.index] = 1;
          for (let y = 0; y < H; y++) {
            if (p[y] !== grid[y * W + line.index]) {
              g[y * W + line.index] = p[y];
              dr[y] = 1;
            }
          }
        }
        const r = dfs(puzzle, g, ctx, dr, dc);
        if (r) return r;
        if (ctx.work > ctx.limit) return null;
      }
      return null;
    }
    // One placement (or enumeration capped): fall through to the cell branch.
  }
  // Single-cell branch: first unknown cell of the line, filled then empty.
  let cell = -1;
  if (line.isRow) {
    for (let x = 0; x < W; x++) {
      if (grid[line.index * W + x] === UNKNOWN) { cell = line.index * W + x; break; }
    }
  } else {
    for (let y = 0; y < H; y++) {
      if (grid[y * W + line.index] === UNKNOWN) { cell = y * W + line.index; break; }
    }
  }
  if (cell < 0) return null;
  for (const v of [FILLED, EMPTY]) {
    const g = grid.slice();
    g[cell] = v;
    const dr = new Uint8Array(H);
    const dc = new Uint8Array(W);
    dr[(cell / W) | 0] = 1;
    dc[cell % W] = 1;
    const r = dfs(puzzle, g, ctx, dr, dc);
    if (r) return r;
    if (ctx.work > ctx.limit) return null;
  }
  return null;
}

/** Solve one puzzle within the work budget; unsolved cells stay UNKNOWN. */
function solvePuzzle(puzzle, ctx) {
  const grid = new Int8Array(puzzle.width * puzzle.height);
  const st = probe(puzzle, grid, ctx);
  if (st === 'solved') return grid;
  if (st === 'contradiction') {
    // A solvable puzzle cannot contradict: restart clean and search only.
    grid.fill(UNKNOWN);
  } else if (st === 'budget') {
    return grid;
  }
  const dirtyRows = new Uint8Array(puzzle.height).fill(1);
  const dirtyCols = new Uint8Array(puzzle.width).fill(1);
  const solved = dfs(puzzle, grid, ctx, dirtyRows, dirtyCols);
  return solved ?? grid;
}

/** Count unknown cells. */
function countUnknown(grid) {
  let n = 0;
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) n++;
  return n;
}

/**
 * Probing: line solving, then every unknown cell tried filled and empty. A
 * value that contradicts is ruled out (the other trial's whole propagated grid
 * is kept); cells both trials agree on are set. Repeats until a pass moves
 * nothing. Returns 'solved' | 'stuck' | 'contradiction' | 'budget'.
 *
 * Probing is only continued while it determines a meaningful number of cells
 * per pass; on cold puzzles it determines almost none, so it stops early and
 * leaves the work for the search.
 */
function probe(puzzle, grid, ctx) {
  const { width: W, height: H } = puzzle;
  const allR = new Uint8Array(H).fill(1);
  const allC = new Uint8Array(W).fill(1);
  let st = propagate(puzzle, grid, ctx, allR, allC);
  if (st !== 'stuck') return st;
  for (let pass = 0; pass < 10; pass++) {
    const before = countUnknown(grid);
    let moved = false;
    for (let cell = 0; cell < grid.length; cell++) {
      if (grid[cell] !== UNKNOWN) continue;
      if (ctx.work > ctx.limit) return 'budget';
      const y = (cell / W) | 0;
      const x = cell % W;
      const gF = grid.slice();
      gF[cell] = FILLED;
      const drF = new Uint8Array(H);
      drF[y] = 1;
      const dcF = new Uint8Array(W);
      dcF[x] = 1;
      const sF = propagate(puzzle, gF, ctx, drF, dcF);
      if (sF === 'solved') { grid.set(gF); return 'solved'; }
      const gE = grid.slice();
      gE[cell] = EMPTY;
      const drE = new Uint8Array(H);
      drE[y] = 1;
      const dcE = new Uint8Array(W);
      dcE[x] = 1;
      const sE = propagate(puzzle, gE, ctx, drE, dcE);
      if (sE === 'solved') { grid.set(gE); return 'solved'; }
      if (sF === 'contradiction' && sE === 'contradiction') return 'contradiction';
      if (sF === 'contradiction') { grid.set(gE); moved = true; continue; }
      if (sE === 'contradiction') { grid.set(gF); moved = true; continue; }
      let any = false;
      const dr = new Uint8Array(H);
      const dc = new Uint8Array(W);
      for (let i = 0; i < grid.length; i++) {
        if (grid[i] === UNKNOWN && gF[i] !== UNKNOWN && gF[i] === gE[i]) {
          grid[i] = gF[i];
          dr[(i / W) | 0] = 1;
          dc[i % W] = 1;
          any = true;
        }
      }
      if (any) {
        moved = true;
        const s = propagate(puzzle, grid, ctx, dr, dc);
        if (s !== 'stuck') return s;
      }
      if (ctx.work > ctx.limit) return 'budget';
    }
    if (!moved) return 'stuck';
    const determined = before - countUnknown(grid);
    if (determined < 30 && countUnknown(grid) > 200) return 'stuck';
  }
  return 'stuck';
}

function gridText(puzzle, grid) {
  const out = [];
  for (let y = 0; y < puzzle.height; y++) {
    let row = '';
    for (let x = 0; x < puzzle.width; x++) {
      row += grid[y * puzzle.width + x] === FILLED ? '#' : '.';
    }
    out.push(row);
  }
  return out.join('\n') + '\n';
}

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
const ids = readdirSync(I).sort();
let remaining = TOTAL_WORK;
for (const id of ids) {
  const text = readFileSync(join(I, id, 'puzzle.txt'), 'utf8');
  const puzzle = parsePuzzle(text);
  const cap = Math.min(PER_PUZZLE_WORK, Math.max(0, remaining));
  const ctx = { work: 0, limit: cap };
  const grid = solvePuzzle(puzzle, ctx);
  remaining = Math.max(0, remaining - ctx.work);
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), gridText(puzzle, grid));
}

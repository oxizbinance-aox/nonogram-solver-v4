// Nonogram solver v4 — BP-hybrid (primary) + CDCL fallback + best-effort.
// Portfolio: exact GAC propagation -> loopy belief propagation -> suspect-set DFS
// -> CDCL (line-DP theory + 1-UIP learning) -> BP-majority fallback.
// All budgets are WORK counts (iterations / search nodes), never wall clock,
// so two runs on the same input are byte-identical.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
const U = 0, F = 1, E = 2; // cell states: unknown / filled / empty

const parseClue = (s: string) => { const t = s.trim(); return (t === '' || t === '0') ? [] as number[] : t.split(/\s+/).map(Number); };
function parsePuzzle(text: string) {
  const lines = text.trimEnd().split('\n');
  const [W, H] = lines[0].trim().split(/\s+/).map(Number);
  return { W, H, rows: lines.slice(1, 1 + H).map(parseClue), cols: lines.slice(1 + H, 1 + H + W).map(parseClue) };
}
type Puz = ReturnType<typeof parsePuzzle>;

// ---- exact line GAC DP: known (U/F/E) -> {ok, forced}; forced[i] in {U,F,E} ----
// pref/suff reachability over block placements; a cell is forced iff it is
// filled in all valid placements (canF) or empty in all (canE).
// Scratch buffers are module-level and reused (lineSolve is never re-entrant),
// avoiding per-call allocation in the hot propagation loop.
const MAXN = 72, MAXK = 40, MAXWD = MAXK + 1;
const _ePre = new Int32Array(MAXN + 1);
const _pref = new Uint8Array((MAXN + 1) * MAXWD);
const _suff = new Uint8Array((MAXN + 1) * MAXWD);
const _canF = new Uint8Array(MAXN);
const _canE = new Uint8Array(MAXN);
const _forced = new Uint8Array(MAXN);
function lineSolve(n: number, blocks: number[], known: Uint8Array | Int8Array) {
  const k = blocks.length, Wd = k + 1;
  const ePre = _ePre, pref = _pref, suff = _suff, canF = _canF, canE = _canE, forced = _forced;
  for (let i = 0; i < n; i++) ePre[i + 1] = ePre[i] + (known[i] === E ? 1 : 0);
  const noE = (a: number, b: number) => ePre[b] - ePre[a] === 0;
  pref.fill(0, 0, (n + 1) * Wd);
  pref[0] = 1;
  for (let i = 1; i <= n; i++) pref[i * Wd] = (pref[(i - 1) * Wd] && known[i - 1] !== F) ? 1 : 0;
  for (let i = 1; i <= n; i++) for (let j = 1; j <= k; j++) {
    let v = (pref[(i - 1) * Wd + j] && known[i - 1] !== F) ? 1 : 0;
    const b = blocks[j - 1];
    if (!v && i - b >= 0 && noE(i - b, i) && (i - b === 0 || known[i - b - 1] !== F))
      v = pref[(i - b - 1 < 0 ? 0 : i - b - 1) * Wd + j - 1];
    pref[i * Wd + j] = v;
  }
  if (!pref[n * Wd + k]) return { ok: false, forced: null as unknown as Uint8Array };
  suff.fill(0, 0, (n + 1) * Wd);
  suff[n * Wd + k] = 1;
  for (let i = n - 1; i >= 0; i--) for (let j = k; j >= 0; j--) {
    let v = (suff[(i + 1) * Wd + j] && known[i] !== F) ? 1 : 0;
    if (j < k) {
      const b = blocks[j];
      if (!v && i + b <= n && noE(i, i + b) && (i + b === n || known[i + b] !== F))
        v = suff[(i + b + 1 > n ? n : i + b + 1) * Wd + j + 1];
    }
    suff[i * Wd + j] = v;
  }
  canF.fill(0, 0, n); canE.fill(0, 0, n);
  for (let i = 0; i < n; i++) {
    if (known[i] === F) { canF[i] = 1; continue; }
    if (known[i] === E) { canE[i] = 1; continue; }
    for (let j = 0; j <= k; j++) if (pref[i * Wd + j] && suff[(i + 1) * Wd + j]) { canE[i] = 1; break; }
  }
  for (let j = 0; j < k; j++) {
    const b = blocks[j];
    for (let s = 0; s + b <= n; s++) {
      if (!noE(s, s + b)) continue;
      if (s > 0 && known[s - 1] === F) continue;
      if (s + b < n && known[s + b] === F) continue;
      if (!(s === 0 ? j === 0 : pref[(s - 1) * Wd + j])) continue;
      const e = s + b + 1 > n ? n : s + b + 1;
      if (!suff[e * Wd + j + 1]) continue;
      for (let i = s; i < s + b; i++) canF[i] = 1;
    }
  }
  forced.fill(0, 0, n);
  for (let i = 0; i < n; i++) {
    if (canF[i] && !canE[i]) forced[i] = F;
    else if (canE[i] && !canF[i]) forced[i] = E;
    else if (!canF[i] && !canE[i]) return { ok: false, forced: null as unknown as Uint8Array };
  }
  return { ok: true, forced: forced.subarray(0, n) };
}

// ---- GAC propagation to a fixed point over the grid (0/1/2). ----
function propagate(p: Puz, grid: Uint8Array) {
  const { W, H, rows, cols } = p;
  const qR: number[] = [], qC: number[] = [];
  const inR = new Uint8Array(H), inC = new Uint8Array(W);
  for (let r = 0; r < H; r++) { qR.push(r); inR[r] = 1; }
  for (let c = 0; c < W; c++) { qC.push(c); inC[c] = 1; }
  const known = new Uint8Array(Math.max(W, H));
  while (qR.length || qC.length) {
    while (qR.length) {
      const r = qR.pop()!; inR[r] = 0;
      for (let c = 0; c < W; c++) known[c] = grid[r * W + c];
      const { ok, forced } = lineSolve(W, rows[r], known.subarray(0, W));
      if (!ok) return false;
      for (let c = 0; c < W; c++) {
        if (forced[c] && grid[r * W + c] === 0) { grid[r * W + c] = forced[c]; if (!inC[c]) { inC[c] = 1; qC.push(c); } }
        else if (forced[c] && grid[r * W + c] !== forced[c]) return false;
      }
    }
    while (qC.length) {
      const c = qC.pop()!; inC[c] = 0;
      for (let r = 0; r < H; r++) known[r] = grid[r * W + c];
      const { ok, forced } = lineSolve(H, cols[c], known.subarray(0, H));
      if (!ok) return false;
      for (let r = 0; r < H; r++) {
        if (forced[r] && grid[r * W + c] === 0) { grid[r * W + c] = forced[r]; if (!inR[r]) { inR[r] = 1; qR.push(r); } }
        else if (forced[r] && grid[r * W + c] !== forced[r]) return false;
      }
    }
  }
  return true;
}

// ---- belief propagation (loopy BP, log-space weighted counting DP) ----
// qR[r][c] = row r's message P(cell filled); qC[c][r] = column c's message.
// Belief b(r,c) = normalize(qR * qC) under a uniform prior. Messages are
// cavity-corrected (the cell's own incoming weight is divided out) and damped.
const NEG = -1e100;
function ladd(a: number, b: number) {
  if (a === NEG) return b;
  if (b === NEG) return a;
  const m = a > b ? a : b;
  return m + Math.log1p(Math.exp(-Math.abs(a - b)));
}
function logit(q: number) {
  const c = q < 1e-6 ? 1e-6 : q > 1 - 1e-6 ? 1 - 1e-6 : q;
  return Math.log(c / (1 - c));
}
// Weighted counting DP: per-cell log-odds lw[i] (unknown cells), known[] constrains
// placements exactly. Returns P(filled) per cell, or null if the line is infeasible.
function lineMargW(n: number, blocks: number[], lw: Float64Array, known: Uint8Array) {
  const k = blocks.length, Wd = k + 1;
  const lwPre = new Float64Array(n + 1);
  const ePre = new Int32Array(n + 1);
  for (let i = 0; i < n; i++) {
    lwPre[i + 1] = lwPre[i] + (known[i] === E ? NEG : lw[i]);
    ePre[i + 1] = ePre[i] + (known[i] === E ? 1 : 0);
  }
  const segSum = (a: number, b: number) => lwPre[b] - lwPre[a];
  const canFill = (a: number, b: number) => ePre[b] - ePre[a] === 0;
  const canEmpty = (i: number) => known[i] !== F;
  const pref = new Float64Array((n + 1) * Wd).fill(NEG);
  pref[0] = 0;
  for (let i = 1; i <= n; i++) {
    for (let j = 0; j <= k; j++) {
      let v = NEG;
      if (canEmpty(i - 1)) v = ladd(v, pref[(i - 1) * Wd + j]);
      if (j > 0) {
        const b = blocks[j - 1];
        if (i - b >= 0 && canFill(i - b, i)) {
          const sep = i - b - 1;
          if (sep < 0 || canEmpty(sep)) {
            const prev = sep < 0 ? (j - 1 === 0 ? 0 : NEG) : pref[sep * Wd + j - 1];
            if (prev !== NEG) v = ladd(v, prev + segSum(i - b, i));
          }
        }
      }
      pref[i * Wd + j] = v;
    }
  }
  const suff = new Float64Array((n + 1) * Wd).fill(NEG);
  suff[n * Wd + k] = 0;
  for (let i = n - 1; i >= 0; i--) {
    for (let j = k; j >= 0; j--) {
      let v = NEG;
      if (canEmpty(i)) v = ladd(v, suff[(i + 1) * Wd + j]);
      if (j < k) {
        const b = blocks[j];
        if (i + b <= n && canFill(i, i + b)) {
          const sep = i + b;
          if (sep === n || canEmpty(sep)) {
            const nxt = sep >= n ? (j + 1 === k ? 0 : NEG) : suff[(sep + 1) * Wd + j + 1];
            if (nxt !== NEG) v = ladd(v, nxt + segSum(i, i + b));
          }
        }
      }
      suff[i * Wd + j] = v;
    }
  }
  const logTotal = pref[n * Wd + k];
  if (logTotal === NEG) return null;
  // marginals via a difference array: each placement adds w over [s, s+b).
  const diff = new Float64Array(n + 1);
  for (let j = 0; j < k; j++) {
    const b = blocks[j];
    for (let s = 0; s + b <= n; s++) {
      if (!canFill(s, s + b)) continue;
      if (s + b < n && !canEmpty(s + b)) continue;
      const pre = s === 0 ? (j === 0 ? 0 : NEG) : (canEmpty(s - 1) ? pref[(s - 1) * Wd + j] : NEG);
      if (pre === NEG) continue;
      const e = s + b + 1 > n ? n : s + b + 1;
      const suf = e >= n ? (j + 1 === k ? 0 : NEG) : suff[e * Wd + j + 1];
      if (suf === NEG) continue;
      const w = Math.exp(pre + suf + segSum(s, s + b) - logTotal);
      diff[s] += w; diff[s + b] -= w;
    }
  }
  const P = new Float64Array(n);
  let run = 0;
  for (let i = 0; i < n; i++) { run += diff[i]; P[i] = run; }
  return P;
}
function runBP(p: Puz, grid: Uint8Array, iters = 60, damp = 0.5) {
  const { W, H, rows, cols } = p;
  const qR: Float64Array[] = [], qC: Float64Array[] = [];
  for (let r = 0; r < H; r++) qR.push(new Float64Array(W).fill(0.5));
  for (let c = 0; c < W; c++) qC.push(new Float64Array(H).fill(0.5));
  const lw = new Float64Array(Math.max(W, H));
  const known = new Uint8Array(Math.max(W, H));
  for (let it = 0; it < iters; it++) {
    let maxDelta = 0;
    for (let r = 0; r < H; r++) {
      for (let c = 0; c < W; c++) { known[c] = grid[r * W + c]; lw[c] = logit(qC[c][r]); }
      const P = lineMargW(W, rows[r], lw, known.subarray(0, W));
      if (!P) return { ok: false, qR, qC };
      for (let c = 0; c < W; c++) {
        if (grid[r * W + c] !== 0) continue;
        const w = Math.exp(lw[c]);
        const pc = P[c] / (P[c] + w * (1 - P[c]));
        const nv = damp * qR[r][c] + (1 - damp) * pc;
        const d = Math.abs(nv - qR[r][c]);
        if (d > maxDelta) maxDelta = d;
        qR[r][c] = nv;
      }
    }
    for (let c = 0; c < W; c++) {
      for (let r = 0; r < H; r++) { known[r] = grid[r * W + c]; lw[r] = logit(qR[r][c]); }
      const P = lineMargW(H, cols[c], lw, known.subarray(0, H));
      if (!P) return { ok: false, qR, qC };
      for (let r = 0; r < H; r++) {
        if (grid[r * W + c] !== 0) continue;
        const w = Math.exp(lw[r]);
        const pc = P[r] / (P[r] + w * (1 - P[r]));
        const nv = damp * qC[c][r] + (1 - damp) * pc;
        const d = Math.abs(nv - qC[c][r]);
        if (d > maxDelta) maxDelta = d;
        qC[c][r] = nv;
      }
    }
    if (maxDelta < 1e-4) return { ok: true, qR, qC };
  }
  return { ok: true, qR, qC };
}
function belief(qR: Float64Array[], qC: Float64Array[], r: number, c: number) {
  const a = qR[r][c], b = qC[c][r];
  const num = a * b, den = num + (1 - a) * (1 - b);
  return den === 0 ? 0.5 : num / den;
}

// ---- min-flips line cost + closest valid placement (for suspect cells) ----
function lineCost(n: number, blocks: number[], assign: Uint8Array) {
  const k = blocks.length, Wd = k + 1, INF = 1e9;
  const dp = new Float64Array((n + 1) * Wd).fill(INF);
  const ch = new Int8Array((n + 1) * Wd).fill(-1);
  dp[0] = 0;
  for (let i = 1; i <= n; i++) {
    for (let j = 0; j <= k; j++) {
      const c = dp[(i - 1) * Wd + j] + (assign[i - 1] === F ? 1 : 0);
      if (c < dp[i * Wd + j]) { dp[i * Wd + j] = c; ch[i * Wd + j] = 0; }
    }
    for (let j = 1; j <= k; j++) {
      const b = blocks[j - 1];
      if (i - b < 0) continue;
      let seg = 0;
      for (let t = i - b; t < i; t++) if (assign[t] !== F) seg++;
      const sep = i - b - 1 >= 0 ? (assign[i - b - 1] === F ? 1 : 0) : 0;
      const prev = i - b - 1 < 0 ? (j - 1 === 0 ? 0 : INF) : dp[(i - b - 1) * Wd + j - 1];
      const c = prev + seg + sep;
      if (c < dp[i * Wd + j]) { dp[i * Wd + j] = c; ch[i * Wd + j] = 1; }
    }
  }
  const cost = dp[n * Wd + k];
  const placement = new Uint8Array(n);
  let i = n, j = k;
  while (i > 0) {
    if (ch[i * Wd + j] === 1) { const b = blocks[j - 1]; for (let t = i - b; t < i; t++) placement[t] = F; i = i - b - 1; j--; }
    else i--;
  }
  return { cost, placement };
}

// ---- hybrid DFS: fix non-suspect cells to the BP-majority assignment, branch
// only on suspects (least-confident first, BP phase first), GAC propagation.
// Suspects = cells where a violated line's closest placement differs from the
// BP-majority start. On UNSAT, unfix the 300 least-confident cells and retry.
function solveHybrid(p: Puz, base: Uint8Array, bel: Float64Array, start: Uint8Array, nodeBudget: number) {
  const { W, H, rows, cols } = p;
  const N = W * H;
  // suspect set from violated lines' closest placements
  const sus = new Set<number>();
  const aR = new Uint8Array(W), aC = new Uint8Array(H);
  for (let r = 0; r < H; r++) {
    for (let c = 0; c < W; c++) aR[c] = start[r * W + c];
    const { cost, placement } = lineCost(W, rows[r], aR);
    if (cost > 0) for (let c = 0; c < W; c++) if (placement[c] !== aR[c]) sus.add(r * W + c);
  }
  for (let c = 0; c < W; c++) {
    for (let r = 0; r < H; r++) aC[r] = start[r * W + c];
    const { cost, placement } = lineCost(H, cols[c], aC);
    if (cost > 0) for (let r = 0; r < H; r++) if (placement[r] !== aC[r]) sus.add(r * W + c);
  }
  let totalNodes = 0;
  for (let expansion = 0; expansion < 2; expansion++) {
    const grid = new Uint8Array(N);
    for (let i = 0; i < N; i++) grid[i] = base[i];
    for (let i = 0; i < N; i++) if (base[i] === 0 && !sus.has(i)) grid[i] = start[i] === F ? F : E;
    const trail: number[] = [];
    const qR: number[] = [], qC: number[] = [];
    const inR = new Uint8Array(H), inC = new Uint8Array(W);
    const known = new Uint8Array(Math.max(W, H));
    let nodes = 0;
    const enq = (r?: number, c?: number) => {
      if (r !== undefined && !inR[r]) { inR[r] = 1; qR.push(r); }
      if (c !== undefined && !inC[c]) { inC[c] = 1; qC.push(c); }
    };
    const assignCell = (cell: number, val: number) => { grid[cell] = val; trail.push(cell); enq((cell / W) | 0, cell % W); };
    const prop = () => {
      while (qR.length || qC.length) {
        while (qR.length) {
          const r = qR.pop()!; inR[r] = 0;
          for (let c = 0; c < W; c++) known[c] = grid[r * W + c];
          const { ok, forced } = lineSolve(W, rows[r], known.subarray(0, W));
          if (!ok) return false;
          for (let c = 0; c < W; c++) {
            if (forced[c] && grid[r * W + c] === 0) assignCell(r * W + c, forced[c]);
            else if (forced[c] && grid[r * W + c] !== forced[c]) return false;
          }
        }
        while (qC.length) {
          const c = qC.pop()!; inC[c] = 0;
          for (let r = 0; r < H; r++) known[r] = grid[r * W + c];
          const { ok, forced } = lineSolve(H, cols[c], known.subarray(0, H));
          if (!ok) return false;
          for (let r = 0; r < H; r++) {
            if (forced[r] && grid[r * W + c] === 0) assignCell(r * W + c, forced[r]);
            else if (forced[r] && grid[r * W + c] !== forced[r]) return false;
          }
        }
      }
      return true;
    };
    const undoTo = (mark: number) => {
      const rt = new Set<number>(), ct = new Set<number>();
      while (trail.length > mark) {
        const cell = trail.pop()!;
        rt.add((cell / W) | 0); ct.add(cell % W);
        grid[cell] = 0;
      }
      for (const r of rt) enq(r, undefined);
      for (const c of ct) enq(undefined, c);
    };
    for (let r = 0; r < H; r++) { inR[r] = 1; qR.push(r); }
    for (let c = 0; c < W; c++) { inC[c] = 1; qC.push(c); }
    if (!prop()) {
      totalNodes += nodes;
      // expansion: unfix the 300 least-confident fixed cells
      const scored: [number, number][] = [];
      for (let i = 0; i < N; i++) if (base[i] === 0 && !sus.has(i)) scored.push([Math.abs(bel[i] - 0.5), i]);
      scored.sort((x, y) => x[0] - y[0]);
      for (let i = 0; i < Math.min(300, scored.length); i++) sus.add(scored[i][1]);
      continue;
    }
    const suspects = [...sus].sort((x, y) => Math.abs(bel[x] - 0.5) - Math.abs(bel[y] - 0.5));
    const dfs = (): string => {
      nodes++;
      if (nodes > nodeBudget) return 'BUDGET';
      let cell = -1;
      for (const s of suspects) if (grid[s] === 0) { cell = s; break; }
      if (cell === -1) { for (let i = 0; i < N; i++) if (grid[i] === 0) return 'UNSAT'; return 'SAT'; }
      const phase = bel[cell] > 0.5 ? F : E;
      for (const val of [phase, 3 - phase]) {
        const mark = trail.length;
        assignCell(cell, val);
        if (prop()) {
          const res = dfs();
          if (res === 'SAT' || res === 'BUDGET') return res;
        }
        undoTo(mark);
      }
      return 'UNSAT';
    };
    const status = dfs();
    totalNodes += nodes;
    if (status === 'SAT') return { status, grid, nodes: totalNodes };
    if (status === 'BUDGET') return { status, grid: null as unknown as Uint8Array, nodes: totalNodes };
    // UNSAT after search: expand suspects and retry
    const scored: [number, number][] = [];
    for (let i = 0; i < N; i++) if (base[i] === 0 && !sus.has(i)) scored.push([Math.abs(bel[i] - 0.5), i]);
    scored.sort((x, y) => x[0] - y[0]);
    for (let i = 0; i < Math.min(300, scored.length); i++) sus.add(scored[i][1]);
  }
  return { status: 'UNSAT', grid: null as unknown as Uint8Array, nodes: totalNodes };
}

// ---- CDCL fallback: DPLL(T) with line-DP theory, 1-UIP learning, VSIDS, Luby.
// Cell var v (1..N): +v = filled, -v = empty. Reason of a DP-forced cell =
// the line's known cells at forcing time (full-line reason).
function solveCDCL(p: Puz, nodeBudget: number) {
  const { W, H, rows, cols } = p;
  const NC = W * H;
  const cid = (r: number, c: number) => r * W + c + 1;
  const assign = new Int8Array(NC + 1);
  const level = new Int32Array(NC + 1);
  const reason: (number[] | null)[] = new Array(NC + 1).fill(null);
  const activity = new Float64Array(NC + 1);
  const phase = new Int8Array(NC + 1);
  let varInc = 1;
  const trail: number[] = [];
  const trailLim: number[] = [];
  let qhead = 0;
  let decisions = 0, conflicts = 0;
  const clLits: number[][] = [];
  const clDead: number[] = [];
  const watches: number[][] = new Array(2 * (NC + 1));
  const lidx = (l: number) => l > 0 ? 2 * l : 2 * (-l) + 1;
  const watchAdd = (l: number, id: number) => { const k = lidx(l); (watches[k] ??= []).push(id); };
  const val = (l: number) => { const v = assign[l < 0 ? -l : l]; return v === 0 ? 0 : (l > 0 ? v : -v); };
  const dirtyR = new Uint8Array(H), dirtyC = new Uint8Array(W);
  const qR: number[] = [], qC: number[] = [];
  const enq = (l: number, rsn: number[] | null) => {
    const v = l < 0 ? -l : l;
    if (assign[v] !== 0) return assign[v] === (l > 0 ? 1 : -1);
    assign[v] = l > 0 ? 1 : -1;
    phase[v] = l > 0 ? 1 : 0;
    level[v] = trailLim.length;
    reason[v] = rsn;
    trail.push(l);
    const r = (v - 1) / W | 0, c = (v - 1) % W;
    if (!dirtyR[r]) { dirtyR[r] = 1; qR.push(r); }
    if (!dirtyC[c]) { dirtyC[c] = 1; qC.push(c); }
    return true;
  };
  const addLearnt = (lits: number[]) => {
    const id = clLits.length;
    clLits.push(lits); clDead.push(0);
    if (lits.length === 1) enq(lits[0], lits);
    else { watchAdd(lits[0], id); watchAdd(lits[1], id); }
    return id;
  };
  // VSIDS heap
  const hPos = new Int32Array(NC + 1).fill(-1);
  const hArr: number[] = [];
  const hSwap = (i: number, j: number) => { const t = hArr[i]; hArr[i] = hArr[j]; hArr[j] = t; hPos[hArr[i]] = i; hPos[hArr[j]] = j; };
  const hUp = (i: number) => { while (i > 0) { const par = (i - 1) >> 1; if (activity[hArr[par]] >= activity[hArr[i]]) break; hSwap(i, par); i = par; } };
  const hDown = (i: number) => {
    for (;;) {
      const l = 2 * i + 1, r = l + 1;
      let m = i;
      if (l < hArr.length && activity[hArr[l]] > activity[hArr[m]]) m = l;
      if (r < hArr.length && activity[hArr[r]] > activity[hArr[m]]) m = r;
      if (m === i) break;
      hSwap(i, m); i = m;
    }
  };
  const hIns = (v: number) => { if (hPos[v] >= 0) return; hPos[v] = hArr.length; hArr.push(v); hUp(hArr.length - 1); };
  const hUpd = (v: number) => { const i = hPos[v]; if (i >= 0) { hUp(i); hDown(i); } };
  const hPop = () => {
    while (hArr.length > 0) {
      const v = hArr[0];
      const last = hArr.pop()!;
      if (hArr.length > 0) { hArr[0] = last; hPos[last] = 0; hDown(0); }
      hPos[v] = -1;
      if (assign[v] === 0) return v;
    }
    return 0;
  };
  // seed activity/phase from raw counting marginals (unweighted)
  const marg = (n: number, blocks: number[]) => {
    const k = blocks.length, Wd = k + 1;
    const pref = new Float64Array((n + 1) * Wd);
    pref[0] = 1;
    for (let i = 1; i <= n; i++) pref[i * Wd] = pref[(i - 1) * Wd];
    for (let i = 1; i <= n; i++) for (let j = 1; j <= k; j++) {
      let v = pref[(i - 1) * Wd + j];
      const b = blocks[j - 1];
      if (i - b >= 0) v += pref[(i - b - 1 < 0 ? 0 : i - b - 1) * Wd + j - 1];
      pref[i * Wd + j] = v;
    }
    const suff = new Float64Array((n + 1) * Wd);
    suff[n * Wd + k] = 1;
    for (let i = n - 1; i >= 0; i--) for (let j = k; j >= 0; j--) {
      let v = suff[(i + 1) * Wd + j];
      if (j < k) { const b = blocks[j]; if (i + b <= n) v += suff[(i + b + 1 > n ? n : i + b + 1) * Wd + j + 1]; }
      suff[i * Wd + j] = v;
    }
    const tot = pref[n * Wd + k];
    const P = new Float64Array(n);
    if (tot <= 0) return P;
    for (let j = 0; j < k; j++) {
      const b = blocks[j];
      for (let s = 0; s + b <= n; s++) {
        const pre = s === 0 ? (j === 0 ? 1 : 0) : pref[(s - 1) * Wd + j];
        if (!pre) continue;
        const e = s + b + 1 > n ? n : s + b + 1;
        const suf = suff[e * Wd + j + 1];
        if (!suf) continue;
        const ways = pre * suf;
        for (let i = s; i < s + b; i++) P[i] += ways;
      }
    }
    for (let i = 0; i < n; i++) P[i] /= tot;
    return P;
  };
  {
    const mR = rows.map((b) => marg(W, b));
    const mC = cols.map((b) => marg(H, b));
    for (let r = 0; r < H; r++) for (let c = 0; c < W; c++) {
      const pr = mR[r][c], pc = mC[c][r];
      const a = pr * pc, b = (1 - pr) * (1 - pc);
      const pp = (a + b) > 0 ? a / (a + b) : 0.5;
      const v = cid(r, c);
      activity[v] = 1 + 100 * Math.abs(pp - 0.5);
      phase[v] = pp > 0.5 ? 1 : 0;
    }
  }
  for (let v = 1; v <= NC; v++) hIns(v);
  for (let r = 0; r < H; r++) { qR.push(r); dirtyR[r] = 1; }
  const rk = rows.map((b) => b.join(','));
  const ck = cols.map((b) => b.join(','));
  const memo = new Map<string, Uint8Array>();
  const propLearnt = () => {
    while (qhead < trail.length) {
      const p = trail[qhead++];
      const list = watches[lidx(-p)];
      if (!list) continue;
      for (let i = 0; i < list.length;) {
        const id = list[i];
        if (clDead[id]) { list[i] = list[list.length - 1]; list.pop(); continue; }
        const lits = clLits[id];
        if (lits[1] !== -p) { const t = lits[0]; lits[0] = lits[1]; lits[1] = t; }
        if (val(lits[0]) === 1) { i++; continue; }
        let found = -1;
        for (let j = 2; j < lits.length; j++) if (val(lits[j]) !== -1) { found = j; break; }
        if (found >= 0) {
          const nl = lits[found];
          lits[1] = nl; lits[found] = -p;
          watchAdd(nl, id);
          list[i] = list[list.length - 1]; list.pop();
          continue;
        }
        if (val(lits[0]) === -1) return lits;
        if (!enq(lits[0], lits)) return lits;
        i++;
      }
    }
    return null;
  };
  const solveLine = (isRow: boolean, idx: number) => {
    const n = isRow ? W : H;
    const blocks = isRow ? rows[idx] : cols[idx];
    const bkey = isRow ? rk[idx] : ck[idx];
    const known = new Int8Array(n);
    const knownLits: number[] = [];
    for (let i = 0; i < n; i++) {
      const v = isRow ? cid(idx, i) : cid(i, idx);
      const a = assign[v];
      known[i] = a === 1 ? F : a === -1 ? E : U;
      if (a !== 0) knownLits.push(a === 1 ? v : -v);
    }
    const key = n + '|' + bkey + '|' + known.join('');
    let forced = memo.get(key);
    if (!forced) {
      const res = lineSolve(n, blocks, known);
      if (!res.ok) return knownLits.map((l) => -l);
      forced = Uint8Array.from(res.forced); // copy: lineSolve reuses a shared scratch buffer
      if (memo.size >= 200000) memo.clear();
      memo.set(key, forced);
    }
    for (let i = 0; i < n; i++) {
      const f = forced[i];
      if (f === U) continue;
      const v = isRow ? cid(idx, i) : cid(i, idx);
      if (assign[v] !== 0) {
        if (assign[v] !== (f === F ? 1 : -1)) return knownLits.map((l) => -l);
        continue;
      }
      const lit = f === F ? v : -v;
      const rsn = knownLits.map((l) => -l);
      rsn.push(lit);
      enq(lit, rsn);
    }
    return null;
  };
  const propDP = () => {
    while (qR.length > 0 || qC.length > 0) {
      while (qR.length > 0) {
        const r = qR.pop()!; dirtyR[r] = 0;
        const confl = solveLine(true, r);
        if (confl) return confl;
      }
      while (qC.length > 0) {
        const c = qC.pop()!; dirtyC[c] = 0;
        const confl = solveLine(false, c);
        if (confl) return confl;
      }
    }
    return null;
  };
  const prop = () => {
    for (;;) {
      const c1 = propLearnt();
      if (c1) return c1;
      const c2 = propDP();
      if (c2) return c2;
      if (qhead >= trail.length && qR.length === 0 && qC.length === 0) return null;
    }
  };
  const bump = (v: number) => {
    activity[v] += varInc;
    if (activity[v] > 1e100) { for (let i = 1; i <= NC; i++) activity[i] *= 1e-100; varInc *= 1e-100; }
    hUpd(v);
  };
  const seen = new Int32Array(NC + 1);
  const lvlTag = new Int32Array(NC + 1);
  let curTag = 0;
  const analyze = (confl: number[]) => {
    curTag++;
    const learnt: number[] = [];
    let counter = 0, p = 0, pLit = 0, idx = trail.length - 1;
    let clause = confl, lbd = 0;
    do {
      for (const l of clause) {
        const v = l < 0 ? -l : l;
        if (v === p || seen[v] === curTag || level[v] === 0) continue;
        seen[v] = curTag;
        bump(v);
        if (level[v] === trailLim.length) counter++;
        else { learnt.push(l); if (lvlTag[v] !== curTag) { lvlTag[v] = curTag; lbd++; } }
      }
      while (idx >= 0 && seen[trail[idx] < 0 ? -trail[idx] : trail[idx]] !== curTag) idx--;
      if (idx < 0) break;
      pLit = trail[idx];
      p = pLit < 0 ? -pLit : pLit;
      idx--;
      clause = reason[p]!;
      if (!clause) { counter = 0; break; }
      counter--;
    } while (counter > 0);
    learnt.push(-pLit);
    let backLevel = 0;
    for (let k = 0; k < learnt.length - 1; k++) {
      const lv = level[learnt[k] < 0 ? -learnt[k] : learnt[k]];
      if (lv > backLevel) backLevel = lv;
    }
    return { learnt, backLevel };
  };
  const backjump = (toLevel: number) => {
    while (trailLim.length > toLevel) {
      const lim = trailLim.pop()!;
      for (let i = trail.length - 1; i >= lim; i--) {
        const l = trail[i], v = l < 0 ? -l : l;
        assign[v] = 0; reason[v] = null; hIns(v);
      }
      trail.length = lim;
    }
    qhead = trail.length;
    qR.length = 0; qC.length = 0;
    for (let r = 0; r < H; r++) { dirtyR[r] = 1; qR.push(r); }
    for (let c = 0; c < W; c++) { dirtyC[c] = 1; qC.push(c); }
  };
  const luby = (i: number): number => {
    let k = 1;
    while ((1 << k) - 1 < i) k++;
    if (i === (1 << k) - 1) return 1 << (k - 1);
    return luby(i - (1 << (k - 1)) + 1);
  };
  let restartNum = 1, nextRestart = luby(1) * 100;
  while (true) {
    const confl = prop();
    if (confl) {
      conflicts++;
      if (trailLim.length === 0) return { status: 'UNSAT', grid: null as unknown as Uint8Array, decisions };
      const { learnt, backLevel } = analyze(confl);
      backjump(backLevel);
      addLearnt(learnt);
      varInc /= 0.95;
      if (conflicts >= nextRestart) { backjump(0); restartNum++; nextRestart = conflicts + luby(restartNum) * 100; }
      if (conflicts >= nodeBudget || decisions >= nodeBudget) return { status: 'UNKNOWN', grid: null as unknown as Uint8Array, decisions };
      continue;
    }
    const br = hPop();
    if (br === 0) {
      const grid = new Uint8Array(NC);
      for (let r = 0; r < H; r++) for (let c = 0; c < W; c++) grid[r * W + c] = assign[cid(r, c)] === 1 ? F : E;
      return { status: 'SAT', grid, decisions };
    }
    decisions++;
    trailLim.push(trail.length);
    enq(phase[br] ? br : -br, null);
    if (decisions >= nodeBudget) return { status: 'UNKNOWN', grid: null as unknown as Uint8Array, decisions };
  }
}

// ---- verify a grid (F/E) against every clue ----
function verify(p: Puz, grid: Uint8Array) {
  const { W, H, rows, cols } = p;
  const blocksOf = (s: string) => { const b: number[] = []; let n = 0; for (const ch of s) { if (ch === '#') n++; else if (n) { b.push(n); n = 0; } } if (n) b.push(n); return b; };
  const eq = (a: number[], b: number[]) => a.length === b.length && a.every((v, i) => v === b[i]);
  for (let r = 0; r < H; r++) { let s = ''; for (let c = 0; c < W; c++) s += grid[r * W + c] === F ? '#' : '.'; if (!eq(blocksOf(s), rows[r])) return false; }
  for (let c = 0; c < W; c++) { let s = ''; for (let r = 0; r < H; r++) s += grid[r * W + c] === F ? '#' : '.'; if (!eq(blocksOf(s), cols[c])) return false; }
  return true;
}

// ---- solve one instance: hybrid first, CDCL fallback, best-effort last ----
const DBG = !!process.env.NG_DEBUG;
const dbg = (...a: unknown[]) => { if (DBG) console.error(...a); };
function solveOne(p: Puz) {
  const { W, H } = p;
  const N = W * H;
  const t0 = Date.now();
  const base = new Uint8Array(N);
  if (!propagate(p, base)) return new Uint8Array(N).fill(E); // infeasible (should not happen)
  let allSet = true;
  for (let i = 0; i < N; i++) if (base[i] === 0) { allSet = false; break; }
  if (allSet) return base;
  const bp = runBP(p, base, 120, 0.5);
  dbg(`  BP ${(Date.now() - t0) / 1000}s`);
  const bel = new Float64Array(N);
  for (let r = 0; r < H; r++) for (let c = 0; c < W; c++) {
    const idx = r * W + c;
    bel[idx] = base[idx] !== 0 ? (base[idx] === F ? 1 : 0) : belief(bp.qR, bp.qC, r, c);
  }
  const start = new Uint8Array(N);
  for (let i = 0; i < N; i++) start[i] = base[i] === F ? F : base[i] === E ? E : (bel[i] > 0.5 ? F : E);
  const hyb = solveHybrid(p, base, bel, start, 3000);
  dbg(`  hybrid ${hyb.status} ${(Date.now() - t0) / 1000}s`);
  if (hyb.status === 'SAT' && verify(p, hyb.grid)) return hyb.grid;
  // CDCL fallback only for mid/small instances (max side <= 55): it solves the
  // mid tier (e.g. practice i006) but never the large tier, so skip it there.
  if (Math.max(W, H) <= 55) {
    const cd = solveCDCL(p, 12000);
    dbg(`  cdcl ${cd.status} ${(Date.now() - t0) / 1000}s`);
    if (cd.status === 'SAT' && verify(p, cd.grid)) return cd.grid;
  }
  return start; // best-effort: BP-majority assignment (always well-formed)
}

for (const id of readdirSync(I).sort()) {
  const p = parsePuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  const grid = solveOne(p);
  const lines: string[] = [];
  for (let r = 0; r < p.H; r++) {
    let s = '';
    for (let c = 0; c < p.W; c++) s += grid[r * p.W + c] === F ? '#' : '.';
    lines.push(s);
  }
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), lines.join('\n') + '\n');
}

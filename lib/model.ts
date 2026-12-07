// Token radar v4 model library.
//
// Everything the board claims is computed here from the sealed snapshot:
// lane accounting, brand families and the own-token definition, a value
// model fitted on own-token priced comparables, a ridge logistic model of
// own-token odds fitted on peers, farm economics, and the eight-step farm
// plans. The dashboard script carries a mirror of the two model fits so
// the page can refit both models in the browser from the embedded tuples
// and recompute every row; the checksum in the metadata lets the page
// prove its recomputation matches this program's board.
//
// Determinism: no wall clock is read anywhere below, the only randomness
// is a seeded generator used for bootstrap refits, and every sort has an
// explicit tie-break.

export interface Proto {
  slug: string;
  name: string;
  category: string | null;
  chains: string[];
  tvl_usd: number;
  change_7d: number | null;
  mcap_usd: number | null;
  listed_at: string | null;
  gecko_id: string | null;
  symbol: string | null;
}

export interface Snapshot {
  as_of: string;
  source: string;
  floor_usd: number;
  protocols: Proto[];
  watchlist: string[];
}

// ------------------------------------------------------------------ rules

export const EXCLUDED_CATS = new Set([
  'Bridge', 'Canonical Bridge', 'Liquid Staking', 'Liquid Restaking',
  'Restaked BTC', 'CEX',
]);

const EXCHANGE_PREFIXES = [
  'Binance', 'Coinbase', 'Bybit', 'Kraken', 'Bitget', 'OKX', 'Bitfinex',
  'Gemini',
];

const VERSION_TAIL = /\s(V\d+(\.\d+)?|v\d+(\.\d+)?|\d+\.\d+)$/;
const WRAPPED_WORD = /\b(wrapped|staked|staking)\b/i;

export const recordsToken = (p: Proto): boolean =>
  p.gecko_id !== null || p.symbol !== null;

const versionNamed = (p: Proto): boolean => VERSION_TAIL.test(p.name);
const wrappedWording = (p: Proto): boolean => WRAPPED_WORD.test(p.name);
const exchangeNamed = (p: Proto): boolean =>
  EXCHANGE_PREFIXES.some((e) => p.name.startsWith(e));

// The candidate screens, applied to a tokenless protocol. A protocol that
// records a token is never a candidate; the screens decide which tokenless
// protocols are pre-token candidates and which are set aside.
export function passesScreens(p: Proto): boolean {
  if (versionNamed(p)) return false;
  if (p.category !== null && EXCLUDED_CATS.has(p.category)) return false;
  if (wrappedWording(p)) return false;
  if (exchangeNamed(p)) return false;
  return true;
}

export const isCandidate = (p: Proto): boolean =>
  !recordsToken(p) && passesScreens(p);

// Why a tokenless protocol that fails the screens is set aside. The order
// names the strongest reason first: an exchange product is never ranked
// as pre-token even when its name also ends in a version marker.
export function setAsideReason(p: Proto): string {
  if (p.category === 'CEX' || exchangeNamed(p)) return 'exchange or CEX category';
  if (p.category === 'Bridge' || p.category === 'Canonical Bridge') return 'bridge category';
  if (p.category === 'Liquid Staking' || p.category === 'Liquid Restaking' ||
      p.category === 'Restaked BTC') return 'liquid staking or restaking category';
  if (versionNamed(p)) return 'version-named';
  return 'wrapped or staked wording';
}

// ------------------------------------------------------------- brand kin

export const familyKey = (slug: string): string => slug.split('-')[0];

export interface Families {
  members: Map<string, Proto[]>;
  flagship: Map<string, Proto>;
}

export function buildFamilies(protos: Proto[]): Families {
  const members = new Map<string, Proto[]>();
  for (const p of protos) {
    const k = familyKey(p.slug);
    const arr = members.get(k);
    if (arr) arr.push(p); else members.set(k, [p]);
  }
  const flagship = new Map<string, Proto>();
  for (const [k, arr] of members) {
    const sorted = [...arr].sort((a, b) =>
      b.tvl_usd - a.tvl_usd || (a.slug < b.slug ? -1 : 1));
    flagship.set(k, sorted[0]);
  }
  return { members, flagship };
}

// A protocol records an OWN token when it records a token and is not
// merely showing its brand flagship's token. A non-flagship whose symbol
// matches the flagship's symbol (any case) or whose gecko id equals the
// flagship's records an inherited token: real for lane accounting, but
// not an own launch, so it is neither an odds positive nor a priced
// comparable.
export function recordsOwnToken(p: Proto, fams: Families): boolean {
  if (!recordsToken(p)) return false;
  const flag = fams.flagship.get(familyKey(p.slug)) as Proto;
  if (flag.slug === p.slug) return true;
  if (p.symbol !== null && flag.symbol !== null &&
      p.symbol.toLowerCase() === flag.symbol.toLowerCase()) return false;
  if (p.gecko_id !== null && flag.gecko_id !== null &&
      p.gecko_id === flag.gecko_id) return false;
  return true;
}

export const isChild = (p: Proto, fams: Families): boolean => {
  const k = familyKey(p.slug);
  return (fams.members.get(k) as Proto[]).length >= 2 &&
    (fams.flagship.get(k) as Proto).slug !== p.slug;
};

export interface Parented { tokenFlag: boolean; tokenlessFlag: boolean }

export function parentedFlags(p: Proto, fams: Families): Parented {
  if (!isChild(p, fams)) return { tokenFlag: false, tokenlessFlag: false };
  const flag = fams.flagship.get(familyKey(p.slug)) as Proto;
  return recordsToken(flag)
    ? { tokenFlag: true, tokenlessFlag: false }
    : { tokenFlag: false, tokenlessFlag: true };
}

// --------------------------------------------------------------- features

export const DAY_MS = 86400000;

export function ageDays(p: Proto, asOf: string): number | null {
  if (p.listed_at === null) return null;
  const t = Date.parse(p.listed_at + 'T00:00:00Z');
  const a = Date.parse(asOf + 'T00:00:00Z');
  return Math.round((a - t) / DAY_MS);
}

export const sizeX = (tvl: number): number => Math.log10(tvl / 1e8);
export const growthX = (chg: number | null): number =>
  Math.tanh((chg === null ? 0 : chg) / 25);
export const chainsX = (n: number): number => Math.log(Math.max(1, n));
export const placeboX = (name: string): number => name.length % 7;

// ------------------------------------------------------------ small math

export function median(xs: number[]): number {
  const s = [...xs].sort((a, b) => a - b);
  const m = s.length >> 1;
  return s.length % 2 === 1 ? s[m] : (s[m - 1] + s[m]) / 2;
}

export function quantile(xs: number[], q: number): number {
  const s = [...xs].sort((a, b) => a - b);
  if (s.length === 1) return s[0];
  const pos = (s.length - 1) * q;
  const lo = Math.floor(pos);
  const frac = pos - lo;
  return s[lo] + frac * (s[Math.min(lo + 1, s.length - 1)] - s[lo]);
}

export const mean = (xs: number[]): number =>
  xs.reduce((a, b) => a + b, 0) / xs.length;

export function popStd(xs: number[]): number {
  const m = mean(xs);
  return Math.sqrt(xs.reduce((a, b) => a + (b - m) * (b - m), 0) / xs.length);
}

export function sampleStd(xs: number[]): number {
  if (xs.length < 2) return 0;
  const m = mean(xs);
  return Math.sqrt(
    xs.reduce((a, b) => a + (b - m) * (b - m), 0) / (xs.length - 1));
}

// Solve A x = b by Gaussian elimination with partial pivoting.
export function solveLinear(A: number[][], b: number[]): number[] {
  const n = b.length;
  const M = A.map((row, i) => [...row, b[i]]);
  for (let col = 0; col < n; col++) {
    let piv = col;
    for (let r = col + 1; r < n; r++) {
      if (Math.abs(M[r][col]) > Math.abs(M[piv][col])) piv = r;
    }
    if (piv !== col) { const t = M[piv]; M[piv] = M[col]; M[col] = t; }
    const d = M[col][col] === 0 ? 1e-12 : M[col][col];
    for (let r = 0; r < n; r++) {
      if (r === col) continue;
      const f = M[r][col] / d;
      if (f === 0) continue;
      for (let c = col; c <= n; c++) M[r][c] -= f * M[col][c];
    }
  }
  return M.map((row, i) => row[n] / (M[i][i] === 0 ? 1e-12 : M[i][i]));
}

export function ols(X: number[][], y: number[]): number[] {
  const p = X[0].length;
  const A: number[][] = Array.from({ length: p }, () => new Array(p).fill(0));
  const b = new Array(p).fill(0);
  for (let i = 0; i < X.length; i++) {
    for (let j = 0; j < p; j++) {
      b[j] += X[i][j] * y[i];
      for (let k = 0; k < p; k++) A[j][k] += X[i][j] * X[i][k];
    }
  }
  return solveLinear(A, b);
}

export const sigmoid = (z: number): number =>
  z >= 0 ? 1 / (1 + Math.exp(-z)) : Math.exp(z) / (1 + Math.exp(z));

// Ridge logistic regression by Newton iterations. X rows already carry
// the intercept column; pen[j] is the ridge penalty on coefficient j.
export function fitLogistic(
  X: number[][], y: number[], pen: number[], iters: number,
  start?: number[],
): number[] {
  const p = X[0].length;
  const base = Math.min(0.999, Math.max(0.001, mean(y)));
  const beta = start ? [...start] : new Array(p).fill(0);
  if (!start) beta[0] = Math.log(base / (1 - base));
  for (let it = 0; it < iters; it++) {
    const g = new Array(p).fill(0);
    const H: number[][] = Array.from({ length: p }, () => new Array(p).fill(0));
    for (let i = 0; i < X.length; i++) {
      let z = 0;
      for (let j = 0; j < p; j++) z += X[i][j] * beta[j];
      const pr = sigmoid(z);
      const w = Math.max(pr * (1 - pr), 1e-9);
      const r = pr - y[i];
      for (let j = 0; j < p; j++) {
        g[j] += X[i][j] * r;
        for (let k = 0; k < p; k++) H[j][k] += X[i][j] * X[i][k] * w;
      }
    }
    for (let j = 0; j < p; j++) { g[j] += pen[j] * beta[j]; H[j][j] += pen[j]; }
    const step = solveLinear(H, g);
    let biggest = 0;
    for (let j = 0; j < p; j++) {
      beta[j] -= step[j];
      biggest = Math.max(biggest, Math.abs(step[j]));
    }
    if (biggest < 1e-10) break;
  }
  return beta;
}

export function auc(scores: number[], y: number[]): number {
  const pos = scores.filter((_, i) => y[i] === 1);
  const neg = scores.filter((_, i) => y[i] === 0);
  if (pos.length === 0 || neg.length === 0) return 0.5;
  let wins = 0;
  for (const a of pos) for (const b of neg) {
    wins += a > b ? 1 : a === b ? 0.5 : 0;
  }
  return wins / (pos.length * neg.length);
}

export const brier = (probs: number[], y: number[]): number =>
  mean(probs.map((p, i) => (p - y[i]) * (p - y[i])));

// Seeded generator (mulberry32) for bootstrap resampling.
export function rng(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// FNV-1a over the ranked board rows; the dashboard recomputes the same
// string from its browser-refitted rows and compares.
export function boardChecksum(
  rows: { slug: string; rank: number; implied: number }[],
): string {
  let h = 0x811c9dc5;
  const s = rows.map((r) => `${r.slug}|${r.rank}|${r.implied};`).join('');
  for (let i = 0; i < s.length; i++) {
    h ^= s.charCodeAt(i);
    h = Math.imul(h, 0x01000193);
  }
  return (h >>> 0).toString(16).padStart(8, '0');
}

// ------------------------------------------------------------ value model

export interface Comp {
  p: Proto;
  y: number; // log10 market cap
  size: number;
  growth: number;
  age: number; // years listed, median-imputed when unreported
  ageKnown: boolean;
  chains: number;
  placebo: number;
  cat: string;
  listed: string | null;
}

export type ValueTerm = 'growth' | 'age' | 'chains' | 'placebo';

export interface ValueSpec {
  terms: ValueTerm[];
  category: boolean;
  // Shrinkage strength for the category effect: a category with n
  // comparables keeps the share n / (n + catK) of its median residual.
  // Chosen by the evidence sweep in selectValueTerms, never fixed.
  catK: number;
}

export interface ValueFit {
  spec: ValueSpec;
  beta: number[]; // intercept, size slope, then one per kept term
  catEff: Map<string, number>;
  n: number;
}

function compRow(c: Comp, spec: ValueSpec): number[] {
  const row = [1, c.size];
  for (const t of spec.terms) row.push(c[t]);
  return row;
}

export function fitValue(comps: Comp[], spec: ValueSpec): ValueFit {
  const beta = ols(comps.map((c) => compRow(c, spec)), comps.map((c) => c.y));
  const catEff = new Map<string, number>();
  if (spec.category) {
    const resid = new Map<string, number[]>();
    comps.forEach((c, i) => {
      const row = compRow(c, spec);
      const pred = row.reduce((a, v, j) => a + v * beta[j], 0);
      const arr = resid.get(c.cat);
      if (arr) arr.push(c.y - pred); else resid.set(c.cat, [c.y - pred]);
      void i;
    });
    for (const [cat, rs] of resid) {
      catEff.set(cat, median(rs) * (rs.length / (rs.length + spec.catK)));
    }
  }
  return { spec, beta, catEff, n: comps.length };
}

export function predictValueLog(
  fit: ValueFit, f: { size: number; growth: number; age: number;
    chains: number; placebo: number; cat: string },
): number {
  let v = fit.beta[0] + fit.beta[1] * f.size;
  fit.spec.terms.forEach((t, i) => { v += fit.beta[2 + i] * f[t]; });
  if (fit.spec.category) v += fit.catEff.get(f.cat) ?? 0;
  return v;
}

const rmseLog = (preds: number[], ys: number[]): number =>
  Math.sqrt(mean(preds.map((p, i) => (p - ys[i]) * (p - ys[i]))));

const missFactor = (predLog: number, y: number): number =>
  Math.pow(10, Math.abs(predLog - y));

// Walk-forward split: comparables with a listing date, ordered by that
// date (slug breaks ties); the earlier half trains, the later half is
// scored. Returns null when either half is empty.
function wfSplit<T extends { listed: string | null; p: Proto }>(
  items: T[],
): { train: T[]; test: T[] } | null {
  const dated = items.filter((c) => c.listed !== null)
    .sort((a, b) => (a.listed as string) < (b.listed as string) ? -1
      : (a.listed as string) > (b.listed as string) ? 1
      : a.p.slug < b.p.slug ? -1 : 1);
  if (dated.length < 4) return null;
  const half = Math.floor(dated.length / 2);
  return { train: dated.slice(0, half), test: dated.slice(half) };
}

export interface ValueScores {
  foldA: number; foldB: number; looMiss: number; wfMiss: number;
}

export function scoreValue(comps: Comp[], spec: ValueSpec): ValueScores {
  const bySlug = [...comps].sort((a, b) => (a.p.slug < b.p.slug ? -1 : 1));
  const foldA = bySlug.filter((_, i) => i % 2 === 0);
  const foldB = bySlug.filter((_, i) => i % 2 === 1);
  const fitA = fitValue(foldA, spec);
  const fitB = fitValue(foldB, spec);
  const eA = rmseLog(foldB.map((c) => predictValueLog(fitA, c)), foldB.map((c) => c.y));
  const eB = rmseLog(foldA.map((c) => predictValueLog(fitB, c)), foldA.map((c) => c.y));
  const looMisses = comps.map((c, i) => {
    const rest = comps.filter((_, j) => j !== i);
    return missFactor(predictValueLog(fitValue(rest, spec), c), c.y);
  });
  const wf = wfSplit(comps);
  let wfMiss = NaN;
  if (wf) {
    const fit = fitValue(wf.train, spec);
    wfMiss = median(wf.test.map((c) => missFactor(predictValueLog(fit, c), c.y)));
  }
  return { foldA: eA, foldB: eB, looMiss: median(looMisses), wfMiss };
}

export function scoreFlat(comps: Comp[]): ValueScores {
  const flat = (train: Comp[], c: Comp): number =>
    Math.log10(median(train.map((t) => (t.p.mcap_usd as number) / t.p.tvl_usd)) * c.p.tvl_usd);
  const bySlug = [...comps].sort((a, b) => (a.p.slug < b.p.slug ? -1 : 1));
  const foldA = bySlug.filter((_, i) => i % 2 === 0);
  const foldB = bySlug.filter((_, i) => i % 2 === 1);
  const eA = rmseLog(foldB.map((c) => flat(foldA, c)), foldB.map((c) => c.y));
  const eB = rmseLog(foldA.map((c) => flat(foldB, c)), foldA.map((c) => c.y));
  const looMisses = comps.map((c, i) =>
    missFactor(flat(comps.filter((_, j) => j !== i), c), c.y));
  const wf = wfSplit(comps);
  const wfMiss = wf
    ? median(wf.test.map((c) => missFactor(flat(wf.train, c), c.y))) : NaN;
  return { foldA: eA, foldB: eB, looMiss: median(looMisses), wfMiss };
}

export interface TermRow {
  term: string;
  label: string;
  foldA: number; foldB: number; looMiss: number; wfMiss: number;
  verdict: 'kept' | 'rejected' | 'baseline';
}

export interface KSweepRow {
  k: number; foldA: number; foldB: number; looMiss: number;
  wfMiss: number; eligible: boolean; chosen: boolean;
}

// Sequential selection: a term joins only when it lowers the fold error
// on both slug-parity folds and does not worsen the walk-forward median
// miss factor by more than one percent. The one-percent tolerance is
// there because the walk-forward median is taken over 35 held-out
// comparables: a single protocol moving across the median shifts it by
// more than that, so a hair-thin worsening is a tie, not evidence. The
// flat baseline is scored first, for contrast.
//
// The category shrinkage k is itself chosen by evidence before the
// category term is judged. Four strengths are tried (8, 16, 20, 32).
// A tried k stays eligible while both of its fold errors sit within
// 0.01 of the best fold errors across the tried values; among the
// eligible values the one with the lowest leave-one-out median miss
// wins, and a tie goes to the larger k, the more conservative shrink.
// A small fixed k would let a category backed by a single comparable
// print a multiplier near 2.0 on one protocol's residual; the sweep
// lets the held-out evidence, not a constant, decide how far a thin
// category may move a price.
export function selectValueTerms(comps: Comp[]): {
  spec: ValueSpec; table: TermRow[]; kSweep: KSweepRow[];
} {
  const table: TermRow[] = [];
  const flat = scoreFlat(comps);
  table.push({ term: 'flat', label: 'Flat median multiple (baseline)',
    ...flat, verdict: 'baseline' });
  let spec: ValueSpec = { terms: [], category: false, catK: 8 };
  let cur = scoreValue(comps, spec);
  table.push({ term: 'size', label: 'Size curve: log cap on log TVL',
    ...cur, verdict: 'kept' });
  const improves = (next: ValueScores): boolean =>
    next.foldA < cur.foldA && next.foldB < cur.foldB &&
    next.wfMiss <= cur.wfMiss * 1.01;
  const tried = [8, 16, 20, 32].map((k) => ({
    k, s: scoreValue(comps, { terms: [], category: true, catK: k }),
  }));
  const bestFoldA = Math.min(...tried.map((t) => t.s.foldA));
  const bestFoldB = Math.min(...tried.map((t) => t.s.foldB));
  const kSweep: KSweepRow[] = tried.map((t) => ({
    k: t.k, ...t.s,
    eligible: t.s.foldA <= bestFoldA + 0.01 && t.s.foldB <= bestFoldB + 0.01,
    chosen: false,
  }));
  let chosenK = kSweep[0];
  for (const row of kSweep) {
    if (!row.eligible) continue;
    // Rows ascend in k, so a later row with an equal miss replaces the
    // earlier one: ties settle on the larger, more conservative k.
    if (!chosenK.eligible || row.looMiss <= chosenK.looMiss) chosenK = row;
  }
  chosenK.chosen = true;
  const catSpec: ValueSpec = { terms: [], category: true, catK: chosenK.k };
  const catScores: ValueScores = {
    foldA: chosenK.foldA, foldB: chosenK.foldB,
    looMiss: chosenK.looMiss, wfMiss: chosenK.wfMiss,
  };
  const catKept = improves(catScores);
  table.push({ term: 'category',
    label: `Category effect (shrunk median residual, k = ${chosenK.k} chosen by evidence)`,
    ...catScores, verdict: catKept ? 'kept' : 'rejected' });
  if (catKept) { spec = catSpec; cur = catScores; }
  const labels: Record<ValueTerm, string> = {
    growth: 'Seven-day growth, tanh-scaled at 25 points',
    age: 'No-token age, years listed',
    chains: 'Chain count, log',
    placebo: 'Placebo: name length modulo 7',
  };
  for (const t of ['growth', 'age', 'chains', 'placebo'] as ValueTerm[]) {
    const trial: ValueSpec = { terms: [...spec.terms, t],
      category: spec.category, catK: spec.catK };
    const s = scoreValue(comps, trial);
    const kept = improves(s);
    table.push({ term: t, label: labels[t], ...s,
      verdict: kept ? 'kept' : 'rejected' });
    if (kept) { spec = trial; cur = s; }
  }
  return { spec, table, kSweep };
}

// Leave-one-out residuals of a value spec, one per comparable, in the
// order given. These set the prediction bands and the peer misses.
export function looResiduals(comps: Comp[], spec: ValueSpec): number[] {
  return comps.map((c, i) => {
    const fit = fitValue(comps.filter((_, j) => j !== i), spec);
    return c.y - predictValueLog(fit, c);
  });
}

// ------------------------------------------------------------- odds model

export interface Peer {
  p: Proto;
  y: number; // 1 when the protocol records an own token
  age: number; size: number; growth: number;
  pt: number; ptl: number; chains: number; placebo: number;
  cat: string;
  listed: string | null;
}

export type OddsTerm =
  'age' | 'size' | 'growth' | 'category' | 'pt' | 'ptl' | 'chains' | 'placebo';

export interface OddsSpec { terms: OddsTerm[]; catPenalty: number }

export interface OddsFit {
  spec: OddsSpec;
  beta: number[];
  cats: string[];
  center: Map<string, number>;
  scale: Map<string, number>;
}

const NUMERIC_TERMS = ['age', 'size', 'growth', 'chains', 'placebo'] as const;
const NUM_PENALTY = 1;

export function peerDesign(
  peers: Peer[], spec: OddsSpec,
  center: Map<string, number>, scale: Map<string, number>, cats: string[],
): { X: number[][]; pen: number[] } {
  const has = (t: OddsTerm): boolean => spec.terms.includes(t);
  const X = peers.map((peer) => {
    const row = [1];
    for (const t of NUMERIC_TERMS) {
      if (t === 'age' && has('age')) row.push((peer.age - (center.get('age') as number)) / (scale.get('age') as number));
      if (t === 'size' && has('size')) row.push((peer.size - (center.get('size') as number)) / (scale.get('size') as number));
      if (t === 'growth' && has('growth')) row.push((peer.growth - (center.get('growth') as number)) / (scale.get('growth') as number));
      if (t === 'chains' && has('chains')) row.push((peer.chains - (center.get('chains') as number)) / (scale.get('chains') as number));
      if (t === 'placebo' && has('placebo')) row.push((peer.placebo - (center.get('placebo') as number)) / (scale.get('placebo') as number));
    }
    if (has('pt')) row.push(peer.pt);
    if (has('ptl')) row.push(peer.ptl);
    if (has('category')) for (const c of cats) row.push(peer.cat === c ? 1 : 0);
    return row;
  });
  const pen = [0];
  for (const t of NUMERIC_TERMS) if (has(t as OddsTerm)) pen.push(NUM_PENALTY);
  if (has('pt')) pen.push(NUM_PENALTY);
  if (has('ptl')) pen.push(NUM_PENALTY);
  if (has('category')) for (let i = 0; i < cats.length; i++) pen.push(spec.catPenalty);
  return { X, pen };
}

export function fitOdds(
  peers: Peer[], spec: OddsSpec, iters = 40, start?: number[],
  fixed?: { center: Map<string, number>; scale: Map<string, number>; cats: string[] },
): OddsFit {
  const center = fixed?.center ?? new Map<string, number>();
  const scale = fixed?.scale ?? new Map<string, number>();
  if (!fixed) {
    for (const t of NUMERIC_TERMS) {
      const xs = peers.map((p) => p[t]);
      center.set(t, mean(xs));
      scale.set(t, popStd(xs) || 1);
    }
  }
  const cats = fixed?.cats ??
    [...new Set(peers.map((p) => p.cat))].sort();
  const { X, pen } = peerDesign(peers, spec, center, scale, cats);
  const beta = fitLogistic(X, peers.map((p) => p.y), pen, iters, start);
  return { spec, beta, cats, center, scale };
}

export function predictOdds(
  fit: OddsFit,
  f: { age: number; size: number; growth: number; pt: number; ptl: number;
    chains: number; placebo: number; cat: string },
): number {
  const probe: Peer = {
    p: null as unknown as Proto, y: 0, age: f.age, size: f.size,
    growth: f.growth, pt: f.pt, ptl: f.ptl, chains: f.chains,
    placebo: f.placebo, cat: f.cat, listed: null,
  };
  const { X } = peerDesign([probe], fit.spec, fit.center, fit.scale, fit.cats);
  const z = X[0].reduce((a, v, j) => a + v * fit.beta[j], 0);
  return sigmoid(z);
}

export interface OddsScores {
  foldA: number; foldB: number; aucA: number; aucB: number;
  wfBrier: number; wfAuc: number;
}

export function scoreOdds(peers: Peer[], spec: OddsSpec): OddsScores {
  const bySlug = [...peers].sort((a, b) => (a.p.slug < b.p.slug ? -1 : 1));
  const foldA = bySlug.filter((_, i) => i % 2 === 0);
  const foldB = bySlug.filter((_, i) => i % 2 === 1);
  const fitA = fitOdds(foldA, spec);
  const fitB = fitOdds(foldB, spec);
  const pB = foldB.map((p) => predictOdds(fitA, p));
  const pA = foldA.map((p) => predictOdds(fitB, p));
  const wf = wfSplit(peers);
  let wfBrier = NaN, wfAuc = NaN;
  if (wf) {
    const fit = fitOdds(wf.train, spec);
    const probs = wf.test.map((p) => predictOdds(fit, p));
    wfBrier = brier(probs, wf.test.map((p) => p.y));
    wfAuc = auc(probs, wf.test.map((p) => p.y));
  }
  return {
    foldA: brier(pB, foldB.map((p) => p.y)),
    foldB: brier(pA, foldA.map((p) => p.y)),
    aucA: auc(pB, foldB.map((p) => p.y)),
    aucB: auc(pA, foldA.map((p) => p.y)),
    wfBrier, wfAuc,
  };
}

export interface OddsTermRow {
  term: string; label: string;
  foldA: number; foldB: number; aucA: number; aucB: number;
  wfBrier: number; wfAuc: number;
  verdict: 'kept' | 'rejected' | 'baseline';
  catPenalty?: number;
}

export interface CatPenaltyRow {
  penalty: number; foldA: number; foldB: number; aucA: number;
  aucB: number; wfBrier: number; wfAuc: number;
  passes: boolean; chosen: boolean;
}

// A term joins only when it lowers the Brier score by at least five
// ten-thousandths on both folds and on the walk-forward split. The
// materiality floor keeps a noise-level gain from entering the model
// on the strength of a single peer, and it binds every term alike,
// placebo included: the placebo's verdict is whatever the rule gives
// on the computed figures, never arranged.
//
// Terms are tested in a fixed order that puts the snapshot's strongest
// own-token signals first: age in years, then the bounded seven-day
// growth, then the two parented flags, then size, then category, then
// chain count, and the placebo last. The category term is a joint
// ridge over the category indicator columns, so its penalty is swept
// at the category step: 2, 5, 10, 20 and 40 in this solver's scaling.
// The penalty kept is the one that satisfies the keep rule with the
// best walk-forward Brier (a tie goes to the larger penalty); when no
// penalty satisfies the rule the category term is rejected and the
// table shows the best walk-forward attempt.
export function selectOddsTerms(peers: Peer[]): {
  spec: OddsSpec; table: OddsTermRow[]; catSweep: CatPenaltyRow[];
} {
  const table: OddsTermRow[] = [];
  const catSweep: CatPenaltyRow[] = [];
  let spec: OddsSpec = { terms: [], catPenalty: 10 };
  let cur = scoreOdds(peers, spec);
  table.push({ term: 'intercept', label: 'Intercept only (base rate)',
    ...cur, verdict: 'baseline' });
  const EPS = 0.0005;
  const improves = (n: OddsScores): boolean =>
    n.foldA < cur.foldA - EPS && n.foldB < cur.foldB - EPS &&
    n.wfBrier < cur.wfBrier - EPS;
  const labels: Record<OddsTerm, string> = {
    age: 'Age in years listed',
    growth: 'Seven-day growth, tanh-bounded at 25 points',
    pt: 'Parented with token flagship',
    ptl: 'Parented with tokenless flagship',
    size: 'Size, log TVL in hundreds of millions',
    category: 'Category indicators (joint ridge)',
    chains: 'Chain count, log',
    placebo: 'Placebo: name length modulo 7',
  };
  const order: OddsTerm[] =
    ['age', 'growth', 'pt', 'ptl', 'size', 'category', 'chains', 'placebo'];
  for (const t of order) {
    if (t === 'category') {
      for (const pen of [2, 5, 10, 20, 40]) {
        const trial: OddsSpec = { terms: [...spec.terms, 'category'], catPenalty: pen };
        const s = scoreOdds(peers, trial);
        catSweep.push({ penalty: pen, ...s, passes: improves(s), chosen: false });
      }
      const passing = catSweep.filter((r) => r.passes);
      const pool = passing.length ? passing : catSweep;
      // Ascending penalty order with a non-strict comparison settles a
      // walk-forward tie on the larger, steadier penalty.
      let pick = pool[0];
      for (const row of pool) if (row.wfBrier <= pick.wfBrier) pick = row;
      pick.chosen = true;
      const pickSpec: OddsSpec = { terms: [...spec.terms, 'category'],
        catPenalty: pick.penalty };
      const pickScores: OddsScores = {
        foldA: pick.foldA, foldB: pick.foldB, aucA: pick.aucA,
        aucB: pick.aucB, wfBrier: pick.wfBrier, wfAuc: pick.wfAuc,
      };
      table.push({ term: 'category', label: labels.category, ...pickScores,
        verdict: passing.length ? 'kept' : 'rejected',
        catPenalty: pick.penalty });
      if (passing.length) { spec = pickSpec; cur = pickScores; }
      continue;
    }
    const trial: OddsSpec = { terms: [...spec.terms, t], catPenalty: spec.catPenalty };
    const s = scoreOdds(peers, trial);
    const kept = improves(s);
    table.push({ term: t, label: labels[t], ...s,
      verdict: kept ? 'kept' : 'rejected' });
    if (kept) { spec = trial; cur = s; }
  }
  return { spec, table, catSweep };
}

// ------------------------------------------------------------ farm money

// Typical transaction fee per chain, in dollars. Ethereum is the dear
// one at three dollars; Solana is twenty-five cents; common layer-two
// chains sit between forty and sixty cents; Bitcoin is a dollar; other
// named chains run twenty cents to a dollar; anything unnamed defaults
// to sixty cents. A protocol farms on its cheapest chain.
export const FEE_TABLE: Record<string, number> = {
  Ethereum: 3.0, Solana: 0.25, Bitcoin: 1.0,
  Arbitrum: 0.45, Base: 0.4, Optimism: 0.45, Linea: 0.5, Scroll: 0.5,
  'zkSync Era': 0.5, Blast: 0.5, Mantle: 0.45, Mode: 0.5, Unichain: 0.45,
  Ink: 0.5, 'Polygon zkEVM': 0.5, Fraxtal: 0.5, Katana: 0.5, XLayer: 0.45,
  'X Layer': 0.45, Soneium: 0.5, Taiko: 0.5, Zircuit: 0.5, Lisk: 0.45,
  Binance: 0.3, Polygon: 0.35, Avalanche: 0.6, Tron: 0.5, Sui: 0.3,
  Aptos: 0.3, Near: 0.25, Fantom: 0.3, Celo: 0.25, xDai: 0.2, Sei: 0.3,
  Sonic: 0.3, Berachain: 0.5, 'Hyperliquid L1': 0.4, Monad: 0.5,
  Plasma: 0.5, TON: 0.3, Starknet: 0.5, Cardano: 0.5, Polkadot: 0.5,
  Algorand: 0.25, Stellar: 0.2, Ripple: 0.25, Doge: 0.3, Litecoin: 0.3,
  Kava: 0.3, Cronos: 0.3, Moonbeam: 0.3, Hedera: 0.3, CORE: 0.35,
  BOB: 0.45, RSK: 0.6, Klaytn: 0.3, 'Robinhood Chain': 0.45, Arc: 0.5,
  PlumeMainnet: 0.5, 'Plume Mainnet': 0.5, Hemi: 0.5,
};
export const DEFAULT_FEE = 0.6;

export function cheapestChain(chains: string[]): { chain: string; fee: number } {
  let best = { chain: chains[0] ?? 'Ethereum', fee: Infinity };
  for (const c of chains) {
    const fee = FEE_TABLE[c] ?? DEFAULT_FEE;
    if (fee < best.fee || (fee === best.fee && c < best.chain)) {
      best = { chain: c, fee };
    }
  }
  return best;
}

export interface FarmParams { cap: number; dropShare: number; weeks: number }

export const FARM_DEFAULTS: FarmParams = { cap: 10000, dropShare: 0.075, weeks: 12 };
export const EXIT_SHARE = 0.0002; // at most 0.02% of TVL, so exits stay possible
export const CARRY_RATE = 0.04; // T-bill carry hurdle, per year

export interface Econ {
  atRisk: number; drop: number; fees: number; tx: number;
  minutes: number; carry: number; netFees: number;
  netAfterCarry: number; netPerHour: number;
  verdict: 'farm-now' | 'marginal' | 'skip';
  failed: { hurdle: string; shortfall: string }[];
}

export function farmEcon(
  implied: number, tvl: number, fee: number, odds: number,
  ageReported: boolean, params: FarmParams,
): Econ {
  const atRisk = Math.min(params.cap, EXIT_SHARE * tvl);
  const tx = params.weeks + 6;
  const fees = tx * fee;
  const minutes = 45 + 10 * params.weeks;
  const drop = implied * params.dropShare * (atRisk / (tvl + atRisk));
  const carry = atRisk * CARRY_RATE * (params.weeks / 52);
  const netFees = drop - fees;
  const netAfterCarry = netFees - carry;
  const netPerHour = netFees / (minutes / 60);
  const failed: Econ['failed'] = [];
  if (netPerHour < 25) {
    failed.push({ hurdle: 'net per hour under $25',
      shortfall: `$${(25 - netPerHour).toFixed(2)} per hour short` });
  }
  if (netAfterCarry <= 0) {
    failed.push({ hurdle: 'net after carry not positive',
      shortfall: `$${Math.abs(netAfterCarry).toFixed(2)} short after the carry hurdle` });
  }
  if (odds < 0.5) {
    failed.push({ hurdle: 'own-token odds under one half',
      shortfall: `${((0.5 - odds) * 100).toFixed(1)} points short of 50%` });
  }
  if (!ageReported) {
    failed.push({ hurdle: 'listing age unreported',
      shortfall: 'no listing date in the snapshot' });
  }
  const verdict: Econ['verdict'] = netFees <= 0 ? 'skip'
    : failed.length === 0 ? 'farm-now' : 'marginal';
  return { atRisk, drop, fees, tx, minutes, carry, netFees, netAfterCarry,
    netPerHour, verdict, failed };
}

export function exitTrigger(tvl: number, change7d: number | null): number {
  const swing = change7d === null ? 0 : Math.abs(change7d) / 100;
  const dropShare = Math.max(0.1, Math.min(0.3, 1.5 * swing));
  return tvl * (1 - dropShare);
}

// ------------------------------------------------------------- formatting

export function group(n: number): string {
  const neg = n < 0;
  const s = String(Math.round(Math.abs(n)));
  let out = '';
  for (let i = 0; i < s.length; i++) {
    if (i > 0 && (s.length - i) % 3 === 0) out += ',';
    out += s[i];
  }
  return (neg ? '-' : '') + out;
}

export const fmtMoney = (v: number): string => {
  if (v >= 1e9) return '$' + (v / 1e9).toFixed(2) + 'b';
  if (v >= 1e6) return '$' + (v / 1e6).toFixed(1) + 'm';
  if (v >= 1000) return '$' + group(v);
  if (v >= 0) return '$' + v.toFixed(2);
  return '-$' + Math.abs(v).toFixed(2);
};

export const fmtFee = (v: number): string => '$' + v.toFixed(2);
export const fmtPct = (v: number, dp = 0): string =>
  (v * 100).toFixed(dp) + '%';

// -------------------------------------------------------------- farm plan

const CORE_ACTION: Record<string, string> = {
  'Risk Curators': 'Deposit into the flagship curated vault after naming its curator and reading its underlying markets; vault risk stacks on market risk, so the plan size is the cap.',
  Lending: 'Supply the main lending market and optionally borrow a small amount against it, keeping a liquidation buffer of at least 40% above the liquidation threshold.',
  'Uncollateralized Lending': 'Supply the main lending pool after reading its underwriting and default terms; keep the position small enough to exit in one transaction.',
  Dexs: 'Provide liquidity to the deepest pool only after checking impermanent loss against simply holding both assets through a 30% price swing.',
  RWA: 'Verify the issuer, its attestations and your eligibility first; deposit only if the underlying asset and redemption terms are documented.',
  Yield: 'Deposit into the flagship strategy vault after reading its underlying positions and withdrawal terms.',
  'Yield Aggregator': 'Deposit into the flagship strategy vault after reading its underlying positions and withdrawal terms.',
  CDP: 'Mint a small amount of the stablecoin against collateral with a wide liquidation buffer, at most 30% loan-to-value.',
  'CDP Manager': 'Open a small managed debt position against collateral with a wide liquidation buffer, at most 30% loan-to-value.',
  'Basis Trading': 'Open a delta-neutral basis position sized to the at-risk amount, with spot and perpetual legs matched and funding checked weekly.',
  Derivatives: 'Trade small perpetual volume on the main market while watching funding rates; keep margin isolated and leverage at or below 2x.',
  'Interest Rate Derivatives': 'Take a small fixed-rate position on the main market after reading how rates settle; keep margin isolated.',
  Chain: 'Bridge a small amount onto the chain and use two native applications, keeping the bridge receipt and transaction hashes.',
  'Cross Chain Bridge': 'Bridge a small amount across and back after checking the bridge security model and withdrawal delay.',
  'Onchain Capital Allocator': 'Deposit into the flagship allocator vault after reading where it allocates and how withdrawals queue.',
  'Dual-Token Stablecoin': 'Hold and use the stablecoin in its main venue, checking the peg and reserve disclosures before sizing up.',
  'Stablecoin Issuer': 'Hold and use the stablecoin in its main venue, checking the peg and reserve disclosures before sizing up.',
  'Stablecoin Wrapper': 'Wrap a small amount through the flagship wrapper and use the wrapped asset in its main venue, checking the peg first.',
  'Algo-Stables': 'Hold a small amount of the stablecoin in its main venue only after reading the peg mechanism and its failure history.',
  'Governance Incentives': 'Take part in governance votes and incentive programmes from the same wallet, keeping each action documented.',
  Payments: 'Make small real payments through the network to genuine recipients, keeping amounts modest and receipts saved.',
  Insurance: 'Provide cover within the stated limits only after reading what events pay out and what is excluded.',
  'Collateral Markets': 'Post collateral within the stated limits only after reading liquidation terms and what the collateral backs.',
  'Liquidity Manager': 'Deposit into the flagship managed liquidity vault after checking its range strategy and fee split.',
  'Staking Pool': 'Stake through the flagship pool after reading its lock-up and slashing terms.',
  Restaking: 'Restake a small amount through the flagship operator after reading slashing conditions and withdrawal queues.',
  'Leveraged Farming': 'Open a small leveraged farm position at modest leverage after stress-testing a 30% price fall against liquidation.',
  Farm: 'Deposit into the flagship farm after reading its reward schedule and withdrawal terms.',
  Indexes: 'Buy a small amount of the flagship index token after reading its constituents and rebalancing rules.',
  'Prediction Market': 'Take small positions on liquid markets you can price yourself; never chase thin books.',
  'Anchor BTC': 'Deposit a small amount of bitcoin collateral through the flagship route after reading custody and redemption terms.',
  'Decentralized BTC': 'Mint or hold a small amount of the bitcoin asset after reading its collateral and redemption terms.',
  CeDeFi: 'Use the flagship custodial product only after reading who holds the assets and how withdrawals work.',
  'Crypto Card Issuer': 'Use the card for small real purchases after reading its fees and custody terms.',
  'OTC Marketplace': 'Make one small trade through the flagship desk flow after reading settlement and counterparty terms.',
};

const RISK_WATCH: Record<string, string> = {
  Lending: 'oracle failures or liquidation cascades',
  'Uncollateralized Lending': 'borrower defaults in the pool',
  Dexs: 'pool imbalance and impermanent loss',
  'Risk Curators': 'curator failure or trouble in an underlying market',
  RWA: 'issuer or attestation failure',
  CDP: 'collateral depeg or liquidation pressure',
  'CDP Manager': 'collateral depeg or liquidation pressure',
  Derivatives: 'funding spikes and liquidation risk',
  'Interest Rate Derivatives': 'rate spikes and settlement changes',
  'Basis Trading': 'basis blowouts or funding flips',
  Chain: 'bridge or sequencer failure',
  'Cross Chain Bridge': 'bridge exploits or withdrawal delays',
  Yield: 'strategy or underlying-position failure',
  'Yield Aggregator': 'strategy or underlying-position failure',
  'Onchain Capital Allocator': 'allocator misallocation or withdrawal queues',
  Insurance: 'claims events draining the cover pool',
  'Collateral Markets': 'collateral depeg or liquidation pressure',
  'Leveraged Farming': 'liquidation after a sharp price fall',
};

export interface StepInputs {
  name: string; slug: string; category: string; tvl: number;
  chain: string; fee: number; atRisk: number; cap: number;
  weeks: number; exitAt: number;
}

// Eight steps. Setup and exit (steps 1, 2, 3, 4, 8) sum to 45 hands-on
// minutes; the weekly steps share one 10-minute sitting a week, with
// the risk check and points check inside it. Transactions: 1 + 2 +
// weeks + 1 + 1 + 1, which is 18 at the default twelve weeks.
export function farmSteps(s: StepInputs): string[] {
  const core = CORE_ACTION[s.category] ??
    `Deposit into the flagship product of this ${s.category} protocol after reading its documentation and withdrawal terms.`;
  const risk = RISK_WATCH[s.category] ??
    'contract, oracle or liquidity failure';
  const weeklyTopUp = Math.max(1, Math.round(s.atRisk / 20));
  // Step strings carry the action, its cost, hands-on minutes and
  // transaction count, but never a timing prefix: the dashboard's WHEN
  // column already states the timing from the step position and the
  // plan horizon, so repeating it here would print every timing twice.
  return [
    `Set up a fresh wallet on ${s.chain} for ${s.name} and store the seed phrase offline on paper; never type it into a website. Cost $0.00 in fees. Hands-on 10 minutes · 0 transactions.`,
    `Open the DefiLlama page for slug ${s.slug}, confirm TVL near ${fmtMoney(s.tvl)} and follow only the official app link listed there; sign nothing sent by message or social post. Cost $0.00. Hands-on 5 minutes · 0 transactions.`,
    `Fund the wallet with ${fmtMoney(s.atRisk)} plus a $5 gas buffer on ${s.chain}; keep the rest in cold storage. Cost ${fmtFee(s.fee)} for the funding transfer. Hands-on 5 minutes · 1 transaction.`,
    `${core} Size it at ${fmtMoney(s.atRisk)}, the exitable cap of 0.02% of TVL under the ${fmtMoney(s.cap)} plan cap. Cost ${fmtFee(2 * s.fee)} for approve plus deposit. Hands-on 15 minutes · 2 transactions.`,
    `Repeat one qualifying action each week from the same wallet, a small top-up or rebalance of about ${fmtMoney(weeklyTopUp)}, keeping activity steady rather than bursty. Cost ${fmtFee(s.weeks * s.fee)} across the plan. Hands-on 10 minutes per week (${10 * s.weeks} minutes total) · ${s.weeks} transactions.`,
    `In the same weekly sitting, run the risk check: watch for ${risk} and stop adding if TVL falls below ${fmtMoney(s.exitAt)}, the exit trigger. Cost ${fmtFee(s.fee)} for one mid-plan test withdrawal. Hands-on included in step 5 · 1 transaction across the plan.`,
    `In the same weekly sitting, check the protocol's own points or rewards page and claim only through links the protocol itself publishes; ignore claim links sent by strangers. Cost ${fmtFee(s.fee)} for a single claim. Hands-on included in step 5 · 1 transaction across the plan.`,
    `Log the wallet, dates, amounts and transaction hashes, then unwind in reverse order back to cold storage and revoke token approvals. Cost ${fmtFee(s.fee)}. Hands-on 10 minutes · 1 transaction.`,
  ];
}

// --------------------------------------------------------------- assembly

export interface BoardRow {
  slug: string; name: string; rank: number;
  implied: number; valueIfLaunches: number; odds: number;
  tvl: number; change7d: number | null;
  ageDays: number | null; ageYears: number; ageReported: boolean;
  category: string; chains: string[]; chain: string; fee: number;
  badge: 'watchlist' | 'off-list' | 'early';
  parentedToken: boolean; parentedTokenless: boolean;
  sizeCurveValue: number; catMultiplier: number; catEffectLog: number;
  extraTermsLog: number;
  bandInner: [number, number]; bandOuter: [number, number];
  rankLo: number; rankHi: number; impP25: number; impP75: number;
  cohortBand: string; cohortN: number; cohortRate: number;
  exitAt: number;
  steps: string[];
}

export interface Built {
  rows: BoardRow[];
  comps: Comp[];
  peers: Peer[];
  valueSpec: ValueSpec;
  valueTable: TermRow[];
  valueKSweep: KSweepRow[];
  valueFit: ValueFit;
  oddsSpec: OddsSpec;
  oddsTable: OddsTermRow[];
  oddsCatSweep: CatPenaltyRow[];
  oddsFit: OddsFit;
  bands: { inner: [number, number]; outer: [number, number] };
  bandCoverage: {
    innerStated: number; innerMeasured: number;
    outerStated: number; outerMeasured: number;
    within3x: number; testN: number;
  };
  looPred: Map<string, number>;
  calibration: { decile: number; n: number; meanPred: number; rate: number }[];
  cohorts: { band: string; n: number; rate: number }[];
  parentedRates: { group: string; n: number; own: number; rate: number }[];
  counts: {
    total: number; tokenRecorded: number; tokenless: number;
    candidates: number; setAside: number; watchlist: number;
    offList: number; early: number; peers: number; ownPositives: number;
    peerTokenRecorded: number; inheritedPeers: number;
    inheritedAll: number; comps: number;
  };
  medianAgeYears: number;
  fams: Families;
  candidates: Proto[];
  setAsides: { p: Proto; reason: string }[];
  inherited: { p: Proto; flagship: Proto }[];
  tokenNoCap: { p: Proto; reason: string }[];
  flatMultiple: number;
  wfOdds: { brier: number; auc: number };
  valueCoefSe: Map<string, number>;
  oddsCoefSe: Map<string, number>;
  slopeSe: number;
}

export function ageBand(ageYears: number): string {
  if (ageYears < 1) return 'under 1 year';
  if (ageYears < 2) return '1 to 2 years';
  if (ageYears < 3) return '2 to 3 years';
  return 'over 3 years';
}

export function buildAll(snap: Snapshot): Built {
  const protos = snap.protocols;
  const watch = new Set(snap.watchlist);
  const fams = buildFamilies(protos);

  const tokenRec = protos.filter(recordsToken);
  const tokenless = protos.filter((p) => !recordsToken(p));
  const candidates = tokenless.filter(isCandidate);
  const setAsides = tokenless.filter((p) => !isCandidate(p))
    .map((p) => ({ p, reason: setAsideReason(p) }));
  const inherited = protos
    .filter((p) => recordsToken(p) && !recordsOwnToken(p, fams))
    .map((p) => ({ p, flagship: fams.flagship.get(familyKey(p.slug)) as Proto }));

  // Peers: listed protocols that are candidates or record a token.
  const peerProtos = protos.filter((p) =>
    p.listed_at !== null && (isCandidate(p) || recordsToken(p)));
  const peerAges = peerProtos.map((p) =>
    (ageDays(p, snap.as_of) as number) / 365.25);
  const medianAgeYears = median(peerAges);

  const peers: Peer[] = peerProtos.map((p) => {
    const par = parentedFlags(p, fams);
    return {
      p, y: recordsOwnToken(p, fams) ? 1 : 0,
      age: (ageDays(p, snap.as_of) as number) / 365.25,
      size: sizeX(p.tvl_usd), growth: growthX(p.change_7d),
      pt: par.tokenFlag ? 1 : 0, ptl: par.tokenlessFlag ? 1 : 0,
      chains: chainsX(p.chains.length), placebo: placeboX(p.name),
      cat: p.category ?? 'Uncategorised', listed: p.listed_at,
    };
  });

  // Comparables: own-token, priced, outside the excluded categories.
  const compProtos = protos.filter((p) =>
    recordsOwnToken(p, fams) && p.mcap_usd !== null && p.mcap_usd > 0 &&
    !(p.category !== null && EXCLUDED_CATS.has(p.category)));
  const compAgeKnown = compProtos
    .map((p) => ageDays(p, snap.as_of))
    .filter((d): d is number => d !== null)
    .map((d) => d / 365.25);
  const compMedianAge = compAgeKnown.length ? median(compAgeKnown) : medianAgeYears;
  const comps: Comp[] = compProtos.map((p) => {
    const d = ageDays(p, snap.as_of);
    return {
      p, y: Math.log10(p.mcap_usd as number),
      size: sizeX(p.tvl_usd), growth: growthX(p.change_7d),
      age: d === null ? compMedianAge : d / 365.25,
      ageKnown: d !== null,
      chains: chainsX(p.chains.length), placebo: placeboX(p.name),
      cat: p.category ?? 'Uncategorised', listed: p.listed_at,
    };
  });

  const tokenNoCap = tokenRec
    .filter((p) => !compProtos.includes(p))
    .map((p) => {
      let reason = 'no usable market cap recorded';
      if (!recordsOwnToken(p, fams)) reason = 'inherited flagship token record';
      else if (p.category !== null && EXCLUDED_CATS.has(p.category)) {
        reason = 'priced in another regime (excluded category)';
      } else if (p.mcap_usd !== null && p.mcap_usd > 0) {
        reason = 'not a comparable';
      }
      return { p, reason };
    });

  // Value model selection, final fit, bands, coverage.
  const valueSel = selectValueTerms(comps);
  const valueSpec = valueSel.spec;
  const valueFit = fitValue(comps, valueSpec);
  const looResid = looResiduals(comps, valueSpec);
  const looPred = new Map<string, number>();
  comps.forEach((c, i) => {
    looPred.set(c.p.slug, Math.pow(10, c.y - looResid[i]));
  });
  const bands = {
    inner: [quantile(looResid, 0.25), quantile(looResid, 0.75)] as [number, number],
    outer: [quantile(looResid, 0.1), quantile(looResid, 0.9)] as [number, number],
  };
  const wf = wfSplit(comps);
  let bandCoverage = { innerStated: 0.5, innerMeasured: NaN,
    outerStated: 0.8, outerMeasured: NaN, within3x: NaN, testN: 0 };
  if (wf) {
    const trainResid = looResiduals(wf.train, valueSpec);
    const iLo = quantile(trainResid, 0.25), iHi = quantile(trainResid, 0.75);
    const oLo = quantile(trainResid, 0.1), oHi = quantile(trainResid, 0.9);
    const fit = fitValue(wf.train, valueSpec);
    let inI = 0, inO = 0, in3 = 0;
    for (const c of wf.test) {
      const r = c.y - predictValueLog(fit, c);
      if (r >= iLo && r <= iHi) inI++;
      if (r >= oLo && r <= oHi) inO++;
      if (Math.abs(r) <= Math.log10(3)) in3++;
    }
    bandCoverage = { innerStated: 0.5, innerMeasured: inI / wf.test.length,
      outerStated: 0.8, outerMeasured: inO / wf.test.length,
      within3x: in3 / wf.test.length, testN: wf.test.length };
  }

  // Odds model selection and final fit.
  const oddsSel = selectOddsTerms(peers);
  const oddsSpec = oddsSel.spec;
  const oddsFit = fitOdds(peers, oddsSpec);
  const finalOddsScores = scoreOdds(peers, oddsSpec);

  // Walk-forward calibration by predicted decile.
  const calibration: Built['calibration'] = [];
  const wfP = wfSplit(peers);
  if (wfP) {
    const fit = fitOdds(wfP.train, oddsSpec);
    const scored = wfP.test
      .map((p) => ({ prob: predictOdds(fit, p), y: p.y }))
      .sort((a, b) => a.prob - b.prob);
    const per = Math.floor(scored.length / 10);
    for (let d = 0; d < 10; d++) {
      const slice = d === 9 ? scored.slice(d * per) : scored.slice(d * per, (d + 1) * per);
      if (slice.length === 0) continue;
      calibration.push({ decile: d + 1, n: slice.length,
        meanPred: mean(slice.map((s) => s.prob)),
        rate: mean(slice.map((s) => s.y)) });
    }
  }

  // Age-band cohorts and parented peer evidence.
  const cohortBands = ['under 1 year', '1 to 2 years', '2 to 3 years', 'over 3 years'];
  const cohorts = cohortBands.map((band) => {
    const inBand = peers.filter((p) => ageBand(p.age) === band);
    return { band, n: inBand.length,
      rate: inBand.length ? mean(inBand.map((p) => p.y)) : NaN };
  });
  const parentedRates = [
    { group: 'Brand-family children, token flagship',
      sel: peers.filter((p) => p.pt === 1) },
    { group: 'Brand-family children, tokenless flagship',
      sel: peers.filter((p) => p.ptl === 1) },
    { group: 'Solo protocols (no brand family)',
      sel: peers.filter((p) => (fams.members.get(familyKey(p.p.slug)) as Proto[]).length === 1) },
    { group: 'Brand flagships',
      sel: peers.filter((p) => (fams.members.get(familyKey(p.p.slug)) as Proto[]).length >= 2 && !isChild(p.p, fams)) },
  ].map(({ group, sel }) => ({
    group, n: sel.length, own: sel.reduce((a, p) => a + p.y, 0),
    rate: sel.length ? mean(sel.map((p) => p.y)) : NaN,
  }));

  // Candidate rows.
  const rows: BoardRow[] = candidates.map((p) => {
    const d = ageDays(p, snap.as_of);
    const ageYears = d === null ? medianAgeYears : d / 365.25;
    const cat = p.category ?? 'Uncategorised';
    const feats = {
      size: sizeX(p.tvl_usd), growth: growthX(p.change_7d),
      age: ageYears, chains: chainsX(p.chains.length),
      placebo: placeboX(p.name), cat,
    };
    const valueLog = predictValueLog(valueFit, feats);
    const valueIfLaunches = Math.pow(10, valueLog);
    const sizeCurveValue = Math.pow(10, valueFit.beta[0] + valueFit.beta[1] * feats.size);
    const catEffectLog = valueSpec.category ? (valueFit.catEff.get(cat) ?? 0) : 0;
    let extraTermsLog = 0;
    valueSpec.terms.forEach((t, i) => { extraTermsLog += valueFit.beta[2 + i] * feats[t]; });

    let par = parentedFlags(p, fams);
    const badge: BoardRow['badge'] = watch.has(p.slug) ? 'watchlist'
      : p.tvl_usd >= snap.floor_usd ? 'off-list' : 'early';
    // An off-list candidate carries a house-named parent with no parent
    // token recorded, so it counts as parented with a tokenless flagship
    // unless it is itself a child of a token flagship.
    if (badge === 'off-list' && !par.tokenFlag) {
      par = { tokenFlag: false, tokenlessFlag: true };
    }
    const odds = predictOdds(oddsFit, {
      age: ageYears, size: feats.size, growth: feats.growth,
      pt: par.tokenFlag ? 1 : 0, ptl: par.tokenlessFlag ? 1 : 0,
      chains: feats.chains, placebo: feats.placebo, cat,
    });
    const impliedRaw = valueIfLaunches * odds;
    const { chain, fee } = cheapestChain(p.chains);
    const band = ageBand(ageYears);
    const cohort = cohorts.find((c) => c.band === band) as
      { band: string; n: number; rate: number };
    const exitAt = exitTrigger(p.tvl_usd, p.change_7d);
    const atRisk = Math.min(FARM_DEFAULTS.cap, EXIT_SHARE * p.tvl_usd);
    return {
      slug: p.slug, name: p.name, rank: 0,
      implied: impliedRaw, valueIfLaunches, odds,
      tvl: p.tvl_usd, change7d: p.change_7d,
      ageDays: d, ageYears, ageReported: d !== null,
      category: cat, chains: p.chains, chain, fee,
      badge, parentedToken: par.tokenFlag, parentedTokenless: par.tokenlessFlag,
      sizeCurveValue, catMultiplier: Math.pow(10, catEffectLog),
      catEffectLog, extraTermsLog,
      bandInner: [valueIfLaunches * Math.pow(10, bands.inner[0]) * odds,
        valueIfLaunches * Math.pow(10, bands.inner[1]) * odds],
      bandOuter: [valueIfLaunches * Math.pow(10, bands.outer[0]) * odds,
        valueIfLaunches * Math.pow(10, bands.outer[1]) * odds],
      rankLo: 0, rankHi: 0, impP25: 0, impP75: 0,
      cohortBand: band, cohortN: cohort.n, cohortRate: cohort.rate,
      exitAt,
      steps: farmSteps({
        name: p.name, slug: p.slug, category: cat, tvl: p.tvl_usd,
        chain, fee, atRisk, cap: FARM_DEFAULTS.cap,
        weeks: FARM_DEFAULTS.weeks, exitAt,
      }),
    };
  });

  rows.sort((a, b) => b.implied - a.implied ||
    (a.slug < b.slug ? -1 : 1));
  rows.forEach((r, i) => {
    r.rank = i + 1;
    r.implied = Math.max(1, Math.round(r.implied));
    r.rankLo = r.rank; r.rankHi = r.rank;
    r.impP25 = r.bandInner[0]; r.impP75 = r.bandInner[1];
  });
  // Rounding is monotone, but enforce the gate shape explicitly.
  for (let i = 1; i < rows.length; i++) {
    if (rows[i].implied > rows[i - 1].implied) {
      rows[i].implied = rows[i - 1].implied;
    }
  }

  const flatMultiple = median(
    comps.map((c) => (c.p.mcap_usd as number) / c.p.tvl_usd));

  return {
    rows, comps, peers, valueSpec, valueTable: valueSel.table,
    valueKSweep: valueSel.kSweep, valueFit,
    oddsSpec, oddsTable: oddsSel.table, oddsCatSweep: oddsSel.catSweep,
    oddsFit, bands, bandCoverage,
    looPred, calibration, cohorts, parentedRates,
    counts: {
      total: protos.length,
      tokenRecorded: tokenRec.length,
      tokenless: tokenless.length,
      candidates: candidates.length,
      setAside: setAsides.length,
      watchlist: candidates.filter((p) => watch.has(p.slug)).length,
      offList: rows.filter((r) => r.badge === 'off-list').length,
      early: rows.filter((r) => r.badge === 'early').length,
      peers: peers.length,
      ownPositives: peers.reduce((a, p) => a + p.y, 0),
      peerTokenRecorded: peers.filter((p) => recordsToken(p.p)).length,
      inheritedPeers: peers.filter((p) => recordsToken(p.p) && p.y === 0).length,
      inheritedAll: inherited.length,
      comps: comps.length,
    },
    medianAgeYears, fams, candidates, setAsides, inherited, tokenNoCap,
    flatMultiple,
    wfOdds: { brier: finalOddsScores.wfBrier, auc: finalOddsScores.wfAuc },
    valueCoefSe: new Map(), oddsCoefSe: new Map(), slopeSe: NaN,
  };
}

// -------------------------------------------------------------- bootstrap

// 200 seeded refits of both models together. Comparables and peers are
// resampled with replacement; the odds refit warm-starts from the full
// fit and runs eight Newton iterations, with standardization held at the
// full-peer values. Each refit recomputes every candidate's implied
// value and rank, giving rank ranges, implied percentiles and
// coefficient standard errors.
export function bootstrap(built: Built, reps = 200): void {
  const rand = rng(20261114);
  const { comps, peers, rows, valueSpec, oddsSpec, oddsFit } = built;
  const rankSamples = new Map<string, number[]>();
  const impSamples = new Map<string, number[]>();
  for (const r of rows) { rankSamples.set(r.slug, []); impSamples.set(r.slug, []); }
  const valueBetaSamples: number[][] = [];
  const oddsBetaSamples: number[][] = [];
  const fixed = { center: oddsFit.center, scale: oddsFit.scale, cats: oddsFit.cats };
  for (let rep = 0; rep < reps; rep++) {
    const compSample = comps.map(() => comps[Math.floor(rand() * comps.length)]);
    const peerSample = peers.map(() => peers[Math.floor(rand() * peers.length)]);
    const vFit = fitValue(compSample, valueSpec);
    const oFit = fitOdds(peerSample, oddsSpec, 8, oddsFit.beta, fixed);
    valueBetaSamples.push([...vFit.beta]);
    oddsBetaSamples.push([...oFit.beta]);
    const scored = rows.map((r) => {
      const feats = {
        size: sizeX(r.tvl), growth: growthX(r.change7d), age: r.ageYears,
        chains: chainsX(r.chains.length), placebo: placeboX(r.name),
        cat: r.category,
      };
      const value = Math.pow(10, predictValueLog(vFit, feats));
      const odds = predictOdds(oFit, {
        age: r.ageYears, size: feats.size, growth: feats.growth,
        pt: r.parentedToken ? 1 : 0, ptl: r.parentedTokenless ? 1 : 0,
        chains: feats.chains, placebo: feats.placebo, cat: r.category,
      });
      return { slug: r.slug, implied: value * odds };
    });
    scored.sort((a, b) => b.implied - a.implied ||
      (a.slug < b.slug ? -1 : 1));
    scored.forEach((s, i) => {
      (rankSamples.get(s.slug) as number[]).push(i + 1);
      (impSamples.get(s.slug) as number[]).push(s.implied);
    });
  }
  for (const r of rows) {
    const rs = rankSamples.get(r.slug) as number[];
    const is = impSamples.get(r.slug) as number[];
    r.rankLo = Math.max(1, Math.round(quantile(rs, 0.05)));
    r.rankHi = Math.min(rows.length, Math.round(quantile(rs, 0.95)));
    r.impP25 = quantile(is, 0.25);
    r.impP75 = quantile(is, 0.75);
  }
  const vNames = ['intercept', 'size slope', ...valueSpec.terms];
  vNames.forEach((name, j) => {
    built.valueCoefSe.set(name,
      sampleStd(valueBetaSamples.map((b) => b[j])));
  });
  built.slopeSe = built.valueCoefSe.get('size slope') ?? NaN;
  const oNames = oddsCoefNames(oddsSpec, oddsFit.cats);
  oNames.forEach((name, j) => {
    built.oddsCoefSe.set(name,
      sampleStd(oddsBetaSamples.map((b) => b[j])));
  });
}

export function oddsCoefNames(spec: OddsSpec, cats: string[]): string[] {
  const names = ['intercept'];
  const has = (t: OddsTerm): boolean => spec.terms.includes(t);
  for (const t of NUMERIC_TERMS) if (has(t as OddsTerm)) names.push(t);
  if (has('pt')) names.push('parented, token flagship');
  if (has('ptl')) names.push('parented, tokenless flagship');
  if (has('category')) for (const c of cats) names.push('category: ' + c);
  return names;
}

// Nearest priced peers: same-category comparables first by distance in
// log TVL, then the rest by distance; five in total.
export function nearestPeers(
  built: Built, row: BoardRow,
): { comp: Comp; looPred: number; miss: number; direction: string }[] {
  const size = sizeX(row.tvl);
  const scored = built.comps.map((c) => ({
    comp: c, same: c.cat === row.category,
    dist: Math.abs(c.size - size),
  }));
  scored.sort((a, b) => (a.same === b.same
    ? a.dist - b.dist || (a.comp.p.slug < b.comp.p.slug ? -1 : 1)
    : a.same ? -1 : 1));
  return scored.slice(0, 5).map(({ comp }) => {
    const pred = built.looPred.get(comp.p.slug) as number;
    const actual = comp.p.mcap_usd as number;
    return {
      comp, looPred: pred,
      miss: Math.max(pred, actual) / Math.min(pred, actual),
      direction: pred > actual ? 'over' : 'under',
    };
  });
}

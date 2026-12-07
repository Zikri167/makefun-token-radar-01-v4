// Token Radar v4 dashboard.
//
// The first part of this file is the model, mirrored from the program
// that wrote the board: the same size-curve value fit, the same ridge
// logistic own-token odds fit, the same farm economics and the same
// farm-step text. On load the page refits both models from the embedded
// comparable and peer tuples, recomputes every candidate row, and
// checks its checksum against the program's. Moving a slider reprices
// every farm verdict from the recomputed rows. Nothing here reaches
// the network; the data script beside this file carries every number.

'use strict';

// ------------------------------------------------------------- small math

function median(xs) {
  const s = [...xs].sort((a, b) => a - b);
  const m = s.length >> 1;
  return s.length % 2 === 1 ? s[m] : (s[m - 1] + s[m]) / 2;
}
function quantile(xs, q) {
  const s = [...xs].sort((a, b) => a - b);
  if (s.length === 1) return s[0];
  const pos = (s.length - 1) * q;
  const lo = Math.floor(pos);
  return s[lo] + (pos - lo) * (s[Math.min(lo + 1, s.length - 1)] - s[lo]);
}
const mean = (xs) => xs.reduce((a, b) => a + b, 0) / xs.length;
function popStd(xs) {
  const m = mean(xs);
  return Math.sqrt(xs.reduce((a, b) => a + (b - m) * (b - m), 0) / xs.length);
}
function solveLinear(A, b) {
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
function ols(X, y) {
  const p = X[0].length;
  const A = Array.from({ length: p }, () => new Array(p).fill(0));
  const b = new Array(p).fill(0);
  for (let i = 0; i < X.length; i++) {
    for (let j = 0; j < p; j++) {
      b[j] += X[i][j] * y[i];
      for (let k = 0; k < p; k++) A[j][k] += X[i][j] * X[i][k];
    }
  }
  return solveLinear(A, b);
}
const sigmoid = (z) => z >= 0 ? 1 / (1 + Math.exp(-z))
  : Math.exp(z) / (1 + Math.exp(z));
function fitLogistic(X, y, pen, iters) {
  const p = X[0].length;
  const base = Math.min(0.999, Math.max(0.001, mean(y)));
  const beta = new Array(p).fill(0);
  beta[0] = Math.log(base / (1 - base));
  for (let it = 0; it < iters; it++) {
    const g = new Array(p).fill(0);
    const H = Array.from({ length: p }, () => new Array(p).fill(0));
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
function boardChecksum(rows) {
  let h = 0x811c9dc5;
  const s = rows.map((r) => `${r.slug}|${r.rank}|${r.implied};`).join('');
  for (let i = 0; i < s.length; i++) {
    h ^= s.charCodeAt(i);
    h = Math.imul(h, 0x01000193);
  }
  return (h >>> 0).toString(16).padStart(8, '0');
}

// --------------------------------------------------------------- features

const sizeX = (tvl) => Math.log10(tvl / 1e8);
const growthX = (chg) => Math.tanh((chg === null ? 0 : chg) / 25);
const chainsX = (n) => Math.log(Math.max(1, n));
const placeboX = (name) => name.length % 7;

// ------------------------------------------------------------ value model

function compRow(c, spec) {
  const row = [1, c.size];
  for (const t of spec.terms) row.push(c[t]);
  return row;
}
function fitValue(comps, spec) {
  const beta = ols(comps.map((c) => compRow(c, spec)), comps.map((c) => c.y));
  const catEff = new Map();
  if (spec.category) {
    const resid = new Map();
    for (const c of comps) {
      const row = compRow(c, spec);
      const pred = row.reduce((a, v, j) => a + v * beta[j], 0);
      const arr = resid.get(c.cat);
      if (arr) arr.push(c.y - pred); else resid.set(c.cat, [c.y - pred]);
    }
    for (const [cat, rs] of resid) {
      // spec.catK is the shrinkage the program chose by its evidence
      // sweep over k = 8, 16, 20, 32; the refit here uses the same k.
      catEff.set(cat, median(rs) * (rs.length / (rs.length + spec.catK)));
    }
  }
  return { spec, beta, catEff };
}
function predictValueLog(fit, f) {
  let v = fit.beta[0] + fit.beta[1] * f.size;
  fit.spec.terms.forEach((t, i) => { v += fit.beta[2 + i] * f[t]; });
  if (fit.spec.category) v += fit.catEff.get(f.cat) ?? 0;
  return v;
}

// ------------------------------------------------------------- odds model

const NUMERIC_TERMS = ['age', 'size', 'growth', 'chains', 'placebo'];
const NUM_PENALTY = 1;
function peerDesign(peers, spec, center, scale, cats) {
  const has = (t) => spec.terms.includes(t);
  const X = peers.map((peer) => {
    const row = [1];
    for (const t of NUMERIC_TERMS) {
      if (has(t)) row.push((peer[t] - center.get(t)) / scale.get(t));
    }
    if (has('pt')) row.push(peer.pt);
    if (has('ptl')) row.push(peer.ptl);
    if (has('category')) for (const c of cats) row.push(peer.cat === c ? 1 : 0);
    return row;
  });
  const pen = [0];
  for (const t of NUMERIC_TERMS) if (has(t)) pen.push(NUM_PENALTY);
  if (has('pt')) pen.push(NUM_PENALTY);
  if (has('ptl')) pen.push(NUM_PENALTY);
  if (has('category')) for (let i = 0; i < cats.length; i++) pen.push(spec.catPenalty);
  return { X, pen };
}
function fitOdds(peers, spec) {
  const center = new Map(), scale = new Map();
  for (const t of NUMERIC_TERMS) {
    const xs = peers.map((p) => p[t]);
    center.set(t, mean(xs));
    scale.set(t, popStd(xs) || 1);
  }
  const cats = [...new Set(peers.map((p) => p.cat))].sort();
  const { X, pen } = peerDesign(peers, spec, center, scale, cats);
  const beta = fitLogistic(X, peers.map((p) => p.y), pen, 40);
  return { spec, beta, cats, center, scale };
}
function predictOdds(fit, f) {
  const { X } = peerDesign([f], fit.spec, fit.center, fit.scale, fit.cats);
  return sigmoid(X[0].reduce((a, v, j) => a + v * fit.beta[j], 0));
}

// ------------------------------------------------------------ farm money

const EXIT_SHARE = 0.0002;
const CARRY_RATE = 0.04;
function farmEcon(implied, tvl, fee, odds, ageReported, params) {
  const atRisk = Math.min(params.cap, EXIT_SHARE * tvl);
  const tx = params.weeks + 6;
  const fees = tx * fee;
  const minutes = 45 + 10 * params.weeks;
  const drop = implied * params.dropShare * (atRisk / (tvl + atRisk));
  const carry = atRisk * CARRY_RATE * (params.weeks / 52);
  const netFees = drop - fees;
  const netAfterCarry = netFees - carry;
  const netPerHour = netFees / (minutes / 60);
  const failed = [];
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
  const verdict = netFees <= 0 ? 'skip'
    : failed.length === 0 ? 'farm-now' : 'marginal';
  return { atRisk, drop, fees, tx, minutes, carry, netFees, netAfterCarry,
    netPerHour, verdict, failed };
}
function exitTrigger(tvl, change7d) {
  const swing = change7d === null ? 0 : Math.abs(change7d) / 100;
  return tvl * (1 - Math.max(0.1, Math.min(0.3, 1.5 * swing)));
}

// ------------------------------------------------------------- formatting

function group(n) {
  const neg = n < 0;
  const s = String(Math.round(Math.abs(n)));
  let out = '';
  for (let i = 0; i < s.length; i++) {
    if (i > 0 && (s.length - i) % 3 === 0) out += ',';
    out += s[i];
  }
  return (neg ? '-' : '') + out;
}
const fmtMoney = (v) => {
  if (v >= 1e9) return '$' + (v / 1e9).toFixed(2) + 'b';
  if (v >= 1e6) return '$' + (v / 1e6).toFixed(1) + 'm';
  if (v >= 1000) return '$' + group(v);
  if (v >= 0) return '$' + v.toFixed(2);
  return '-$' + Math.abs(v).toFixed(2);
};
const fmtFee = (v) => '$' + v.toFixed(2);
const fmtPct = (v, dp = 0) => (v * 100).toFixed(dp) + '%';
const esc = (s) => String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;')
  .replace(/>/g, '&gt;').replace(/"/g, '&quot;');

// -------------------------------------------------------------- farm plan

const CORE_ACTION = {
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
const RISK_WATCH = {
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
// Eight steps; setup and exit sum to 45 minutes, the weekly steps
// share one 10-minute sitting, transactions total weeks + 6.
function farmSteps(s) {
  const core = CORE_ACTION[s.category] ??
    `Deposit into the flagship product of this ${s.category} protocol after reading its documentation and withdrawal terms.`;
  const risk = RISK_WATCH[s.category] ??
    'contract, oracle or liquidity failure';
  const weeklyTopUp = Math.max(1, Math.round(s.atRisk / 20));
  // No timing prefix on any step: the WHEN column beside these strings
  // carries the timing, derived from the step position and horizon.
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

// ---------------------------------------------------------- data and rows

const D = window.RADAR_DATA;
const M = D.meta;

const comps = D.comps.map((t) => ({
  slug: t[0], name: t[1], cat: t[2], tvl: t[3], mcap: t[4],
  y: Math.log10(t[4]), size: sizeX(t[3]), growth: growthX(t[5]),
  age: t[6] >= 0 ? t[6] / 365.25 : M.compMedianAge,
  chains: chainsX(t[7]), placebo: placeboX(t[1]),
  listed: t[8], looPred: t[9],
}));
const peers = D.peers.map((t) => ({
  slug: t[0], cat: t[1], age: t[2] / 365.25, size: sizeX(t[3]),
  growth: growthX(t[4]), pt: t[5], ptl: t[6], chains: chainsX(t[7]),
  placebo: t[8], y: t[9], listed: t[10],
}));

// Refit both models here, in the browser, from the embedded tuples.
const valueFit = fitValue(comps, M.valueSpec);
const oddsFit = fitOdds(peers, M.oddsSpec);

function cheapestChain(chains) {
  let best = { chain: chains[0] ?? 'Ethereum', fee: Infinity };
  for (const c of chains) {
    const fee = M.fees[c] ?? M.defaultFee;
    if (fee < best.fee || (fee === best.fee && c < best.chain)) {
      best = { chain: c, fee };
    }
  }
  return best;
}
function ageBand(ageYears) {
  if (ageYears < 1) return 'under 1 year';
  if (ageYears < 2) return '1 to 2 years';
  if (ageYears < 3) return '2 to 3 years';
  return 'over 3 years';
}

const BADGES = ['watchlist', 'off-list', 'early'];
const rows = D.rows.map((t) => {
  const ageReported = t[5] >= 0;
  const ageYears = ageReported ? t[5] / 365.25 : M.medianAgeYears;
  const feats = {
    size: sizeX(t[3]), growth: growthX(t[4]), age: ageYears,
    chains: chainsX(t[9].length), placebo: placeboX(t[1]), cat: t[2],
  };
  const valueLog = predictValueLog(valueFit, feats);
  const value = Math.pow(10, valueLog);
  const odds = predictOdds(oddsFit, {
    age: ageYears, size: feats.size, growth: feats.growth,
    pt: t[7], ptl: t[8], chains: feats.chains, placebo: feats.placebo,
    cat: t[2],
  });
  const { chain, fee } = cheapestChain(t[9]);
  const cohort = M.cohorts.find((c) => c.band === ageBand(ageYears));
  const catEffLog = M.valueSpec.category
    ? (valueFit.catEff.get(t[2]) ?? 0) : 0;
  let extraLog = 0;
  M.valueSpec.terms.forEach((term, i) => {
    extraLog += valueFit.beta[2 + i] * feats[term];
  });
  return {
    slug: t[0], name: t[1], category: t[2], tvl: t[3], change7d: t[4],
    ageDays: ageReported ? t[5] : null, ageYears, ageReported,
    badge: BADGES[t[6]], pt: t[7] === 1, ptl: t[8] === 1,
    chains: t[9], rankLo: t[10], rankHi: t[11], impP25: t[12],
    impP75: t[13], value, odds, impliedRaw: value * odds, rank: 0,
    implied: 0, chain, fee,
    sizeCurveValue: Math.pow(10, valueFit.beta[0] + valueFit.beta[1] * feats.size),
    catEffLog, catMult: Math.pow(10, catEffLog), extraLog,
    bandInner: [value * Math.pow(10, M.bands.inner[0]) * odds,
      value * Math.pow(10, M.bands.inner[1]) * odds],
    bandOuter: [value * Math.pow(10, M.bands.outer[0]) * odds,
      value * Math.pow(10, M.bands.outer[1]) * odds],
    cohortBand: ageBand(ageYears), cohortN: cohort.n, cohortRate: cohort.rate,
    exitAt: exitTrigger(t[3], t[4]),
  };
});
rows.sort((a, b) => b.impliedRaw - a.impliedRaw ||
  (a.slug < b.slug ? -1 : 1));
rows.forEach((r, i) => {
  r.rank = i + 1;
  r.implied = Math.max(1, Math.round(r.impliedRaw));
});
for (let i = 1; i < rows.length; i++) {
  if (rows[i].implied > rows[i - 1].implied) rows[i].implied = rows[i - 1].implied;
}
const rowBySlug = new Map(rows.map((r) => [r.slug, r]));
const myChecksum = boardChecksum(rows);
const myTotal = rows.reduce((a, r) => a + r.implied, 0);

function nearestPeers(row) {
  const size = sizeX(row.tvl);
  const scored = comps.map((c) => ({
    comp: c, same: c.cat === row.category, dist: Math.abs(c.size - size),
  }));
  scored.sort((a, b) => (a.same === b.same
    ? a.dist - b.dist || (a.comp.slug < b.comp.slug ? -1 : 1)
    : a.same ? -1 : 1));
  return scored.slice(0, 5).map(({ comp }) => ({
    comp, miss: Math.max(comp.looPred, comp.mcap) / Math.min(comp.looPred, comp.mcap),
    direction: comp.looPred > comp.mcap ? 'over' : 'under',
  }));
}

// ------------------------------------------------------------------ state

const state = {
  params: { cap: 10000, dropShare: 0.075, weeks: 12 },
  tier: 'all', search: '', cat: 'all', chain: 'all', sort: 'rank',
  compare: [], ledgerSearch: '',
};
const econOf = (r) => farmEcon(r.implied, r.tvl, r.fee, r.odds,
  r.ageReported, state.params);

function filteredRows() {
  let out = rows.filter((r) => {
    if (state.tier !== 'all' && econOf(r).verdict !== state.tier) return false;
    if (state.cat !== 'all' && r.category !== state.cat) return false;
    if (state.chain !== 'all' && !r.chains.includes(state.chain)) return false;
    if (state.search) {
      const q = state.search.toLowerCase();
      if (!r.name.toLowerCase().includes(q) && !r.slug.includes(q)) return false;
    }
    return true;
  });
  const by = {
    rank: (a, b) => a.rank - b.rank,
    netPerHour: (a, b) => econOf(b).netPerHour - econOf(a).netPerHour || a.rank - b.rank,
    implied: (a, b) => b.implied - a.implied,
    odds: (a, b) => b.odds - a.odds || a.rank - b.rank,
    tvl: (a, b) => b.tvl - a.tvl || a.rank - b.rank,
    value: (a, b) => b.value - a.value || a.rank - b.rank,
  };
  out = [...out].sort(by[state.sort] ?? by.rank);
  return out;
}
function tierCounts() {
  const t = { all: rows.length, 'farm-now': 0, marginal: 0, skip: 0 };
  for (const r of rows) t[econOf(r).verdict]++;
  return t;
}

// -------------------------------------------------------------- fragments

const VERDICT_LABEL = { 'farm-now': 'Farm now', marginal: 'Marginal', skip: 'Skip' };
const VERDICT_CLASS = { 'farm-now': 'v-farm', marginal: 'v-marg', skip: 'v-skip' };

function badges(r) {
  let h = '';
  if (r.badge === 'watchlist') h += '<span class="badge b-watch">watchlist</span> ';
  if (r.badge === 'off-list') h += '<span class="badge b-off">off-list</span> ';
  if (r.badge === 'early') h += '<span class="badge b-early">early</span> ';
  if (r.pt) h += '<span class="badge b-par">parented · token flagship</span> ';
  if (r.ptl) h += '<span class="badge b-par">parented · tokenless flagship</span> ';
  return h;
}
function verdictCell(r) {
  const e = econOf(r);
  let h = `<span class="verdict ${VERDICT_CLASS[e.verdict]}">${VERDICT_LABEL[e.verdict]}</span> <span class="num">net ${fmtMoney(e.netFees)}</span>`;
  h += `<div class="muted num">drop ${fmtMoney(e.drop)} · fees ${fmtFee(e.fees)}</div>`;
  if (e.verdict === 'marginal' && e.failed.length) {
    const short = e.failed[0].shortfall
      .replace(' short after the carry hurdle', ' short')
      .replace(' per hour short', ' short');
    h += `<div class="muted">fails: ${esc(e.failed[0].hurdle)} (${esc(short)})</div>`;
  }
  if (e.verdict === 'skip') {
    h += `<div class="muted">drop does not cover fees by ${fmtFee(Math.abs(e.netFees))}</div>`;
  }
  return h;
}
function boardTable(list) {
  const body = list.map((r) => {
    const e = econOf(r);
    const innerLo = Math.log10(Math.max(1, r.bandInner[0]));
    const innerHi = Math.log10(Math.max(1, r.bandInner[1]));
    const outerLo = Math.log10(Math.max(1, r.bandOuter[0]));
    const outerHi = Math.log10(Math.max(1, r.bandOuter[1]));
    const span = Math.max(outerHi - outerLo, 0.01);
    const l = ((innerLo - outerLo) / span * 100).toFixed(1);
    const w = ((innerHi - innerLo) / span * 100).toFixed(1);
    const mid = ((Math.log10(r.implied) - outerLo) / span * 100).toFixed(1);
    const chg = r.change7d === null ? '<span class="muted">unreported</span>'
      : `<span class="${r.change7d >= 0 ? 'pos' : 'neg'}">${r.change7d >= 0 ? '+' : ''}${r.change7d.toFixed(1)}%</span>`;
    const age = r.ageReported
      ? `${group(r.ageDays)} days`
      : '<span class="muted">unreported</span>';
    const checked = state.compare.includes(r.slug) ? 'checked' : '';
    return `<tr>
      <td class="num"><b>${r.rank}</b><div class="muted">${r.rankLo}–${r.rankHi}</div></td>
      <td><a class="pname" href="#/detail/${r.slug}">${esc(r.name)}</a>
        <div>${badges(r)}</div>
        <div class="pslug">${esc(r.slug)} · ${esc(r.category)} · ${esc(r.chain)} ${fmtFee(r.fee)}/tx</div></td>
      <td class="r num">${fmtMoney(r.tvl)}</td>
      <td class="r num">${chg}</td>
      <td class="r num">${age}</td>
      <td class="num"><span class="oddsbar"><i style="width:${(r.odds * 100).toFixed(0)}%"></i></span>${fmtPct(r.odds)}</td>
      <td class="r num">${fmtMoney(r.value)}</td>
      <td class="num"><b>${fmtMoney(r.implied)}</b>
        <div class="bandbar"><i style="left:${l}%;width:${w}%"></i><b style="left:${mid}%"></b></div>
        <div class="muted">${fmtMoney(r.bandOuter[0])} – ${fmtMoney(r.bandOuter[1])}</div></td>
      <td>${verdictCell(r)}</td>
      <td class="r num">${fmtMoney(e.netPerHour)}/h</td>
      <td><input type="checkbox" class="chk cmp" data-slug="${r.slug}" ${checked} aria-label="compare ${esc(r.name)}"></td>
    </tr>`;
  }).join('');
  return `<table class="boardtbl"><colgroup>
    <col style="width:74px"><col style="width:294px"><col style="width:84px">
    <col style="width:64px"><col style="width:92px"><col style="width:130px">
    <col style="width:104px"><col style="width:196px"><col style="width:224px">
    <col style="width:84px"><col style="width:58px"></colgroup><thead><tr>
    <th>Rank<br><span class="muted">range</span></th><th>Protocol</th>
    <th class="r">TVL</th><th class="r">7-day</th><th class="r">No-token age</th>
    <th>Own-token odds</th><th class="r">Value if it launches</th>
    <th>Implied value<br><span class="muted">inner bar · outer band</span></th>
    <th>Verdict</th><th class="r">Net per hour</th><th>Compare</th>
    </tr></thead><tbody>${body}</tbody></table>`;
}

function controlsHtml() {
  const t = tierCounts();
  const cats = [...new Set(rows.map((r) => r.category))].sort();
  const chains = [...new Set(rows.flatMap((r) => r.chains))].sort();
  const pill = (key, label) =>
    `<button data-tier="${key}" class="${state.tier === key ? 'on' : ''}">${label} (${t[key]})</button>`;
  const opt = (v, label, cur) =>
    `<option value="${esc(v)}" ${cur === v ? 'selected' : ''}>${esc(label)}</option>`;
  return `<div class="controls">
    <div><label>Tier</label><div class="pills">
      ${pill('all', 'All')}${pill('farm-now', 'Farm now')}${pill('marginal', 'Marginal')}${pill('skip', 'Skip')}
    </div></div>
    <div><label>Plan cap <span class="val">${fmtMoney(state.params.cap)}</span></label>
      <input type="range" id="cap" min="1000" max="30000" step="500" value="${state.params.cap}"></div>
    <div><label>Drop share <span class="val">${fmtPct(state.params.dropShare, 1)}</span></label>
      <input type="range" id="drop" min="1" max="20" step="0.5" value="${state.params.dropShare * 100}"></div>
    <div><label>Horizon <span class="val">${state.params.weeks} weeks</span></label>
      <input type="range" id="weeks" min="4" max="26" step="1" value="${state.params.weeks}"></div>
    <div><label>Search</label>
      <input type="search" id="q" value="${esc(state.search)}" placeholder="name or slug"></div>
    <div><label>Category</label><select id="cat">
      ${opt('all', 'All categories', state.cat)}${cats.map((c) => opt(c, c, state.cat)).join('')}
    </select></div>
    <div><label>Chain</label><select id="chain">
      ${opt('all', 'All chains', state.chain)}${chains.map((c) => opt(c, c, state.chain)).join('')}
    </select></div>
    <div><label>Sort by</label><select id="sort">
      ${opt('rank', 'Rank', state.sort)}${opt('netPerHour', 'Net per hour', state.sort)}
      ${opt('implied', 'Implied value', state.sort)}${opt('odds', 'Own-token odds', state.sort)}
      ${opt('tvl', 'TVL', state.sort)}${opt('value', 'Value if it launches', state.sort)}
    </select></div>
    <div><label>Download this view</label>
      <button class="btn ghost" id="dlcsv">CSV</button>
      <button class="btn ghost" id="dljson">JSON</button></div>
  </div>`;
}

function wireControls(rerender) {
  document.querySelectorAll('[data-tier]').forEach((b) => {
    b.addEventListener('click', () => { state.tier = b.dataset.tier; rerender(); });
  });
  const on = (id, fn) => {
    const el = document.getElementById(id);
    if (el) el.addEventListener('input', () => { fn(el); rerender(); });
  };
  on('cap', (el) => { state.params.cap = Number(el.value); });
  on('drop', (el) => { state.params.dropShare = Number(el.value) / 100; });
  on('weeks', (el) => { state.params.weeks = Number(el.value); });
  on('q', (el) => { state.search = el.value; });
  const sel = (id, fn) => {
    const el = document.getElementById(id);
    if (el) el.addEventListener('change', () => { fn(el); rerender(); });
  };
  sel('cat', (el) => { state.cat = el.value; });
  sel('chain', (el) => { state.chain = el.value; });
  sel('sort', (el) => { state.sort = el.value; });
  document.querySelectorAll('.cmp').forEach((box) => {
    box.addEventListener('change', () => {
      const slug = box.dataset.slug;
      if (box.checked) {
        if (state.compare.length >= 3) { box.checked = false; return; }
        state.compare.push(slug);
      } else {
        state.compare = state.compare.filter((s) => s !== slug);
      }
    });
  });
  const dl = (id, make, name, type) => {
    const el = document.getElementById(id);
    if (!el) return;
    el.addEventListener('click', () => {
      const blob = new Blob([make()], { type });
      const a = document.createElement('a');
      a.href = URL.createObjectURL(blob);
      a.download = name;
      a.click();
      URL.revokeObjectURL(a.href);
    });
  };
  dl('dlcsv', () => {
    const head = 'rank,slug,name,category,tvl_usd,odds,value_if_launches_usd,implied_usd,verdict,net_per_hour_usd\n';
    return head + filteredRows().map((r) => {
      const e = econOf(r);
      return [r.rank, r.slug, '"' + r.name.replace(/"/g, '""') + '"', r.category,
        r.tvl, r.odds.toFixed(4), Math.round(r.value), r.implied, e.verdict,
        e.netPerHour.toFixed(2)].join(',');
    }).join('\n');
  }, 'token-radar-board.csv', 'text/csv');
  dl('dljson', () => JSON.stringify(filteredRows().map((r) => ({
    rank: r.rank, slug: r.slug, name: r.name, category: r.category,
    tvl_usd: r.tvl, odds: Number(r.odds.toFixed(4)),
    value_if_launches_usd: Math.round(r.value), implied_usd: r.implied,
    verdict: econOf(r).verdict,
  })), null, 1), 'token-radar-board.json', 'application/json');
}

// ------------------------------------------------------------------ views

function headerHtml(view) {
  const tab = (route, label) =>
    `<a href="#/${route}" class="${view === route ? 'on' : ''}">${label}</a>`;
  return `<header class="top"><div>
    <div class="smallcaps">Token launch radar · snapshot ${M.asOf} · ${M.counts.total} protocols · model ${M.modelVersion}, refitted in your browser</div>
    <h1>Which pre-token protocol is worth farming next?</h1>
    <div class="sub">Every protocol in the sealed DefiLlama snapshot is accounted for below. The ${M.counts.candidates} that record no token and are not a wrapped, staked, bridged or exchange product of one that trades are ranked by implied value, each with a costed plan to farm it.</div>
  </div><nav class="tabs">
    ${tab('board', 'Board')}${tab('farm-now', 'Farm now')}${tab('ledger', 'Ledger')}
    ${tab('live', 'Live tokens')}${tab('model', 'Model and validation')}${tab('compare', 'Compare')}
  </nav></header>`;
}

const SHORT_TERM = {
  flat: 'Flat multiple', size: 'Size curve', category: 'Category effect',
  growth: 'Growth (tanh)', age: 'Age', chains: 'Chain count',
  placebo: 'Placebo', intercept: 'Intercept only', pt: 'Parented · token',
  ptl: 'Parented · tokenless',
};
function valueTermRows(mini) {
  return M.valueTable.map((t) => `<tr>
    <td>${esc(mini ? (SHORT_TERM[t.term] ?? t.term) : t.label)}</td><td class="r num">${t.foldA.toFixed(3)}</td>
    <td class="r num">${t.foldB.toFixed(3)}</td>
    <td class="r num">${t.looMiss.toFixed(2)}×</td>
    <td class="r num">${t.wfMiss.toFixed(2)}×</td>
    <td class="${t.verdict === 'kept' ? 'pos' : t.verdict === 'rejected' ? 'neg' : 'muted'}"><b>${t.verdict}</b></td>
  </tr>`).join('') + (mini ? '' : '');
}
function oddsTermRows(mini) {
  return M.oddsTable.map((t) => `<tr>
    <td>${esc(mini ? (SHORT_TERM[t.term] ?? t.term) : t.label)}${t.catPenalty ? ` <span class="muted">(penalty ${t.catPenalty})</span>` : ''}</td>
    <td class="r num">${t.foldA.toFixed(3)}</td><td class="r num">${t.foldB.toFixed(3)}</td>
    <td class="r num">${t.aucA.toFixed(3)}</td><td class="r num">${t.aucB.toFixed(3)}</td>
    <td class="r num">${t.wfBrier.toFixed(3)}</td><td class="r num">${t.wfAuc.toFixed(3)}</td>
    <td class="${t.verdict === 'kept' ? 'pos' : t.verdict === 'rejected' ? 'neg' : 'muted'}"><b>${t.verdict}</b></td>
  </tr>`).join('');
}
function finalOddsRow() {
  return M.oddsFinal;
}

function boardView() {
  const c = M.counts;
  const flat = M.valueTable[0];
  const fin = M.valueFinal;
  const oddsFin = finalOddsRow();
  const t = tierCounts();
  const keptV = M.valueTable.filter((x) => x.verdict === 'kept').map((x) => x.term);
  const keptO = M.oddsTable.filter((x) => x.verdict === 'kept').map((x) => x.term);
  const seg = (n, color, label) =>
    `<div style="flex:${n};background:${color}" title="${label} ${n}">${n < 30 ? n : label + ' ' + n}</div>`;
  const pr = M.parentedRates;
  // Placebo verdicts are checked against the stated keep rules, using
  // the last kept row before the placebo as the standing model: the
  // page proves the verdict follows the rule on the printed figures
  // rather than assuming the placebo lost.
  const standingBefore = (table) => {
    let cur = null;
    for (const x of table) {
      if (x.term === 'placebo') return { cur, placebo: x };
      if (x.verdict === 'kept' || x.verdict === 'baseline') cur = x;
    }
    return { cur, placebo: null };
  };
  const vStand = standingBefore(M.valueTable);
  const vPlaceboOk = vStand.placebo && vStand.cur &&
    ((vStand.placebo.foldA < vStand.cur.foldA &&
      vStand.placebo.foldB < vStand.cur.foldB &&
      vStand.placebo.wfMiss <= vStand.cur.wfMiss * 1.01)
      ? vStand.placebo.verdict === 'kept'
      : vStand.placebo.verdict === 'rejected');
  const oStand = standingBefore(M.oddsTable);
  const oPlaceboOk = oStand.placebo && oStand.cur &&
    ((oStand.placebo.foldA < oStand.cur.foldA - 0.0005 &&
      oStand.placebo.foldB < oStand.cur.foldB - 0.0005 &&
      oStand.placebo.wfBrier < oStand.cur.wfBrier - 0.0005)
      ? oStand.placebo.verdict === 'kept'
      : oStand.placebo.verdict === 'rejected');
  const checks = [
    ['table equals the board file, recomputed here', myChecksum === M.checksum],
    ['ranks run 1 to ' + rows.length, rows.every((r, i) => r.rank === i + 1)],
    ['implied values never rise', rows.every((r, i) => i === 0 || r.implied <= rows[i - 1].implied)],
    ['totals equal', myTotal === M.totalImplied],
    ['checksum ' + M.checksum + ' matches', myChecksum === M.checksum],
    ['watchlist covered ' + rows.filter((r) => r.badge === 'watchlist').length + ' of 40',
      rows.filter((r) => r.badge === 'watchlist').length === 40],
    ['ledger complete at ' + D.ledger.length + ' protocols', D.ledger.length === c.total],
    ['placebo verdicts follow the keep rules', vPlaceboOk && oPlaceboOk],
  ];
  const list = filteredRows();
  return `${headerHtml('board')}
  <p class="formula"><b>Implied value = value if it launches × own-token odds.</b>
    Three snapshot signals carry it: TVL through the size curve, category through a shrunk effect (k = ${M.valueSpec.catK} by evidence) from ${c.comps} priced own-token comparables, and no-token age with brand parentage through the odds model fitted on ${c.peers} peers. Odds here mean the share of similar peers that record a token of their own — not a dated launch probability.</p>
  <div class="cards">
    <div class="card"><div class="lab">Out-of-sample miss</div>
      <div class="big">${fin.wfMiss.toFixed(2)}×</div>
      <div class="note">walk-forward median miss vs ${flat.wfMiss.toFixed(2)}× for a flat median multiple; leave-one-out ${fin.looMiss.toFixed(2)}×</div></div>
    <div class="card"><div class="lab">Band honesty</div>
      <div class="big">${fmtPct(M.bandCoverage.innerMeasured)} / ${fmtPct(M.bandCoverage.outerMeasured)}</div>
      <div class="note">measured coverage of the inner (stated 50%) and outer (stated 80%) bands on ${M.bandCoverage.testN} held-out caps; ${fmtPct(M.bandCoverage.within3x)} within 3×</div></div>
    <div class="card"><div class="lab">Own-token odds, both folds</div>
      <div class="big">${oddsFin.aucA.toFixed(2)} / ${oddsFin.aucB.toFixed(2)} AUC</div>
      <div class="note">Brier ${oddsFin.foldA.toFixed(3)} and ${oddsFin.foldB.toFixed(3)}; walk-forward AUC ${M.wfOdds.auc.toFixed(2)}</div></div>
    <div class="card"><div class="lab">Terms that survived</div>
      <div class="big">${keptV.length + keptO.length} kept</div>
      <div class="note">value: ${keptV.join(', ')} · odds: ${keptO.join(', ')} · placebos ${vStand.placebo.verdict}/${oStand.placebo.verdict}</div></div>
    <div class="card"><div class="lab">Worth farming now</div>
      <div class="big">${t['farm-now']} of ${c.candidates}</div>
      <div class="note">at a ${fmtMoney(state.params.cap)} cap, ${fmtPct(state.params.dropShare, 1)} drop share, ${state.params.weeks} weeks; ${t.marginal} marginal, ${t.skip} skip</div></div>
    <div class="card"><div class="lab">Watchlist coverage</div>
      <div class="big">40 of 40</div>
      <div class="note">every house watchlist protocol is ranked; the board also ranks ${c.offList} off-list and ${c.early} early protocols below the floor</div></div>
  </div>
  <div class="panel"><h3>Accounting: all ${c.total} protocols, no silent drops</h3>
    <div class="acctbar">
      ${seg(c.tokenRecorded, '#5b6b72', 'token recorded')}
      ${seg(c.watchlist, '#0d7377', 'watchlist')}
      ${seg(c.offList, '#b97d10', 'off-list')}
      ${seg(c.early, '#3d9aa0', 'early')}
      ${seg(c.setAside, '#a89a76', 'set aside')}
    </div>
    <div class="muted">${c.tokenRecorded} record a token (${c.inheritedAll} of those records are inherited flagship tokens, counted below) · ${c.candidates} pre-token candidates ranked here (watchlist ${c.watchlist} · off-list ${c.offList} · early ${c.early}) · ${c.setAside} tokenless protocols set aside, each with a named reason in the ledger.</div>
    <div class="callouts" style="margin-top:7px">
      <div class="callout warn"><b>Never ranked as pre-token.</b> The largest set-asides are
        ${M.largestSetAside.slice(0, 5).map((s) => `${esc(s[1])} (${fmtMoney(s[2])}, ${esc(s[3])})`).join(', ')}.
        Exchanges and wrapped or staked products of tokens that already trade are accounted for, never ranked.</div>
      <div class="callout info"><b>Why off-list protocols step down.</b> ${c.offList} candidates sit at or above the fifty million floor but off the house watchlist, which names a parent for them. Peer evidence: brand-family children of a token flagship record an own token ${fmtPct(pr[0].rate, 1)} of the time (${pr[0].own} of ${pr[0].n}), children of a tokenless flagship ${fmtPct(pr[1].rate, 1)} (${pr[1].own} of ${pr[1].n}), solo protocols ${fmtPct(pr[2].rate, 1)} (${pr[2].own} of ${pr[2].n}). The odds model prices that step-down; there is no extra haircut.</div>
    </div>
  </div>
  <div class="integrity"><span class="smallcaps">Integrity</span>
    ${checks.map(([label, ok]) => `<span class="${ok ? 'ok' : 'bad'}">${ok ? '✓' : '✗'} ${esc(label)}</span>`).join('')}
  </div>
  <div class="valid3">
    <div class="panel"><div class="smallcaps">Value terms · fold RMSE (log10) · misses</div>
      <table class="mini"><thead><tr><th>Term</th><th class="r">Fold A</th><th class="r">Fold B</th><th class="r">LOO</th><th class="r">Walk-fwd</th><th>Verdict</th></tr></thead>
      <tbody>${valueTermRows(true)}</tbody></table></div>
    <div class="panel"><div class="smallcaps">Odds terms · Brier · AUC · walk-forward</div>
      <table class="mini"><thead><tr><th>Term</th><th class="r">Brier A</th><th class="r">Brier B</th><th class="r">AUC A</th><th class="r">AUC B</th><th class="r">WF Brier</th><th class="r">WF AUC</th><th>Verdict</th></tr></thead>
      <tbody>${oddsTermRows(true)}</tbody></table></div>
    <div class="panel"><div class="smallcaps">Range honesty · age cohorts</div>
      <table class="mini"><thead><tr><th>Band</th><th class="r">Stated</th><th class="r">Measured</th></tr></thead><tbody>
        <tr><td>Inner (25th–75th pct)</td><td class="r num">50%</td><td class="r num">${fmtPct(M.bandCoverage.innerMeasured, 1)}</td></tr>
        <tr><td>Outer (10th–90th pct)</td><td class="r num">80%</td><td class="r num">${fmtPct(M.bandCoverage.outerMeasured, 1)}</td></tr>
        <tr><td>Held-out caps within 3×</td><td class="r num">—</td><td class="r num">${fmtPct(M.bandCoverage.within3x, 1)}</td></tr>
      </tbody></table>
      <table class="mini" style="margin-top:5px"><thead><tr><th>No-token age band</th><th class="r">Peers</th><th class="r">Own-token rate</th></tr></thead><tbody>
        ${M.cohorts.map((x) => `<tr><td>${esc(x.band)}</td><td class="r num">${x.n}</td><td class="r num">${fmtPct(x.rate, 1)}</td></tr>`).join('')}
      </tbody></table></div>
  </div>
  ${controlsHtml()}
  <p class="summaryline">Showing <b>${list.length}</b> of ${rows.length} ranked protocols · combined implied value <b>${fmtMoney(list.reduce((a, r) => a + r.implied, 0))}</b> · board total ${fmtMoney(M.totalImplied)}</p>
  ${boardTable(list)}
  <footer>Snapshot ${M.asOf} from the DefiLlama public API, frozen by the house. A protocol “records no token” when its snapshot record carries neither a gecko id nor a symbol; that is a statement about the record, not proof that no token exists. Implied values are this radar's claim, fitted from the snapshot's own figures.</footer>`;
}

function scatterSvg(r) {
  const W = 660, H = 208, L = 78, R = 14, T = 10, B = 28;
  const x0 = 6.4, x1 = 10.3, y0 = 5.8, y1 = 10.2;
  const X = (v) => L + (v - x0) / (x1 - x0) * (W - L - R);
  const Y = (v) => H - B - (v - y0) / (y1 - y0) * (H - T - B);
  const feats = {
    size: 0, growth: growthX(r.change7d), age: r.ageYears,
    chains: chainsX(r.chains.length), placebo: placeboX(r.name), cat: r.category,
  };
  const linePts = [], bandTop = [], bandBot = [];
  for (let lx = x0; lx <= x1; lx += 0.1) {
    feats.size = lx - 8;
    const p = predictValueLog(valueFit, feats);
    linePts.push(`${X(lx).toFixed(1)},${Y(p).toFixed(1)}`);
    bandTop.push(`${X(lx).toFixed(1)},${Y(p + M.bands.inner[1]).toFixed(1)}`);
    bandBot.unshift(`${X(lx).toFixed(1)},${Y(p + M.bands.inner[0]).toFixed(1)}`);
  }
  const ticks = [[7, '$10 million'], [8, '$100 million'], [9, '$1 billion'], [10, '$10 billion']];
  const dots = comps.map((c) =>
    `<circle cx="${X(Math.log10(c.tvl)).toFixed(1)}" cy="${Y(c.y).toFixed(1)}" r="2.4" fill="#8fb8ba" opacity="0.75"/>`).join('');
  const px = X(Math.log10(r.tvl));
  const pyV = Y(Math.log10(r.value));
  const pyI = Y(Math.log10(Math.max(1, r.implied)));
  return `<svg width="${W}" height="${H}" role="img" aria-label="size curve scatter">
    <polygon points="${bandTop.join(' ')} ${bandBot.join(' ')}" fill="#0d7377" opacity="0.10"/>
    ${ticks.map(([v, lab]) => `<line x1="${X(v)}" y1="${T}" x2="${X(v)}" y2="${H - B}" stroke="#e9e1cf"/>
      <text x="${X(v)}" y="${H - 10}" font-size="9.5" text-anchor="middle" fill="#5b6b72">${lab}</text>
      <line x1="${L}" y1="${Y(v)}" x2="${W - R}" y2="${Y(v)}" stroke="#f0e9d6"/>
      <text x="${L - 5}" y="${Y(v) + 3}" font-size="9.5" text-anchor="end" fill="#5b6b72">${lab}</text>`).join('')}
    ${dots}
    <polyline points="${linePts.join(' ')}" fill="none" stroke="#0d7377" stroke-width="2"/>
    <circle cx="${px.toFixed(1)}" cy="${pyV.toFixed(1)}" r="5" fill="#0d7377" stroke="#fff" stroke-width="1.5"/>
    <circle cx="${px.toFixed(1)}" cy="${pyI.toFixed(1)}" r="5" fill="none" stroke="#b97d10" stroke-width="2"/>
    <text x="${(px - 10).toFixed(1)}" y="${(pyV - 9).toFixed(1)}" font-size="10.5" font-weight="700" text-anchor="end" fill="#095a5e">${esc(r.name)} if it launches</text>
    <text x="${(px - 12).toFixed(1)}" y="${(pyI + 24).toFixed(1)}" font-size="10.5" text-anchor="end" fill="#b97d10">implied (odds-weighted)</text>
    <text x="${W - R}" y="${H - 1}" font-size="9.5" text-anchor="end" fill="#5b6b72">TVL →</text>
  </svg>`;
}

function breakEvens(r) {
  const e = econOf(r);
  const hours = e.minutes / 60;
  const needImpliedCarry = (e.fees + e.carry) * (r.tvl + e.atRisk) /
    (state.params.dropShare * e.atRisk);
  const shareBE = (e.fees + e.carry) * (r.tvl + e.atRisk) /
    (r.implied * e.atRisk);
  const oddsMult = needImpliedCarry / r.implied;
  const reqOdds = r.odds * oddsMult;
  const launchSize = needImpliedCarry / r.odds;
  const shareForHour = (25 * hours + e.fees) * (r.tvl + e.atRisk) /
    (r.implied * e.atRisk);
  return { e, shareBE, oddsMult, reqOdds, launchSize, shareForHour };
}

function detailView(slug) {
  const r = rowBySlug.get(slug);
  if (!r) return `${headerHtml('board')}<p>Unknown protocol ${esc(slug)}. <a href="#/board">Back to the board</a></p>`;
  const { e, shareBE, oddsMult, reqOdds, launchSize, shareForHour } = breakEvens(r);
  const near = nearestPeers(r);
  const pr = M.parentedRates;
  const parLine = r.pt
    ? `Parented step: this protocol is a brand-family child whose flagship records a token. Peers like it record an own token ${fmtPct(pr[0].rate, 1)} of the time (${pr[0].own} of ${pr[0].n}), against ${fmtPct(pr[2].rate, 1)} for solo protocols (${pr[2].own} of ${pr[2].n}). That evidence enters through the odds coefficient, shown as its own waterfall line.`
    : r.ptl
    ? `Parented step: ${r.badge === 'off-list' ? 'the house watchlist names a parent for this off-list protocol, and no parent token is recorded for it' : 'this protocol is a brand-family child whose flagship records no token'}. Peers like it record an own token ${fmtPct(pr[1].rate, 1)} of the time (${pr[1].own} of ${pr[1].n}), against ${fmtPct(pr[2].rate, 1)} for solo protocols (${pr[2].own} of ${pr[2].n}). That evidence enters through the odds coefficient, shown as its own waterfall line.`
    : `No parented step: this protocol is not a brand-family child with a flagship record to inherit from. Solo peers record an own token ${fmtPct(pr[2].rate, 1)} of the time (${pr[2].own} of ${pr[2].n}).`;
  const narrative = e.verdict === 'farm-now'
    ? `${r.name} clears every hurdle at the current settings: the modelled drop of ${fmtMoney(e.drop)} covers ${fmtFee(e.fees)} of fees, leaves ${fmtMoney(e.netPerHour)} per hands-on hour, stays positive after the T-bill carry hurdle, and its own-token odds of ${fmtPct(r.odds)} clear one half with a reported listing age.`
    : e.verdict === 'marginal'
    ? `${r.name} is marginal: the modelled drop of ${fmtMoney(e.drop)} covers its ${fmtFee(e.fees)} of fees, but it fails ${e.failed.map((f) => `${f.hurdle} (${f.shortfall})`).join('; ')}. It becomes a farm if those terms move.`
    : `${r.name} is a skip at the current settings: the modelled drop of ${fmtMoney(e.drop)} does not cover ${fmtFee(e.fees)} of transaction fees, so the plan loses money before time and carry are counted.`;
  const sensShares = [0.03, 0.05, 0.075, 0.1, 0.15];
  const sensDeposits = [1000, 3000, state.params.cap, 30000];
  const sensRows = sensShares.map((s) => `<tr><td class="r num">${fmtPct(s, 1)}</td>${
    sensDeposits.map((dep) => {
      const x = farmEcon(r.implied, r.tvl, r.fee, r.odds, r.ageReported,
        { cap: dep, dropShare: s, weeks: state.params.weeks });
      return `<td class="num ${x.netAfterCarry > 0 ? 'pos' : 'neg'}">${fmtMoney(x.netAfterCarry)}</td>`;
    }).join('')}</tr>`).join('');
  const steps = farmSteps({
    name: r.name, slug: r.slug, category: r.category, tvl: r.tvl,
    chain: r.chain, fee: r.fee, atRisk: e.atRisk, cap: state.params.cap,
    weeks: state.params.weeks, exitAt: r.exitAt,
  });
  const stepMeta = [
    ['Week 0', '$0.00', '10 min', '0'], ['Week 0', '$0.00', '5 min', '0'],
    ['Week 0', fmtFee(r.fee), '5 min', '1'],
    ['Week 0', fmtFee(2 * r.fee), '15 min', '2'],
    [`Weeks 1–${state.params.weeks}`, fmtFee(state.params.weeks * r.fee),
      `${10 * state.params.weeks} min`, String(state.params.weeks)],
    [`Weeks 1–${state.params.weeks}`, fmtFee(r.fee), 'included in step 5', '1'],
    [`Weeks 1–${state.params.weeks}`, fmtFee(r.fee), 'included in step 5', '1'],
    [`Week ${state.params.weeks}`, fmtFee(r.fee), '10 min', '1'],
  ];
  const rejectedV = M.valueTable.filter((x) => x.verdict === 'rejected');
  const rejectedO = M.oddsTable.filter((x) => x.verdict === 'rejected');
  // How many priced comparables stand behind this protocol's category
  // effect. A count of one is said in words: a single comparable is
  // thin evidence, and the chosen shrinkage is what keeps it honest.
  const catComps = comps.filter((c) => c.cat === r.category).length;
  const catEvidence = catComps === 0
    ? 'no priced comparable in this category, so the effect is neutral'
    : catComps === 1
    ? `shrunk median residual backed by a single comparable (one priced ${esc(r.category)} protocol; k = ${M.valueSpec.catK} chosen by evidence)`
    : `shrunk median residual from ${catComps} priced comparables in this category (k = ${M.valueSpec.catK} chosen by evidence)`;
  return `${headerHtml('board')}
  <p><a href="#/board">← Board</a> · <span class="muted">rank ${r.rank} of ${rows.length}</span></p>
  <h2 style="font-size:24px">${esc(r.name)} ${badges(r)}</h2>
  <div class="muted">${esc(r.slug)} · ${esc(r.category)} · chains: ${r.chains.map(esc).join(', ')} · cheapest ${esc(r.chain)} at ${fmtFee(r.fee)} per transaction</div>
  <div class="impliedbox" style="margin-top:7px">
    <div><div class="lab">Implied value</div><div class="big">${fmtMoney(r.implied)}</div></div>
    <div><div class="lab">Value if it launches × own-token odds</div>
      <div class="num" style="font-size:16px">${fmtMoney(r.value)} × ${fmtPct(r.odds, 1)}</div></div>
    <div><div class="lab">Inner band (25th–75th)</div><div class="num">${fmtMoney(r.bandInner[0])} – ${fmtMoney(r.bandInner[1])}</div></div>
    <div><div class="lab">Outer band (10th–90th)</div><div class="num">${fmtMoney(r.bandOuter[0])} – ${fmtMoney(r.bandOuter[1])}</div></div>
    <div><div class="lab">Rank range (200 bootstrap refits)</div><div class="num">${r.rankLo}–${r.rankHi} · implied ${fmtMoney(r.impP25)} – ${fmtMoney(r.impP75)}</div></div>
    <div class="muted">Recomputed in your browser from the embedded comparables and peers; checksum ${myChecksum === M.checksum ? 'matches the board file' : 'differs from the board file'}.</div>
  </div>
  <div class="detailgrid">
    <div class="panel"><h3>How the number is built</h3>
      <table class="mini"><thead><tr><th>Step</th><th class="r">Value</th><th>Evidence</th></tr></thead><tbody>
        <tr><td>TVL in the snapshot</td><td class="r num">${fmtMoney(r.tvl)}</td><td>DefiLlama record, ${M.asOf}</td></tr>
        <tr><td>Size curve</td><td class="r num">${fmtMoney(r.sizeCurveValue)}</td>
          <td>log cap on log TVL, ${M.counts.comps} comparables; slope ${M.slope.toFixed(2)} ± ${M.slopeSe ? M.slopeSe.toFixed(2) : '—'}, ${M.multipleAt100m.toFixed(2)}× at $100 million TVL, falling with size</td></tr>
        <tr><td>Category effect (${esc(r.category)})</td><td class="r num">×${r.catMult.toFixed(2)}</td>
          <td>${catEvidence}; category multipliers run ${M.catEffectRange[0].toFixed(2)}× to ${M.catEffectRange[1].toFixed(2)}×</td></tr>
        ${M.valueSpec.terms.length ? `<tr><td>Kept extra terms (${M.valueSpec.terms.join(', ')})</td><td class="r num">×${Math.pow(10, r.extraLog).toFixed(2)}</td><td>survived both folds and the walk-forward split</td></tr>` : ''}
        <tr><td><b>Value if it launches</b></td><td class="r num"><b>${fmtMoney(r.value)}</b></td><td>walk-forward median miss ${M.valueFinal.wfMiss.toFixed(2)}×</td></tr>
        <tr><td>Own-token odds</td><td class="r num">×${r.odds.toFixed(3)}</td>
          <td>age band ${esc(r.cohortBand)}: ${r.cohortN} peers record an own token ${fmtPct(r.cohortRate, 1)} of the time; age ${r.ageReported ? group(r.ageDays) + ' days listed' : 'unreported, peer median age imputed and flagged'}</td></tr>
        <tr><td>Parented step</td><td class="r num">${r.pt || r.ptl ? 'in odds' : '—'}</td><td>${parLine}</td></tr>
        <tr><td><b>Implied value</b></td><td class="r num"><b>${fmtMoney(r.implied)}</b></td><td>rank ${r.rank}; bootstrap rank range ${r.rankLo}–${r.rankHi}</td></tr>
      </tbody></table>
      <p class="muted" style="margin:5px 0 0">Tested, not used — value: ${rejectedV.map((x) => `${x.term} (folds ${x.foldA.toFixed(3)}/${x.foldB.toFixed(3)}, walk-forward ${x.wfMiss.toFixed(2)}×)`).join('; ')}. Odds: ${rejectedO.map((x) => `${x.term} (Brier ${x.foldA.toFixed(3)}/${x.foldB.toFixed(3)}, walk-forward ${x.wfBrier.toFixed(3)})`).join('; ')}.</p>
    </div>
    <div class="panel"><h3>Nearest priced peers</h3>
      <table class="mini"><thead><tr><th>Protocol</th><th>Category</th><th class="r">Market cap</th><th class="r">Cap / TVL</th><th class="r">Leave-one-out prediction</th><th class="r">Miss</th></tr></thead><tbody>
      ${near.map((n) => `<tr><td>${esc(n.comp.name)}</td><td>${esc(n.comp.cat)}</td>
        <td class="r num">${fmtMoney(n.comp.mcap)}</td>
        <td class="r num">${(n.comp.mcap / n.comp.tvl).toFixed(2)}×</td>
        <td class="r num">${fmtMoney(n.comp.looPred)}</td>
        <td class="r num">${n.miss.toFixed(2)}× ${n.direction}</td></tr>`).join('')}
      </tbody></table>
      <p class="muted" style="margin:5px 0 0">Same-category comparables first, then the rest, each by distance in log TVL. Each prediction comes from a refit that never saw that comparable.</p>
      <div class="scatterwrap" style="margin-top:6px">${scatterSvg(r)}
      <div class="muted">Dots: the ${M.counts.comps} priced comparables. Line: this protocol's fitted curve; shaded band: inner band. Market cap against TVL, both log scales.</div></div>
    </div>
  </div>
  <div class="panel" style="margin-top:8px"><h3>Farm verdict: <span class="${VERDICT_CLASS[e.verdict]}">${VERDICT_LABEL[e.verdict]}</span></h3>
    <p style="margin:2px 0 6px">${narrative}</p>
    <div class="three">
      <div>
        <div class="kv"><span>Capital at risk (smaller of the ${fmtMoney(state.params.cap)} plan cap and 0.02% of TVL, so the position stays exitable)</span><b>${fmtMoney(e.atRisk)}</b></div>
        <div class="kv"><span>Modelled drop at a ${fmtPct(state.params.dropShare, 1)} drop share</span><b>${fmtMoney(e.drop)}</b></div>
        <div class="kv"><span>Fees (${e.tx} transactions on ${esc(r.chain)} at ${fmtFee(r.fee)})</span><b>${fmtFee(e.fees)}</b></div>
        <div class="kv"><span>Net of fees</span><b>${fmtMoney(e.netFees)}</b></div>
        <div class="kv"><span>T-bill carry hurdle (4% a year, pro-rated)</span><b>${fmtMoney(e.carry)}</b></div>
        <div class="kv"><span>Net after carry</span><b>${fmtMoney(e.netAfterCarry)}</b></div>
        <div class="kv"><span>Hands-on time</span><b>${e.minutes} minutes</b></div>
        <div class="kv"><span>Net per hands-on hour</span><b>${fmtMoney(e.netPerHour)}</b></div>
      </div>
      <div>
        <div class="smallcaps">Sensitivity: net after carry by drop share and deposit (each deposit still capped at 0.02% of TVL)</div>
        <table class="mini grid5x4"><thead><tr><th class="r">Drop share</th>${sensDeposits.map((d) => `<th class="r">${fmtMoney(d)}</th>`).join('')}</tr></thead>
        <tbody>${sensRows}</tbody></table>
      </div>
      <div>
        <div class="smallcaps">Break-evens and exit</div>
        <p style="margin:3px 0">Drop share that breaks even after carry: <b>${fmtPct(shareBE, 1)}</b>. Drop share that also clears $25 per hour: <b>${fmtPct(shareForHour, 1)}</b>.</p>
        <p style="margin:3px 0">${reqOdds > 1
          ? `Odds needed at the current drop share: a multiple of ${oddsMult.toFixed(2)}× on today's odds — that exceeds 100% and is unreachable, so no odds improvement alone makes this plan pay.`
          : `Odds needed at the current drop share: ${fmtPct(reqOdds, 1)} (a multiple of ${oddsMult.toFixed(2)}× on today's ${fmtPct(r.odds, 1)}).`}</p>
        <p style="margin:3px 0">Launch size that would pay: a value if it launches of <b>${fmtMoney(launchSize)}</b> at today's odds and drop share.</p>
        <p style="margin:3px 0">Exit trigger: stop adding if TVL falls below <b>${fmtMoney(r.exitAt)}</b>. The threshold sits below today's TVL by the larger of 10% and 1.5× the absolute seven-day change, capped at 30%.</p>
      </div>
    </div>
  </div>
  <div class="panel"><h3>The eight-step farm plan</h3>
    <table class="mini steps"><thead><tr><th>#</th><th>When</th><th>What</th><th class="r">Cost</th><th class="r">Hands-on</th><th class="r">Transactions</th></tr></thead><tbody>
    ${steps.map((s, i) => `<tr><td>${i + 1}</td><td class="num">${stepMeta[i][0]}</td><td>${esc(s)}</td>
      <td class="r num">${stepMeta[i][1]}</td><td class="r num">${stepMeta[i][2]}</td><td class="r num">${stepMeta[i][3]}</td></tr>`).join('')}
    </tbody><tfoot><tr><td></td><td></td><td><b>Total</b></td><td class="r num"><b>${fmtFee(e.fees)}</b></td>
      <td class="r num"><b>${e.minutes} minutes</b></td><td class="r num"><b>${e.tx} transactions</b></td></tr></tfoot></table>
    <p class="muted" style="margin:4px 0 0">Setup and exit take 45 minutes; the weekly qualifying action takes 10 minutes a week, and the weekly risk check and points check happen inside that same sitting. The footer total matches the economics above: ${e.tx} transactions and ${e.minutes} minutes at ${state.params.weeks} weeks.</p>
  </div>`;
}

function farmNowView() {
  state.tier = 'farm-now';
  state.sort = 'netPerHour';
  const list = filteredRows();
  const marginals = rows.filter((r) => econOf(r).verdict === 'marginal')
    .sort((a, b) => econOf(b).netPerHour - econOf(a).netPerHour).slice(0, 10);
  const shareStrip = [0.03, 0.05, 0.075, 0.1, 0.15].map((s) => {
    const n = rows.filter((r) => farmEcon(r.implied, r.tvl, r.fee, r.odds,
      r.ageReported, { cap: state.params.cap, dropShare: s,
        weeks: state.params.weeks }).verdict === 'farm-now').length;
    return `<tr><td class="r num">${fmtPct(s, 1)}</td><td class="r num">${n}</td></tr>`;
  }).join('');
  const book = list.reduce((acc, r) => {
    const e = econOf(r);
    acc.atRisk += e.atRisk; acc.fees += e.fees; acc.drop += e.drop;
    acc.net += e.netFees; acc.minutes += e.minutes; acc.tvl += r.tvl;
    acc.implied += r.implied;
    return acc;
  }, { atRisk: 0, fees: 0, drop: 0, net: 0, minutes: 0, tvl: 0, implied: 0 });
  const blended = book.minutes ? book.net / (book.minutes / 60) : 0;
  return `${headerHtml('farm-now')}
  <h2 style="font-size:22px">Farm now, best pay per hour first</h2>
  <p class="summaryline"><b>${list.length}</b> protocols clear every hurdle at a ${fmtMoney(state.params.cap)} cap, a ${fmtPct(state.params.dropShare, 1)} drop share and ${state.params.weeks} weeks · combined TVL <b>${fmtMoney(book.tvl)}</b> · combined implied value <b>${fmtMoney(book.implied)}</b>. The sort control reads Net per hour, and the rows follow it.</p>
  ${controlsHtml()}
  ${boardTable(list)}
  <div class="two" style="margin-top:9px">
    <div class="panel"><h3>Closest marginals — the next farms if terms improve</h3>
      <table class="mini"><thead><tr><th>Protocol</th><th class="r">Net/hour</th><th>Failed hurdle</th><th>Shortfall</th></tr></thead><tbody>
      ${marginals.map((r) => {
        const e = econOf(r);
        return `<tr><td><a href="#/detail/${r.slug}">${esc(r.name)}</a></td>
          <td class="r num">${fmtMoney(e.netPerHour)}</td>
          <td>${esc(e.failed[0].hurdle)}</td><td>${esc(e.failed[0].shortfall)}</td></tr>`;
      }).join('')}
      </tbody></table></div>
    <div class="panel"><h3>Farming all of them as one book</h3>
      <div class="kv"><span>Combined capital at risk</span><b>${fmtMoney(book.atRisk)}</b></div>
      <div class="kv"><span>Combined fees</span><b>${fmtFee(book.fees)}</b></div>
      <div class="kv"><span>Combined modelled drop</span><b>${fmtMoney(book.drop)}</b></div>
      <div class="kv"><span>Combined net of fees</span><b>${fmtMoney(book.net)}</b></div>
      <div class="kv"><span>Combined hands-on time</span><b>${group(book.minutes)} minutes</b></div>
      <div class="kv"><span>Blended net per hour</span><b>${fmtMoney(blended)}</b></div>
      <p class="muted">Each position is capped at 0.02% of its protocol's TVL, so the book stays exitable position by position.</p>
      <div class="smallcaps" style="margin-top:6px">How the farm-now count moves with the drop share</div>
      <table class="mini"><thead><tr><th class="r">Drop share</th><th class="r">Farm-now protocols</th></tr></thead>
      <tbody>${shareStrip}</tbody></table>
      <p class="muted">At the current ${fmtPct(state.params.dropShare, 1)} share, ${list.length} protocols clear every hurdle. The count is recomputed from the same economics as the table above; move the drop-share slider to reprice the whole view.</p>
    </div>
  </div>
  <div class="panel" style="margin-top:8px"><h3>Reading the verdicts</h3>
    <p style="margin:2px 0">A protocol is <b>farm now</b> when its modelled drop covers its fees, pays at least $25 per hands-on hour, stays positive after the 4%-a-year T-bill carry hurdle, carries own-token odds of at least one half, and has a reported listing age. It is <b>marginal</b> when the drop covers fees but one hurdle fails — the table names it and by how much. It is a <b>skip</b> when the drop does not cover fees. Capital at risk is the smaller of the plan cap and 0.02% of TVL; hands-on time is 45 minutes plus 10 minutes a week. Open any protocol for its break-evens.</p>
  </div>`;
}

function ledgerView() {
  const q = state.ledgerSearch.toLowerCase();
  const list = D.ledger.filter((t) =>
    !q || t[1].toLowerCase().includes(q) || t[0].includes(q) ||
    t[4].toLowerCase().includes(q) || t[5].toLowerCase().includes(q));
  return `${headerHtml('ledger')}
  <h2 style="font-size:22px">Ledger of all ${D.ledger.length} protocols</h2>
  <p class="summaryline">Every protocol in the snapshot, with the lane it landed in and why. ${M.counts.tokenRecorded} record a token, ${M.counts.candidates} are ranked as pre-token candidates, and ${M.counts.setAside} tokenless protocols are set aside with a named reason: ${M.setAsideByReason.map(([r, n]) => `${esc(r)} ${n}`).join(' · ')}.</p>
  <div class="controls"><div><label>Search the ledger</label>
    <input type="search" id="lq" value="${esc(state.ledgerSearch)}" placeholder="name, slug, lane or reason"></div>
    <div class="muted">Showing ${list.length} of ${D.ledger.length}</div></div>
  <table><thead><tr><th>Protocol</th><th>Category</th><th class="r">TVL</th><th>Lane</th><th>Reason</th></tr></thead><tbody>
  ${list.map((t) => `<tr><td><span class="pname">${esc(t[1])}</span> <span class="pslug">${esc(t[0])}</span></td>
    <td>${esc(t[2])}</td><td class="r num">${fmtMoney(t[3])}</td><td>${esc(t[4])}</td><td>${esc(t[5])}</td></tr>`).join('')}
  </tbody></table>`;
}

function liveView() {
  const sorted = [...comps].sort((a, b) => b.mcap - a.mcap);
  return `${headerHtml('live')}
  <h2 style="font-size:22px">Live tokens: the priced comparables</h2>
  <p class="summaryline">The value model trains on ${comps.length} protocols that record an <b>own</b> token with a usable market cap, outside the bridge, liquid-staking and exchange categories whose tokens price in another regime. A protocol records an own token when it records a token and is not merely showing its brand flagship's token: a non-flagship whose symbol matches the flagship's symbol, or whose gecko id equals the flagship's, records an inherited token. Of ${M.counts.peers} peers, ${M.counts.peerTokenRecorded} record some token, ${M.counts.ownPositives} record an own token, and ${M.counts.inheritedPeers} records are inherited.</p>
  <div class="panel"><h3>Priced comparables (${comps.length})</h3>
  <table class="mini"><thead><tr><th>Protocol</th><th>Category</th><th class="r">TVL</th><th class="r">Market cap</th><th class="r">Cap / TVL</th><th class="r">Leave-one-out prediction</th><th class="r">Miss</th></tr></thead><tbody>
  ${sorted.map((c) => {
    const miss = Math.max(c.looPred, c.mcap) / Math.min(c.looPred, c.mcap);
    return `<tr><td>${esc(c.name)}</td><td>${esc(c.cat)}</td><td class="r num">${fmtMoney(c.tvl)}</td>
      <td class="r num">${fmtMoney(c.mcap)}</td><td class="r num">${(c.mcap / c.tvl).toFixed(2)}×</td>
      <td class="r num">${fmtMoney(c.looPred)}</td>
      <td class="r num">${miss.toFixed(2)}× ${c.looPred > c.mcap ? 'over' : 'under'}</td></tr>`;
  }).join('')}
  </tbody></table></div>
  <div class="two">
    <div class="panel"><h3>Inherited records excluded from the comparables (${D.inherited.length})</h3>
    <table class="mini"><thead><tr><th>Protocol</th><th>Flagship whose token it shows</th><th>Match</th></tr></thead><tbody>
    ${D.inherited.map((t) => `<tr><td>${esc(t[1])}</td><td>${esc(t[3])}</td><td>${esc(t[4])}</td></tr>`).join('')}
    </tbody></table></div>
    <div class="panel"><h3>Token-recorded protocols without a usable cap (${D.noCap.length})</h3>
    <table class="mini"><thead><tr><th>Protocol</th><th>Category</th><th class="r">TVL</th><th>Why not a comparable</th></tr></thead><tbody>
    ${D.noCap.map((t) => `<tr><td>${esc(t[1])}</td><td>${esc(t[2])}</td><td class="r num">${fmtMoney(t[3])}</td><td>${esc(t[4])}</td></tr>`).join('')}
    </tbody></table></div>
  </div>`;
}

function modelView() {
  const vPlacebo = M.valueTable.find((x) => x.term === 'placebo');
  const oPlacebo = M.oddsTable.find((x) => x.term === 'placebo');
  const chosenK = M.valueKSweep.find((x) => x.chosen);
  const chosenPen = M.oddsCatSweep.find((x) => x.chosen);
  const feeRows = Object.entries(M.fees).sort((a, b) => a[1] - b[1] || (a[0] < b[0] ? -1 : 1));
  const third = Math.ceil(feeRows.length / 4);
  const feeCol = (slice) => `<table class="mini"><thead><tr><th>Chain</th><th class="r">Fee</th></tr></thead><tbody>
    ${slice.map(([c, f]) => `<tr><td>${esc(c)}</td><td class="r num">${fmtFee(f)}</td></tr>`).join('')}</tbody></table>`;
  return `${headerHtml('model')}
  <h2 style="font-size:22px">Model and validation</h2>
  <p class="summaryline">Two models, both fitted on the snapshot's own figures and both refitted in your browser when this page loads. Terms were tested in a fixed order and kept only on out-of-sample evidence: both slug-parity folds and a walk-forward split by listing date. A value term must lower both fold errors and not worsen the walk-forward median miss by more than one percent; an odds term must lower the Brier score by at least five ten-thousandths on both folds and the walk-forward split. The name-length placebo was tested last in both models under the same rules: value placebo ${vPlacebo.verdict}, odds placebo ${oPlacebo.verdict}.</p>
  <div class="two">
    <div class="panel"><h3>Value model terms</h3>
      <p class="muted">Trained on ${M.counts.comps} own-token priced comparables. Target: log10 market cap. The size curve is an ordinary least squares fit of log cap on log TVL scaled to hundreds of millions: slope ${M.slope.toFixed(3)} ± ${M.slopeSe ? M.slopeSe.toFixed(3) : '—'} (bootstrap), a ${M.multipleAt100m.toFixed(2)}× multiple at $100 million of TVL that falls with size. The category effect is a shrunk median residual with weight n/(n+k), where k = ${chosenK.k} was chosen by evidence from the sweep below, not fixed in advance; at that k the multipliers run ${M.catEffectRange[0].toFixed(2)}× to ${M.catEffectRange[1].toFixed(2)}×. The flat baseline is a single median multiple of ${M.flatMultiple.toFixed(2)}×.</p>
      <table class="mini"><thead><tr><th>Term</th><th class="r">Fold A RMSE</th><th class="r">Fold B RMSE</th><th class="r">LOO miss</th><th class="r">Walk-fwd miss</th><th>Verdict</th></tr></thead>
      <tbody>${valueTermRows(false)}</tbody></table>
      <h3 style="margin-top:9px">Category shrinkage chosen by evidence</h3>
      <p class="muted">Four shrinkage strengths were tried. A k stays eligible while both fold errors sit within 0.01 of the best fold errors across the tried values; among the eligible, the lowest leave-one-out median miss wins, and a tie goes to the larger k. Chosen: <b>k = ${chosenK.k}</b> (leave-one-out miss ${chosenK.looMiss.toFixed(2)}×, walk-forward miss ${chosenK.wfMiss.toFixed(2)}×), giving category multipliers from ${M.catEffectRange[0].toFixed(2)}× to ${M.catEffectRange[1].toFixed(2)}×.</p>
      <table class="mini"><thead><tr><th class="r">k tried</th><th class="r">Fold A RMSE</th><th class="r">Fold B RMSE</th><th class="r">LOO miss</th><th class="r">Walk-fwd miss</th><th>Eligible</th><th>Chosen</th></tr></thead><tbody>
      ${M.valueKSweep.map((x) => `<tr><td class="r num">${x.k}</td><td class="r num">${x.foldA.toFixed(3)}</td><td class="r num">${x.foldB.toFixed(3)}</td><td class="r num">${x.looMiss.toFixed(2)}×</td><td class="r num">${x.wfMiss.toFixed(2)}×</td><td>${x.eligible ? 'yes' : 'no'}</td><td>${x.chosen ? '<b>chosen</b>' : ''}</td></tr>`).join('')}
      </tbody></table>
      <h3 style="margin-top:9px">Fitted value coefficients (bootstrap standard errors)</h3>
      <table class="mini"><thead><tr><th>Coefficient</th><th class="r">Estimate</th><th class="r">Bootstrap SE</th></tr></thead><tbody>
      ${M.valueCoefs.map((x) => `<tr><td>${esc(x.name)}</td><td class="r num">${x.coef.toFixed(3)}</td><td class="r num">${x.se === null ? '—' : x.se.toFixed(3)}</td></tr>`).join('')}
      </tbody></table>
      <h3 style="margin-top:9px">Category multipliers (shrunk median residuals)</h3>
      <div class="two">
      <table class="mini"><thead><tr><th>Highest</th><th class="r">Comps</th><th class="r">×</th></tr></thead><tbody>
      ${M.catEffects.slice(0, 7).map((x) => `<tr><td>${esc(x.cat)}</td><td class="r num">${x.comps}</td><td class="r num">${x.multiplier.toFixed(2)}×</td></tr>`).join('')}
      </tbody></table>
      <table class="mini"><thead><tr><th>Lowest</th><th class="r">Comps</th><th class="r">×</th></tr></thead><tbody>
      ${M.catEffects.slice(-7).map((x) => `<tr><td>${esc(x.cat)}</td><td class="r num">${x.comps}</td><td class="r num">${x.multiplier.toFixed(2)}×</td></tr>`).join('')}
      </tbody></table></div>
      <p class="muted">All ${M.catEffects.length} category multipliers are applied in the model; the extremes are shown. Categories with no comparable take a neutral 1.00×.</p>
      <h3 style="margin-top:9px">Band coverage, walk-forward test half</h3>
      <table class="mini"><thead><tr><th>Band</th><th class="r">Stated</th><th class="r">Measured on ${M.bandCoverage.testN} held-out caps</th></tr></thead><tbody>
        <tr><td>Inner (25th–75th residual percentiles)</td><td class="r num">50%</td><td class="r num">${fmtPct(M.bandCoverage.innerMeasured, 1)}</td></tr>
        <tr><td>Outer (10th–90th residual percentiles)</td><td class="r num">80%</td><td class="r num">${fmtPct(M.bandCoverage.outerMeasured, 1)}</td></tr>
        <tr><td>Within 3× of the model</td><td class="r num">—</td><td class="r num">${fmtPct(M.bandCoverage.within3x, 1)}</td></tr>
      </tbody></table></div>
    <div class="panel"><h3>Own-token odds terms</h3>
      <p class="muted">Peers are the ${M.counts.peers} listed protocols that pass the candidate screens or record a token; ${M.counts.ownPositives} record an own token (base rate ${fmtPct(M.counts.ownPositives / M.counts.peers, 1)}), while ${M.counts.peerTokenRecorded} record some token and ${M.counts.inheritedPeers} records are inherited. Ridge logistic regression by Newton iterations on standardized numeric features, the two parented flags, and category indicators under a joint ridge. Terms were tested in this order: age in years, bounded seven-day growth, parented with token flagship, parented with tokenless flagship, size, category, chain count, placebo. Candidates without a listing date (${rows.filter((r) => !r.ageReported).length}) carry the peer median age of ${M.medianAgeYears.toFixed(2)} years, flagged as unreported wherever they appear.</p>
      <table class="mini"><thead><tr><th>Term</th><th class="r">Brier A</th><th class="r">Brier B</th><th class="r">AUC A</th><th class="r">AUC B</th><th class="r">WF Brier</th><th class="r">WF AUC</th><th>Verdict</th></tr></thead>
      <tbody>${oddsTermRows()}</tbody></table>
      <h3 style="margin-top:9px">Category penalty sweep</h3>
      <p class="muted">At the category step the joint ridge penalty was tried at 2, 5, 10, 20 and 40. A penalty passes when it lowers the Brier score by at least five ten-thousandths on both folds and the walk-forward split; the kept penalty is the passing one with the best walk-forward Brier. ${chosenPen.passes
        ? `Chosen: <b>penalty ${chosenPen.penalty}</b> (walk-forward Brier ${chosenPen.wfBrier.toFixed(3)}).`
        : `No penalty passes — every one falls short on the walk-forward split — so the category term is rejected; penalty ${chosenPen.penalty} (walk-forward Brier ${chosenPen.wfBrier.toFixed(3)}) is the best attempt and the one shown in the term table.`}</p>
      <table class="mini"><thead><tr><th class="r">Penalty</th><th class="r">Brier A</th><th class="r">Brier B</th><th class="r">AUC A</th><th class="r">AUC B</th><th class="r">WF Brier</th><th class="r">WF AUC</th><th>Passes rule</th><th>Chosen</th></tr></thead><tbody>
      ${M.oddsCatSweep.map((x) => `<tr><td class="r num">${x.penalty}</td><td class="r num">${x.foldA.toFixed(3)}</td><td class="r num">${x.foldB.toFixed(3)}</td><td class="r num">${x.aucA.toFixed(3)}</td><td class="r num">${x.aucB.toFixed(3)}</td><td class="r num">${x.wfBrier.toFixed(3)}</td><td class="r num">${x.wfAuc.toFixed(3)}</td><td>${x.passes ? 'yes' : 'no'}</td><td>${x.chosen ? '<b>chosen</b>' : ''}</td></tr>`).join('')}
      </tbody></table>
      <h3 style="margin-top:9px">Fitted odds coefficients (bootstrap standard errors)</h3>
      <table class="mini"><thead><tr><th>Coefficient</th><th class="r">Estimate</th><th class="r">Bootstrap SE</th></tr></thead><tbody>
      ${M.oddsCoefs.filter((x) => !x.name.startsWith('category:')).map((x) => `<tr><td>${esc(x.name)}</td><td class="r num">${x.coef.toFixed(3)}</td><td class="r num">${x.se === null ? '—' : x.se.toFixed(3)}</td></tr>`).join('')}
      </tbody></table>
      <h3 style="margin-top:9px">Walk-forward calibration by predicted decile</h3>
      <table class="mini"><thead><tr><th>Decile</th><th class="r">Peers</th><th class="r">Mean predicted</th><th class="r">Observed own-token rate</th></tr></thead><tbody>
      ${M.calibration.map((x) => `<tr><td>${x.decile}</td><td class="r num">${x.n}</td><td class="r num">${fmtPct(x.meanPred, 1)}</td><td class="r num">${fmtPct(x.rate, 1)}</td></tr>`).join('')}
      </tbody></table></div>
  </div>
  <div class="two">
    <div class="panel"><h3>Age-band cohorts and parented peer rates</h3>
      <table class="mini"><thead><tr><th>No-token age band</th><th class="r">Peers</th><th class="r">Own-token rate</th></tr></thead><tbody>
      ${M.cohorts.map((x) => `<tr><td>${esc(x.band)}</td><td class="r num">${x.n}</td><td class="r num">${fmtPct(x.rate, 1)}</td></tr>`).join('')}
      </tbody></table>
      <table class="mini" style="margin-top:6px"><thead><tr><th>Peer group</th><th class="r">Peers</th><th class="r">Own-token</th><th class="r">Rate</th></tr></thead><tbody>
      ${M.parentedRates.map((x) => `<tr><td>${esc(x.group)}</td><td class="r num">${x.n}</td><td class="r num">${x.own}</td><td class="r num">${fmtPct(x.rate, 1)}</td></tr>`).join('')}
      </tbody></table>
      <p class="muted">Rank ranges and implied percentiles come from 200 seeded bootstrap refits of both models together, resampling comparables and peers with replacement; the odds refit warm-starts from the full fit and runs eight Newton iterations with standardization held at the full-peer values.</p></div>
    <div class="panel"><h3>Per-chain typical transaction fees</h3>
      <p class="muted">Ethereum three dollars; Solana twenty-five cents; common layer-two chains between forty and sixty cents; Bitcoin one dollar; other named chains between twenty cents and one dollar; any chain not named here defaults to ${fmtFee(M.defaultFee)}. Each protocol farms on its cheapest chain.</p>
      <div class="four">${feeCol(feeRows.slice(0, third))}${feeCol(feeRows.slice(third, 2 * third))}${feeCol(feeRows.slice(2 * third, 3 * third))}${feeCol(feeRows.slice(3 * third))}</div></div>
  </div>
  <div class="panel" style="padding:4px 12px"><h3>What the models cannot see</h3>
    <p style="margin:2px 0">The snapshot carries ten fields per protocol and nothing else. It does not carry DefiLlama's parent-protocol record, so the ${M.counts.offList} off-list candidates are priced through the parented step on the house watchlist's say-so, with the peer rates above as evidence. Seven-day growth is unreported for some protocols and enters as zero. Odds are the share of similar peers that record an own token, never a dated launch probability; the outer band covered ${fmtPct(M.bandCoverage.outerMeasured, 1)} of held-out caps against a stated 80%. A protocol that “records no token” may still have one its record does not carry.</p>
  </div>`;
}

function compareView() {
  const picked = state.compare.map((s) => rowBySlug.get(s)).filter(Boolean);
  if (!picked.length) {
    return `${headerHtml('compare')}<h2 style="font-size:22px">Compare</h2>
    <p class="summaryline">Tick the compare box on up to three board rows and they will stand side by side here.</p>
    <p><a href="#/board">Go to the board</a></p>`;
  }
  const col = (r) => {
    const e = econOf(r);
    const { shareBE, shareForHour } = breakEvens(r);
    const near = nearestPeers(r);
    const sameCat = near.filter((n) => n.comp.cat === r.category).length;
    const medMiss = median(near.map((n) => n.miss));
    const blocked = [];
    if (r.odds < 0.5) blocked.push('own-token odds under one half');
    if (!r.ageReported) blocked.push('listing age unreported');
    const needShare = Math.max(shareBE, shareForHour);
    return `<div class="comparecol">
      <h3><a href="#/detail/${r.slug}">${esc(r.name)}</a></h3>
      <div class="muted">rank ${r.rank} (${r.rankLo}–${r.rankHi}) · ${esc(r.category)} · ${badges(r)}</div>
      <div class="kv"><span>Implied value</span><b>${fmtMoney(r.implied)}</b></div>
      <div class="kv"><span>Inner band</span><b>${fmtMoney(r.bandInner[0])} – ${fmtMoney(r.bandInner[1])}</b></div>
      <div class="kv"><span>Outer band</span><b>${fmtMoney(r.bandOuter[0])} – ${fmtMoney(r.bandOuter[1])}</b></div>
      <div class="kv"><span>Value if it launches</span><b>${fmtMoney(r.value)}</b></div>
      <div class="kv"><span>Own-token odds</span><b>${fmtPct(r.odds, 1)}</b></div>
      <div class="kv"><span>Cohort evidence</span><b>${esc(r.cohortBand)}: ${r.cohortN} peers, ${fmtPct(r.cohortRate, 1)} own-token</b></div>
      <div class="kv"><span>Parented</span><b>${r.pt ? 'token flagship' : r.ptl ? 'tokenless flagship' : 'no'}</b></div>
      <div class="kv"><span>TVL · 7-day</span><b>${fmtMoney(r.tvl)} · ${r.change7d === null ? 'unreported' : r.change7d.toFixed(1) + '%'}</b></div>
      <div class="kv"><span>Verdict at current sliders</span><b class="${VERDICT_CLASS[e.verdict]}">${VERDICT_LABEL[e.verdict]}</b></div>
      <div class="kv"><span>At risk · drop · fees</span><b>${fmtMoney(e.atRisk)} · ${fmtMoney(e.drop)} · ${fmtFee(e.fees)}</b></div>
      <div class="kv"><span>Net of fees · after carry · per hour</span><b>${fmtMoney(e.netFees)} · ${fmtMoney(e.netAfterCarry)} · ${fmtMoney(e.netPerHour)}</b></div>
      <div class="kv"><span>Nearest priced peers</span><b>5 shown on detail, ${sameCat} same-category, median miss ${medMiss.toFixed(2)}×</b></div>
      <p style="margin:6px 0 0">${e.verdict === 'farm-now'
        ? `Already farm-now at a ${fmtPct(state.params.dropShare, 1)} drop share; it would still clear its money hurdles down to a ${fmtPct(needShare, 1)} drop share.`
        : blocked.length
        ? `No drop share alone clears every hurdle: ${blocked.join(' and ')} stand${blocked.length > 1 ? '' : 's'} in the way. The money hurdles alone would clear at a ${fmtPct(needShare, 1)} drop share.`
        : `Clears its failed hurdle at a drop share of ${fmtPct(needShare, 1)}, against ${fmtPct(state.params.dropShare, 1)} today.`}</p>
    </div>`;
  };
  return `${headerHtml('compare')}<h2 style="font-size:22px">Compare ${picked.length} protocol${picked.length > 1 ? 's' : ''}</h2>
  <p class="summaryline">Side by side at a ${fmtMoney(state.params.cap)} plan cap, a ${fmtPct(state.params.dropShare, 1)} drop share and ${state.params.weeks} weeks. Move the sliders on the board to reprice every column.</p>
  <div class="three">${picked.map(col).join('')}</div>
  <p style="margin-top:8px"><a href="#/board">Back to the board</a></p>`;
}

// ----------------------------------------------------------------- routing

function render() {
  const hash = location.hash || '#/board';
  const app = document.getElementById('app');
  if (hash.startsWith('#/detail/')) {
    app.innerHTML = detailView(decodeURIComponent(hash.slice('#/detail/'.length)));
  } else if (hash === '#/farm-now') {
    app.innerHTML = farmNowView();
    wireControls(render);
  } else if (hash === '#/ledger') {
    app.innerHTML = ledgerView();
    const el = document.getElementById('lq');
    if (el) el.addEventListener('input', () => {
      state.ledgerSearch = el.value;
      const pos = el.selectionStart;
      render();
      const again = document.getElementById('lq');
      again.focus();
      again.setSelectionRange(pos, pos);
    });
  } else if (hash === '#/live') {
    app.innerHTML = liveView();
  } else if (hash === '#/model') {
    app.innerHTML = modelView();
  } else if (hash === '#/compare') {
    app.innerHTML = compareView();
  } else {
    if (state.tier === 'farm-now' && state.sort === 'netPerHour' && hash === '#/board') {
      // arriving from the farm-now route keeps its filter until changed
    }
    app.innerHTML = boardView();
    wireControls(render);
  }
  window.scrollTo(0, 0);
}
window.addEventListener('hashchange', render);
render();

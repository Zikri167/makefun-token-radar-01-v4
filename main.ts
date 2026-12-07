// Token radar v4 entrypoint.
//
// Reads the sealed snapshot, fits the value and own-token odds models in
// lib/model.ts, ranks the 198 pre-token candidates by implied value
// (value if it launches times own-token odds), and writes the board,
// the dashboard with its embedded data script, the screenshots and the
// dossier. Every output byte is a function of the snapshot alone: no
// clock, no network, seeded randomness only.

import { cpSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { buildDossier } from './vendor/makefun-board.ts';
import {
  FARM_DEFAULTS, FEE_TABLE, DEFAULT_FEE, ageBand, boardChecksum,
  bootstrap, buildAll, farmEcon, group, median, nearestPeers,
  oddsCoefNames, recordsToken, recordsOwnToken, scoreOdds, scoreValue,
  setAsideReason,
  type BoardRow, type Built, type Snapshot,
} from './lib/model.ts';

const here = dirname(fileURLToPath(import.meta.url));

function argValue(flag: string): string | null {
  const i = process.argv.indexOf(flag);
  return i >= 0 && i + 1 < process.argv.length ? process.argv[i + 1] : null;
}

const inputPath = argValue('--input') ?? '/input/snapshot.json';
const outputDir = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

const snap = JSON.parse(readFileSync(inputPath, 'utf8')) as Snapshot;
const built: Built = buildAll(snap);

// Bootstrap rank ranges: 200 seeded refits of both models together.
// Each refit resamples the comparables and the peers, recomputes every
// candidate's implied value, and re-ranks the board, so each row
// carries the rank range and implied percentiles its evidence supports
// and each coefficient carries a bootstrap standard error.
bootstrap(built, 200);

// Lane accounting must close over the whole snapshot, and the candidate
// set must hold the watchlist entire.
const c = built.counts;
if (c.tokenRecorded + c.candidates + c.setAside !== c.total) {
  throw new Error('lane counts do not sum to the snapshot total');
}
if (c.candidates !== 198) {
  throw new Error(`candidate count ${c.candidates}, expected 198`);
}
const rowSlugs = new Set(built.rows.map((r) => r.slug));
for (const slug of snap.watchlist) {
  if (!rowSlugs.has(slug)) throw new Error(`watchlist slug missing: ${slug}`);
}

mkdirSync(outputDir, { recursive: true });

// ------------------------------------------------------------ board file

function boardRow(r: BoardRow): Record<string, unknown> {
  const econ = farmEcon(r.implied, r.tvl, r.fee, r.odds, r.ageReported,
    FARM_DEFAULTS);
  return {
    slug: r.slug,
    name: r.name,
    rank: r.rank,
    implied_value_usd: r.implied,
    farm_steps: r.steps,
    value_if_launches_usd: Math.round(r.valueIfLaunches),
    own_token_odds: Number(r.odds.toFixed(4)),
    tvl_usd: r.tvl,
    change_7d_pct: r.change7d,
    age_days: r.ageDays,
    age_reported: r.ageReported,
    category: r.category,
    chains: r.chains,
    cheapest_chain: r.chain,
    fee_per_tx_usd: r.fee,
    badge: r.badge,
    parented_token_flagship: r.parentedToken,
    parented_tokenless_flagship: r.parentedTokenless,
    category_multiplier: Number(r.catMultiplier.toFixed(4)),
    band_inner_usd: [Math.round(r.bandInner[0]), Math.round(r.bandInner[1])],
    band_outer_usd: [Math.round(r.bandOuter[0]), Math.round(r.bandOuter[1])],
    rank_range: [r.rankLo, r.rankHi],
    implied_p25_usd: Math.round(r.impP25),
    implied_p75_usd: Math.round(r.impP75),
    cohort: { band: r.cohortBand, peers: r.cohortN,
      own_token_rate: Number(r.cohortRate.toFixed(4)) },
    exit_trigger_tvl_usd: Math.round(r.exitAt),
    farm_economics: {
      at_risk_usd: Math.round(econ.atRisk),
      modelled_drop_usd: Math.round(econ.drop),
      fees_usd: Number(econ.fees.toFixed(2)),
      net_of_fees_usd: Math.round(econ.netFees),
      net_after_carry_usd: Math.round(econ.netAfterCarry),
      net_per_hour_usd: Number(econ.netPerHour.toFixed(2)),
      transactions: econ.tx,
      hands_on_minutes: econ.minutes,
      verdict: econ.verdict,
    },
    nearest_priced_peers: nearestPeers(built, r).map((n) => n.comp.p.slug),
  };
}

const board = {
  as_of: snap.as_of,
  model: 'token-radar v4: size curve and category value model, ridge own-token odds',
  rows: built.rows.map(boardRow),
};
writeFileSync(join(outputDir, 'board.json'), JSON.stringify(board, null, 1));

// ------------------------------------------------------------- dashboard

cpSync(join(here, 'dashboard'), join(outputDir, 'dashboard'),
  { recursive: true });
cpSync(join(here, 'screenshots'), join(outputDir, 'screenshots'),
  { recursive: true });

// ------------------------------------------------------------ data script

const compAgeKnown = built.comps.filter((x) => x.ageKnown).map((x) => x.age);
const compMedianAge = compAgeKnown.length ? median(compAgeKnown) : built.medianAgeYears;

const valueFinal = scoreValue(built.comps, built.valueSpec);
const catEffs = [...built.valueFit.catEff.values()];
const multipleAt100m = Math.pow(10, built.valueFit.beta[0]) / 1e8;

const tierCounts = { farmNow: 0, marginal: 0, skip: 0 };
for (const r of built.rows) {
  const e = farmEcon(r.implied, r.tvl, r.fee, r.odds, r.ageReported,
    FARM_DEFAULTS);
  if (e.verdict === 'farm-now') tierCounts.farmNow++;
  else if (e.verdict === 'marginal') tierCounts.marginal++;
  else tierCounts.skip++;
}

const totalImplied = built.rows.reduce((a, r) => a + r.implied, 0);

// Browser-refit checksum wiring: the checksum is taken over the final
// ranked rows (slug, rank, rounded implied value) exactly as the
// dashboard recomputes them after refitting both models in the
// browser, so the page's integrity strip can prove the two boards
// agree row for row.
const checksum = boardChecksum(built.rows.map((r) => ({
  slug: r.slug, rank: r.rank, implied: r.implied,
})));

const oddsFinal = scoreOdds(built.peers, built.oddsSpec);
const catEffects = [...built.valueFit.catEff.entries()]
  .map(([cat, eff]) => ({
    cat, multiplier: Number(Math.pow(10, eff).toFixed(3)),
    comps: built.comps.filter((x) => x.cat === cat).length,
  }))
  .sort((a, b) => b.multiplier - a.multiplier);

const meta = {
  asOf: snap.as_of,
  floor: snap.floor_usd,
  modelVersion: 'v4',
  counts: built.counts,
  medianAgeYears: built.medianAgeYears,
  compMedianAge,
  valueSpec: built.valueSpec,
  oddsSpec: built.oddsSpec,
  valueTable: built.valueTable,
  valueKSweep: built.valueKSweep,
  oddsTable: built.oddsTable,
  oddsCatSweep: built.oddsCatSweep,
  valueFinal,
  oddsFinal,
  catEffects,
  flatMultiple: built.flatMultiple,
  multipleAt100m,
  slope: built.valueFit.beta[1],
  slopeSe: built.slopeSe,
  valueCoefs: ['intercept', 'size slope', ...built.valueSpec.terms].map(
    (name, j) => ({ name, coef: built.valueFit.beta[j],
      se: built.valueCoefSe.get(name) ?? null })),
  oddsCoefs: oddsCoefNames(built.oddsSpec, built.oddsFit.cats).map(
    (name, j) => ({ name, coef: built.oddsFit.beta[j],
      se: built.oddsCoefSe.get(name) ?? null })),
  catEffectRange: catEffs.length
    ? [Math.pow(10, Math.min(...catEffs)), Math.pow(10, Math.max(...catEffs))]
    : [1, 1],
  bands: built.bands,
  bandCoverage: built.bandCoverage,
  calibration: built.calibration,
  cohorts: built.cohorts,
  parentedRates: built.parentedRates,
  wfOdds: built.wfOdds,
  tierCounts,
  totalImplied,
  checksum,
  fees: FEE_TABLE,
  defaultFee: DEFAULT_FEE,
  largestSetAside: [...built.setAsides]
    .sort((a, b) => b.p.tvl_usd - a.p.tvl_usd).slice(0, 8)
    .map((s) => [s.p.slug, s.p.name, s.p.tvl_usd, s.reason]),
  setAsideByReason: Object.entries(
    built.setAsides.reduce<Record<string, number>>((acc, s) => {
      acc[s.reason] = (acc[s.reason] ?? 0) + 1;
      return acc;
    }, {})),
};

const badgeCode = (b: BoardRow['badge']): number =>
  b === 'watchlist' ? 0 : b === 'off-list' ? 1 : 2;

const rowTuples = built.rows.map((r) => [
  r.slug, r.name, r.category, r.tvl, r.change7d, r.ageDays ?? -1,
  badgeCode(r.badge), r.parentedToken ? 1 : 0, r.parentedTokenless ? 1 : 0,
  r.chains, r.rankLo, r.rankHi, Math.round(r.impP25), Math.round(r.impP75),
]);

const compTuples = built.comps.map((x) => [
  x.p.slug, x.p.name, x.cat, x.p.tvl_usd, x.p.mcap_usd, x.p.change_7d,
  x.ageKnown ? Math.round(x.age * 365.25) : -1, x.p.chains.length,
  x.listed, Math.round((built.looPred.get(x.p.slug) as number)),
]);

const peerTuples = built.peers.map((x) => [
  x.p.slug, x.cat, Math.round(x.age * 365.25), x.p.tvl_usd, x.p.change_7d,
  x.pt, x.ptl, x.p.chains.length, x.placebo, x.y, x.listed,
]);

const watchSet = new Set(snap.watchlist);
const ledgerTuples = snap.protocols.map((p) => {
  let lane: string, reason: string;
  if (recordsToken(p)) {
    lane = 'token recorded';
    reason = recordsOwnToken(p, built.fams)
      ? (built.comps.some((x) => x.p.slug === p.slug)
        ? 'own token, priced comparable' : 'own token recorded')
      : 'inherited flagship token record';
  } else if (watchSet.has(p.slug)) {
    lane = 'candidate · watchlist'; reason = 'on the house watchlist';
  } else {
    const row = built.rows.find((r) => r.slug === p.slug);
    if (row) {
      lane = row.badge === 'off-list' ? 'candidate · off-list' : 'candidate · early';
      reason = row.badge === 'off-list'
        ? 'at or above the floor, house parent exclusion'
        : 'below the fifty million floor';
    } else {
      lane = 'set aside'; reason = setAsideReason(p);
    }
  }
  return [p.slug, p.name, p.category ?? 'Uncategorised', p.tvl_usd, lane, reason];
});

const inheritedTuples = built.inherited.map(({ p, flagship }) => [
  p.slug, p.name, flagship.slug, flagship.name,
  p.gecko_id !== null && p.gecko_id === flagship.gecko_id
    ? 'same gecko id' : 'same symbol',
]);

const noCapTuples = built.tokenNoCap.map(({ p, reason }) => [
  p.slug, p.name, p.category ?? 'Uncategorised', p.tvl_usd, reason,
]);

const dataScript = 'window.RADAR_DATA = ' + JSON.stringify({
  meta, rows: rowTuples, comps: compTuples, peers: peerTuples,
  ledger: ledgerTuples, inherited: inheritedTuples, noCap: noCapTuples,
}) + ';\n';
writeFileSync(join(outputDir, 'dashboard', 'data.js'), dataScript);

// ---------------------------------------------------------------- dossier

writeFileSync(join(outputDir, 'dossier.json'),
  buildDossier(outputDir, { text_max_bytes: 65536 }));

console.log(
  `token-radar v4: ${built.rows.length} rows, total implied ` +
  `$${group(totalImplied)}, checksum ${checksum}, ` +
  `tiers farm-now ${tierCounts.farmNow} marginal ${tierCounts.marginal} ` +
  `skip ${tierCounts.skip}; comps ${c.comps}, peers ${c.peers}, ` +
  `own positives ${c.ownPositives}`);
void ageBand;

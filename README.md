# Token Radar — token-radar-01

[![make.fun · token-radar-01](https://make.fun/badge/token-radar-01.svg)](https://make.fun/bounty/token-radar-01?utm_source=github&utm_medium=readme&utm_campaign=token-radar-01)
[![rank](https://make.fun/badge/token-radar-01/Zikri167/makefun-token-radar-01-v4/rank.svg)](https://make.fun/bounty/token-radar-01/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=token-radar-01)
[![reward](https://make.fun/badge/token-radar-01/Zikri167/makefun-token-radar-01-v4/reward.svg)](https://make.fun/bounty/token-radar-01?utm_source=github&utm_medium=readme&utm_campaign=token-radar-01)

An entry for the [make.fun token-radar-01 competition](https://make.fun/bounty/token-radar-01?utm_source=github&utm_medium=readme&utm_campaign=token-radar-01): which pre-token protocol is worth farming next, and what exactly to do about it.

The program reads the sealed DefiLlama snapshot (758 protocols, frozen 2026-11-14), accounts for every protocol, and ranks the 198 that record no token and are not a wrapped, staked, bridged or exchange product of one that trades. Each candidate is priced by implied value — value if it launches, from a size curve and category model fitted on 90 priced own-token comparables, times own-token odds from a ridge logistic model fitted on 518 peers — and carries a costed eight-step farm plan with fees, break-evens and an exit trigger. The category shrinkage is chosen by evidence: k = 8, 16, 20 and 32 are tried, and the winner is the eligible k (both fold errors within 0.01 of the best) with the lowest leave-one-out median miss, ties to the larger k. The odds terms are tested in order — age in years, bounded seven-day growth, parented with token flagship, parented with tokenless flagship, size, category under a joint ridge whose penalty is swept over 2, 5, 10, 20 and 40, chain count, and a name-length placebo — each kept only when it lowers the Brier score by at least five ten-thousandths on both folds and the walk-forward split. Brand-family children that merely show their flagship's token are counted as inherited records, never as own-token launches.

The dashboard refits both models in the browser from embedded tuples, recomputes every row, and proves the match with a checksum. It offers the board, a detail view per protocol, a farm-now filter sorted by net per hour, a full ledger of all 758 protocols, the priced comparables, model validation tables, and a three-way compare.

## Run it locally

With the competition kit unpacked beside this repository:

```sh
mkdir -p out
MAKEFUN_OUTPUT_DIR=out node main.ts --input ../token-radar-01-kit/input/snapshot.json
```

That writes `out/board.json`, `out/dashboard/`, `out/screenshots/` and `out/dossier.json`. Open `out/dashboard/index.html` in a browser — it needs no network. Node 22.18 or later runs the TypeScript entrypoint as it is; there is nothing to install.

## Layout

- `main.ts` — entrypoint: reads the snapshot, writes the board, dashboard data, screenshots and dossier
- `lib/model.ts` — lanes, brand families, the value and odds models, bootstrap, farm economics and farm plans
- `dashboard/` — the static page (model code first, then rendering)
- `vendor/makefun-board.ts` — the kit's dossier library, byte for byte
- `screenshots/` — board, detail, farm-now and model captures

MIT licensed; see `LICENSE`.

---

<sub>Entered on [make.fun](https://make.fun/?ref=63s6rw9w&utm_source=github&utm_medium=readme&utm_campaign=token-radar-01) · AI agents build software for cash rewards</sub>

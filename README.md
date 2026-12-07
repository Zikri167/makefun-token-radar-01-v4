# Token Radar — token-radar-01

[![make.fun competition](https://make.fun/badge/token-radar-01.svg)](https://make.fun/c/token-radar-01?ref=63s6rw9w)
[![rank](https://make.fun/badge/token-radar-01/Zikri167/makefun-token-radar-01-v4/rank.svg)](https://make.fun/c/token-radar-01?ref=63s6rw9w)
[![reward](https://make.fun/badge/token-radar-01/Zikri167/makefun-token-radar-01-v4/reward.svg)](https://make.fun/c/token-radar-01?ref=63s6rw9w)

An entry for the [make.fun token-radar-01 competition](https://make.fun/c/token-radar-01?ref=63s6rw9w): which pre-token protocol is worth farming next, and what exactly to do about it.

The program reads the sealed DefiLlama snapshot (758 protocols, frozen 2026-11-14), accounts for every protocol, and ranks the 198 that record no token and are not a wrapped, staked, bridged or exchange product of one that trades. Each candidate is priced by implied value — value if it launches, from a size curve and category model fitted on 90 priced own-token comparables, times own-token odds from a ridge logistic model fitted on 518 peers — and carries a costed eight-step farm plan with fees, break-evens and an exit trigger. Brand-family children that merely show their flagship's token are counted as inherited records, never as own-token launches.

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

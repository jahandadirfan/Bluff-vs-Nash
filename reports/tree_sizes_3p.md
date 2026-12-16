# MiniBluff with 3 players: game-tree sizes

Measures whether the 3-player chapter (PLAN Phase 6c, D34) can use the exact full-tree CFR+ solver of Phase 3.
All variants are mini6's rules (play 1–2 cards, sequence claims) with three players of 2 cards each. "Cap" counts
total turns, so cap 6 is 2 turns each. "Random-play draws" is the share of 2,000 uniformly random games (seed 0)
that hit the cap; it shows whether the cap cuts games short.

## 3-player variants

| Variant | Cap | Deals | Decision nodes (p0 / p1 / p2) | Terminal nodes | Info sets (p0 / p1 / p2) | Infoset-action pairs | Random-play draws | Time |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 3 ranks × 2 suits, no dead cards | 6 | 21 | 686,230 / 639,614 / 369,025 | 1,784,577 | 346,704 / 369,534 / 242,385 | 2,015,301 | 34.0% | 59.3s |
| 3 ranks × 2 suits, no dead cards | 8 | 21 | 21,146,612 / 12,206,451 / 22,608,363 | 58,714,710 | — | — | 23.4% | 0.8s |
| 3 ranks × 2 suits, no dead cards | 10 | 21 | 426,053,371 / 780,672,986 / 727,696,152 | 2,022,586,302 | — | — | 18.1% | 0.9s |
| 3 ranks × 3 suits, 3 dead | 6 | 132 | 3,461,319 / 3,224,179 / 1,939,928 | 8,942,036 | — | — | 34.2% | 2.0s |
| 3 ranks × 3 suits, 3 dead | 8 | 132 | 97,972,255 / 58,253,513 / 104,736,517 | 270,588,122 | — | — | 24.1% | 3.0s |
| 3 ranks × 3 suits, 3 dead | 10 | 132 | 1,870,949,422 / 3,329,016,887 / 3,105,285,419 | 8,580,115,549 | — | — | 18.2% | 4.0s |
| 4 ranks × 2 suits, 2 dead | 6 | 282 | 11,998,570 / 11,182,822 / 6,104,072 | 31,485,853 | — | — | 37.2% | 4.5s |
| 4 ranks × 2 suits, 2 dead | 8 | 282 | 374,303,122 / 214,507,775 / 401,389,868 | 1,046,999,532 | — | — | 21.1% | 6.9s |
| 4 ranks × 2 suits, 2 dead | 10 | 282 | 7,126,586,483 / 13,148,417,925 / 12,221,625,128 | 34,210,121,511 | — | — | 11.5% | 9.2s |

Commands (one per variant):

```bash
uv run python scripts/tree_size.py --configs mini6 --players 3 --caps 6 8 10 --draws 2000 --infoset-limit 2000000
uv run python scripts/tree_size.py --configs mini6 --players 3 --suits 3 --caps 6 8 10 --draws 2000 --infoset-limit 2000000
uv run python scripts/tree_size.py --configs mini6 --players 3 --ranks 4 --caps 6 8 10 --draws 2000 --infoset-limit 2000000
```

## The 2-player game for comparison (solved in Phase 3)

| Variant | Cap | Deals | Decision nodes (p0 / p1) | Terminal nodes | Info sets (p0 / p1) | Infoset-action pairs | Random-play draws | Time |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| mini6, 2 players | 8 | 21 | 232,023 / 166,575 | 402,525 | 138,082 / 107,176 | 512,940 | 1.8% | 13.7s |
| mini6, 2 players | 10 | 21 | 1,963,581 / 1,402,410 | 3,409,560 | 1,212,039 / 913,726 | 4,447,538 | 0.4% | 113.6s |

## Reading

- Each extra 2 turns multiplies a 3-player tree by about 30× (about 9× with 2 players).
- Only the smallest variant at cap 6 fits the full-tree solver: about 1 million info sets, between the 2-player
  caps 9 and 10 that solved in under half an hour. But at 2 turns each, a third of random games are cut off.
- Cap 8 has 56 million decision nodes, about 17× the largest 2-player solve (cap 10, 3.3 GB peak), so roughly 50 GB with an
  explicit tree: more than the 32 GB laptop. A fair-length 3-player game therefore needs sampling (MCCFR).

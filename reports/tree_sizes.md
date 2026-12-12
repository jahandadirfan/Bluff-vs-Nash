# MiniBluff game-tree sizes (Phase 2)

Generated with `scripts/tree_size.py`. Histories are counted exactly with memoisation. Perfect-recall information
sets are counted by enumerating every history, so only for smaller trees.

## Spec configs at the spec caps (cap and cap + 4)

| Config | Cap | Deals | Decision nodes (p0 / p1) | Terminal nodes | Info sets (p0 / p1) | Infoset-action pairs |
|---|---:|---:|---:|---:|---:|---:|
| mini6 | 8 | 21 | 232,023 / 166,575 | 402,525 | 138,082 / 107,176 | 512,940 |
| mini6 | 12 | 21 | 16,734,334 / 11,926,131 | 29,108,195 | — | — |
| mini8 | 10 | 88 | 15,597,236,421 / 6,428,479,480 | 29,730,959,634 | — | — |
| mini8 | 14 | 88 | 29,445,433,248,418 / 12,077,979,380,569 | 56,144,808,691,958 | — | — |

## Size versus turn cap (decision nodes, both players)

| Cap | mini6 | mini8 | mini10 |
|---:|---:|---:|---:|
| 2 | 401 | 5,332 | 45,447 |
| 3 | 1,617 | 41,194 | 444,491 |
| 4 | 5,257 | 285,357 | 3,888,435 |
| 5 | 16,198 | 1,886,504 | 32,721,564 |
| 6 | 47,471 | 12,181,334 | 274,743,891 |
| 7 | 137,812 | 79,001,099 | 2,353,203,049 |
| 8 | 398,598 | 513,663,218 | 20,454,140,334 |
| 9 | 1,153,316 | | |
| 10 | 3,365,991 | 22,025,715,901 | |

Each extra turn multiplies the tree by about 3×, so "cap + 4" costs roughly 100–2,000× more.

## Candidate solver targets (information sets counted)

| Config | Cap | Decision nodes | Info sets (p0 / p1) | Infoset-action pairs | Random-play draw rate |
|---|---:|---:|---:|---:|---:|
| mini6 | 8 | 398,598 | 138,082 / 107,176 | 512,940 | 2.3% |
| mini6 | 9 | 1,153,316 | 308,940 / 413,698 | 1,514,396 | — |
| mini6 | 10 | 3,365,991 | 1,212,039 / 913,726 | 4,447,538 | 0.7% |
| mini8 | 5 | 1,886,504 | 136,593 / 295,816 | 1,146,356 | 46.9% |
| mini8 | 6 | 12,181,334 | 1,870,197 / 1,250,602 | 8,744,766 | 35.7% |
| mini10 | 4 | 3,888,435 | 245,059 / 245,153 | 1,831,905 | 51.5% |

Random-play draw rates at the spec caps: mini8 cap 10 12.8%, mini10 cap 12 4.0%. A high draw rate means the cap,
not bluffing, dominates the game.

Counting mini8 cap 6 info sets took 7 minutes and 750 MB.

A rule variant with one card per play (mini8, `max_play=1`) barely helps: 8.5M decision nodes at cap 8, 130M at cap 10.

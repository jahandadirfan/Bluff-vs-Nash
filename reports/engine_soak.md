# Engine soak test (Phase 1 done-check)

`uv run python scripts/soak_engine.py --games 100000` — random vs. random, every invariant checked after every
action. Seeds 0–99,999 per config. M1 Pro, 8 workers.

| Config | Games | Failures | Wins | Draws (turn cap) | Mean turns | Decisions checked | Time |
|---|---:|---:|---:|---:|---:|---:|---:|
| mini6 | 100,000 | 0 | 97.7% | 2.3% | 3.3 | 669,290 | 3 s |
| mini8 | 100,000 | 0 | 87.0% | 13.1% | 5.9 | 1,182,440 | 5 s |
| mini10 | 100,000 | 0 | 96.1% | 3.9% | 5.4 | 1,077,596 | 5 s |
| full (4 players) | 100,000 | 0 | 76.9% | 23.1% | 129.0 | 35,466,153 | 20 min |

Note for Phase 3: under random play 13% of mini8 games hit the 10-turn cap, so the cap is not a corner case —
it will shape equilibrium strategy, which is why headline results are reported at cap and cap + 4.

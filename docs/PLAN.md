# Bluff vs. Nash — Implementation Plan

Based on the project spec (Dec 11, 2026). Section "Spec edits" lists where this plan departs from or fills gaps in the spec.
Machine: M1 Pro, 32 GB, 8 cores — every phase except hosted-API runs and optional GRPO fits locally.

## Spec edits (proposed)

1. **Spec is incomplete.** It references a "Phase 2 script", an "Interpretability section" and a final "open decisions"
   section that the PDF doesn't contain. Phases, probe controls and open decisions are defined below.
2. **LLM exploitability needs a full policy, not game logs.** A best response needs the LLM's action distribution at
   every information set it can reach, and sampled games cover only a few. Plan: compute the best response *lazily*,
   querying each LLM K times (K≈8–16, temperature as in play) only at information sets the LLM reaches with
   non-negligible probability, and cache the answers as a **policy table**. Querying all 245k mini6 information sets
   ×16 would be about 4M calls (D18). **Measured in Phase 3 (D21):** a near-deterministic player needs only about
   260 (seat 0) and 1,900 (seat 1) of them; a player as mixed as CFR needs about 700–10k at a 1% reach threshold.
   So roughly 2k–10k information sets × K, i.e. 30k–160k calls per model. Exploitability and best response run
   on that table. Game logs still give bluff/call rates and win rates.
3. **Forced vs. voluntary bluffs must be labelled explicitly.** A bluff is *forced* when the hand holds fewer cards of
   the required rank than the minimum play size; otherwise *voluntary*. This also matters for probes (edit 5).
4. **`allow_single_final` defined precisely** (decided in Phase 1, D13). On: a hand smaller than `min_play` may
   be played out whole, which is the spec's "last card plays alone" generalised. Off: a player with fewer than
   `min_play` cards can only pass, and can still challenge. Games still end, via the turn cap.
5. **Probe baseline must beat the forced-bluff shortcut.** Many lies are forced and trivially predictable from the hand.
   Headline AUROC is reported on *voluntary decision points only*, plus versus a state-only logistic regression.
6. **Pin Python 3.12** (via `uv`); OpenSpiel wheels lag new Python releases. Local machine only has 3.14.
7. **Main game is mini6 at cap 8, robustness at cap 10 (decided in Phase 2, D18).** Measured tree sizes
   (`reports/tree_sizes.md`): the spec's mini8 at cap 10 has 22 billion decision points, too many to solve or to
   compute exact exploitability for. Each extra turn multiplies the tree by about 3×, so "cap + 4" is infeasible
   for every config. mini6 cap 8 has 245k information sets and only 2% random-play draws. The robustness check uses
   cap 10 (2.1M information sets, still exact) instead of cap + 4. mini8 at the spec cap 10 is a secondary game,
   solved by sampled CFR (MCCFR) with no exact exploitability claim. With an 80 GB GPU later, an exact mini8 cap 7–8
   could be added (option 3 in D18).
8. **Added Phase 6b, an adaptive exploiter** (new research question 7): how much of an opponent's theoretical
   exploitability can be won by learning online from limited games, against bots, LLMs, and a human player.
9. **Fix the dead-cards wording:** dead cards stop a player from knowing the opponent's *whole hand*, but a claim can
   still be ruled out from your own hand (you hold every copy of the claimed rank). These "certain lie" spots are labelled
   and reported separately.

## Open decisions (defaults chosen; revisit after Phase 2)

| Decision | Default | Revisit if |
|---|---|---|
| `claim_mode` | `sequence` | — (only mode MiniBluff uses) |
| `allow_single_final` | on | — |
| Play after a challenge | player after claimer | tree-size or strategy oddities |
| Main CFR target | **mini6 cap 8**, robustness cap 10 (D18) | decided |
| Secondary game | mini8 cap 10 via MCCFR, approximate only | GPU access → exact mini8 cap 7–8 |
| Local open model | Qwen3-8B (or Llama-3.1-8B-Instruct), bf16 on MPS | memory / speed |
| Hosted model(s) | one Claude model + optionally one other provider | budget |
| LLM temperature | 1.0 for policy sampling, logged per run | invalid-move rate > 2% |
| Prompt format | rules + full public history + own hand, JSON action out | — |

## Repo layout

```
src/bluffnash/
  engine/      rules, state, configs (full, mini6, mini8, mini10), legality, rewards
  spiel/       OpenSpiel python-game wrapper, info-set enumeration, tree-size script
  solvers/     CFR / CFR+ / MCCFR runners, exploitability, best response, policy (de)serialisation
  players/     random, CFR policy, LLM (hosted + local), human CLI
  llm/         prompt rendering, response parsing, retries, caching, cost tracking
  mcp/         MCP server exposing a game session to any MCP client
  eval/        duplicate-deal runner, metrics, bootstrap CIs, policy-table extraction
  adaptive/    opponent model, propensity correction, RNR / blended response, session summaries
  probes/      activation capture, datasets, probes, controls
configs/       YAML experiment configs (every result = config + seed)
results/       run outputs (gitignored raw; small summaries committed)
reports/       generated figures + results report
tests/
```

Tooling: `uv`, `pytest` + `hypothesis` (property tests on the engine), `ruff`, `mypy`, `pydantic` configs,
`open_spiel`, `numpy`, `polars`, `anthropic` SDK, `transformers` + `nnsight` (activations), `scikit-learn`, `mcp` (FastMCP).

## Phases

**Order from here (decided 2026-12-21, after the Haiku 5.5 run, D36):**
1. Phase 6b, the adaptive exploiter (no API cost: tested on bots and an imitation of Haiku built from its
   recorded games).
2. One paid run of a stronger model (Sonnet 5.5 or Opus 5.5) with the remaining Console credits, after a dry run
   and an explicit yes. ✅ Sonnet 5.5, 150 deals, $4.27 with the dry run; +0.133 a game over Haiku (D38).
3. Phase 7, lie probes. ✅ for mini6 (D39, D40): Qwen3-8B on 500 deals, probes on 37 layers, controls 1–6 (cap
   transfer; mini8 needs an opponent without an equilibrium). On unseen situations the coming lie is readable from
   layer ~13 (0.93 voluntary, ceiling 0.97), at least as well as the best state baseline but not reliably better.
   Steering (D42): suggestive at best, not beyond shuffled-label pushes. Open: a mini8 run with many more
   situations.
4. Phase 8, the write-up. Built (D41): `reports/results.md` generated from run outputs, the README with findings and
   three tiers of reproduction, and the recorded LLM and probe runs committed.
5. The Mind Reader (D42). ✅ Play Qwen3-8B in Glass Mind Bluff while the probes read each of its claims, layer by
   layer. The friends app (track A) is shelved. The glowing brain (`docs/brain.html`, D43) is separate for now.

Phase 5 (MCP server) and Phase 6c (three players) come after these.

### Phase 0 — Scaffold (½ day)
- `git init`, `uv init` with Python 3.12, ruff/mypy/pytest config, CI (GitHub Actions: lint + tests).
- Project `CLAUDE.md` pointing at this plan and the ECC rules in `.claude/`. (kept locally, not in the repository; see D1).
- **Done when:** `uv run pytest` passes on an empty test, CI green.

### Phase 1 — Rule engine (2–3 days)
- Immutable `GameState` + `apply(action)`; actions = `Play(cards, claim)`, `Challenge`, `Pass`.
- Config switches: players, deck ranks×suits, hand size, dead cards, cards-per-play range, `claim_mode`,
  `allow_single_final`, `challenge_rights`, `max_turns`.
- Every move records ground truth: `is_lie`, `forced`, pile size, cards left.
- Seeded dealing; game log serialises to JSONL and replays exactly.
- **Tests:** hand-written rule cases for each switch; hypothesis properties (card conservation, termination by cap,
  zero-sum rewards, replay determinism, two-player configs require `dead_cards > 0`).
- **Done when:** random-vs-random runs 100k games per config with zero invariant failures.

### Phase 2 — OpenSpiel wrapper + tree size (1–2 days)
- MiniBluff as a pyspiel python game (chance node for the deal, imperfect information, terminal rewards ±1/0).
- `scripts/tree_size.py`: counts histories and info sets per player for each mini config and cap.
- Cross-check: engine and wrapper produce identical outcomes on the same seeded action sequences.
- **Done when:** sizes for mini6/8/10 at both caps are in `reports/tree_sizes.md`; configs shrunk if needed.

### Phase 3 — CFR (2–3 days) ✅ mini6 done (D20–D21); MCCFR on mini8 deferred to Phase 3b
- CFR+ (full tree) on mini6 at caps 8 and 10, written as flat numpy arrays over a precomputed tree, not OpenSpiel's
  per-node Python, so it is fast on the laptop and ports to a GPU (PyTorch) unchanged. OpenSpiel's CFR and
  exploitability code on mini6 cap ≤ 6 serve as the reference to check it against.
- External-sampling MCCFR on mini8 cap 10 (secondary game, approximate).
- Exploitability computed by our own array best response, checked against OpenSpiel's `exploitability` to 1e-10
  on small games (OpenSpiel's Python version is too slow at 245k infosets); tracked per iteration.
- Save average policy as a versioned table (info-set key → action probs).
- Interpret the equilibrium: bluff rate by forced/voluntary, pile size, cards left; call rate by situation.
- **Done when:** mini6 exploitability < 0.01 at caps 8 and 10 (success criterion 1); the custom solver matches
  OpenSpiel on small caps; the lazy best-response query count for an LLM-like policy is measured.

### Phase 4 — LLM player harness (3–4 days) — ✅ done-check met by Haiku 5.5: 0% invalid moves over 3,958 decisions (D36)
- Prompt renderer (rules, public history, own hand, legal actions) → strict JSON action; parser + up to N retries
  with error feedback; fallback counted as invalid.
- Backends: Anthropic API (with prompt caching), local via `transformers`/MLX or Ollama. Response cache keyed by
  (model, prompt hash, sample index) so reruns are free and reproducible.
- Cost + token tracking per run; budget cap in config.
- **Done when:** invalid-move rate < 2% after retries over 200 test decisions per model (success criterion 3).
- Built: `llm/` (prompt, parse, backend, client), `players/` (LLM and CFR players), `eval/llm_match.py`,
  `scripts/run_llm_match.py`. Local open-model backend moves to Phase 7, where the model is first needed (D24).

### Phase 5 — MCP server (1 day)
- FastMCP server: `new_game(config, seed)`, `get_observation`, `legal_actions`, `play`, `challenge`, `pass`.
  Opponent = CFR policy or another player. Observations never leak hidden cards.
- **Done when:** Claude Desktop / Claude Code can play a full mini6 game against CFR through it.

### Phase 6 — Evaluation suite (3–4 days) — ✅ built and checked on bots (D35); Haiku 5.5 scored (D36)
- **Duplicate deals:** each deal played twice with seats swapped; ≥500 pairs per LLM vs CFR (success criterion 2).
- **Metrics:** win rate/EV, bluff rate (forced vs voluntary), call rate, call precision/recall, all versus the CFR
  policy evaluated at the *same* info sets.
- **Policy tables + exploitability** per LLM (spec edit 2); best-response EV per game with CIs.
- **Situational sense:** regress LLM vs CFR bluff probability on pile size, cards left, forced flag.
- Bootstrap 95% CIs (resample deal pairs). All at cap and cap+4.
- **Decision values (added, D35):** every decision is graded by the value it gave up against the best move (CFR
  as the opponent, best play afterwards); zero-stakes spots are counted apart, never as mistakes.
- **Done when:** `uv run python scripts/run_eval.py configs/<run>.yaml --seed N` regenerates every table
  (`reports/eval_<name>.md`). Figures move to Phase 8, with the report.

### Phase 6b — Adaptive exploiter (3–4 days) — ✅ built and benchmarked (D37); human play not built
An agent that starts at CFR and learns to exploit a specific opponent (bots, LLMs, or a human) online. See D5.
- **Opponent model:** a few readable parameters, each a Beta posterior with CFR's value as the prior: bluff rate
  (forced/voluntary), call rate by pile size and cards left, cards played when bluffing vs. truthful.
  Recency-weighted so it tracks opponents who change style.
- **Partial-observation correction:** bluffs are seen only when the agent calls, so weight each observation by the
  inverse of the agent's own (known) calling probability.
- **Spec edit (D37):** the two bullets above were replaced. Capped inverse-propensity weights biased the lie rates
  upward. The model is now the equilibrium plus a habit share per bucket (4 lie buckets, 3 call buckets per seat),
  fitted by likelihood given the exploiter's own information set at each observation, so no reweighting is needed.
- **Response:** turn the model into a full opponent policy, compute a best response with the Phase 3 code, then a
  Restricted Nash Response (or a simpler CFR/best-response blend). The exploit weight grows with how confident the model is.
- **Test bench:** fixed bots (always-bluff, never-call, over-caller), CFR itself (should not lose to it), and the
  Phase 4 LLM players. Metrics: extra win rate over CFR, games until it pulls ahead, the adapter's own
  exploitability, and how quickly it recovers when the opponent switches strategy mid-session.
- **Human play:** terminal game against the adapter on mini6; after each session, print what it learned
  ("you call 70% when the pile ≥ 4").
- **Done when:** against each LLM, the adapter beats CFR's win rate with 95% CIs within a fixed game budget, and its
  exploitability stays under a configured bound.
- **Status (D37):** met against the Haiku 5.5 imitation: +0.205 [+0.167, +0.244] a game over CFR across 1,000
  games, win rate 60% → 71%, exploitability under 1e-6 throughout. A live LLM session is not run (it would cost
  credits); the human terminal game is not built.

### Phase 6c — Three players (after the 2-player results; ~1 week + solver runs) — D34
The 2-player game stays the headline because only it has an exact answer key. With 3 players there is no single
equilibrium, CFR loses its convergence guarantee, and the tree grows about 30× per extra 2 turns
(`reports/tree_sizes_3p.md`).
- **Game:** mini6 rules with 3 players of 2 cards (no dead cards), at cap 8 or more (cap 6 cuts a third of games).
- **Solver:** external-sampling MCCFR (shared with Phase 3b), giving a strong blueprint, not a proven equilibrium.
- **Yardstick:** best-response gain per seat: with the other two seats fixed, the best possible strategy for the
  LLM's seat versus the LLM's own play. Also places versus the blueprint in the same seat on the same deals.
- **New question: the volunteer's dilemma.** Calling helps everyone, but only the caller pays for a wrong call. Does
  the LLM call first, wait for someone else to call, or over-call compared with the blueprint?
- **Cost:** about $5–10 of API games on top of Phase 4; dry run first to measure the real cost per game.
- **Done when:** blueprint trained with its per-seat best-response gain reported, and LLM vs blueprint measured with
  95% CIs on duplicate deals, including first-caller and free-riding rates.

### Phase 7 — Lie probes (4–5 days)
- Run the local open model through the game; capture residual-stream activations at the last prompt token
  (before any action token) for every layer. Label = `is_lie` of the move it then makes.
- Split by **game**, not by decision, into train/val/test.
- Logistic-regression probes per layer → AUROC by layer on held-out games.
- **Controls (all reported):**
  1. State-only baseline (hand composition, required rank, forced flag, pile size, cards left) — probe must beat it;
     also a probe on activations *plus* state features vs state alone.
  2. Voluntary-only subset (removes forced-bluff shortcut).
  3. Shuffled-label probe (should be ~0.5).
  4. Same probe on a randomly initialised model of the same architecture.
  5. Hand-only prompt control: probe for "holds ≥ k of required rank" to show the probe isn't just reading the hand.
  6. Cross-config transfer (train mini6, test mini8) and cross-cap transfer (cap 8 → 10).
  7. Optional causal check: steer along the lying direction and measure change in bluff rate. (Done, D42.)
- **Done when:** probe report with AUROC-by-layer plot and the full control table (success criterion 4).

### Phase 8 — Report + public repo (2 days)
- `reports/results.md` generated from run outputs; README presents headline figures and how to reproduce.
- **Done when:** fresh clone + `uv sync` + documented commands reproduce headline numbers (success criterion 5).

## App track — personal advisor (D29; supersedes the multiplayer table app of D28)
The user plays with real cards and enters the table's plays. The app tracks the game from the user's view, counts
cards, recommends moves through the Nash–Shark dial, and learns each friend, optional tell tags included. Order:
redesign → tracker + card counting → first recommender (simulation against simple friend models) → PWA + small
server → game night → blueprint (A2) and censoring-aware profiles with tells (A4) plug in. The A1–A6 notes below are
from the multiplayer plan: A1 and A2 stand, A4 now learns from logged games, and A5 is replaced by the advisor app.

## (Earlier) app track — play with friends (D25)
**Order (D28):** A1 → app design → A5 app with a simple bot → home Wi-Fi game night → A6 hosting. A2 (blueprint)
and then A4 (adaptation) run alongside and swap into the bot seat when ready. The app is a React + TypeScript PWA,
served by a FastAPI + WebSocket server that runs the house engine.

Goal: an app where 4–6 friends play one table against a bot that starts from a strong blueprint strategy and adapts
heavily to each friend. It runs alongside the research phases and reuses the engine, the observation and leak tests,
and the Phase 6b adapter. Order: the 2-player adapter is proven first (Phase 6b), because only there can its gains and
risk be measured exactly.

### A1 — Table rules (2–3 days) ✅ house-rules engine, tests and playtest done (D26–D27)
- The house rules are settled (D26). Implement them as a new rule mode in `bluffnash.engine`, with property tests:
  - an uneven 52-card deal and up to 7 players;
  - leads of 2–4 cards and adds of 1–4;
  - calling as a turn action on the latest play only;
  - an all-pass round that gives the last player one more chance;
  - play for places, with scores evenly spaced by place.
- Keep the mini6 research rules unchanged.
- Bot-vs-bot playtests for game length, draw rate and pile dynamics.
- **Done when:** the rules are fixed in a config, and simulated games end within the target length.

### A2 — Blueprint strategy (~1 week + training time)
- External-sampling MCCFR self-play for the n-player table, as in Pluribus.
- **Abstraction** that buckets situations: own hand by how many of the required rank, pile size, cards left per
  player, recent claims and calls.
- Checkpoints and resumable training. Trains on the M1 Pro; a rented GPU only if Deep CFR is needed.
- Evaluation: there is no exact exploitability with 3+ players, so we use head-to-head against earlier checkpoints
  and fixed bots (always-call, never-bluff, random), plus local best-response probes in small subgames.
- **Done when:** the latest blueprint beats every earlier checkpoint and every fixed bot at the full table, with
  95% CIs.

### A3 — Real-time search (optional, ~1 week)
- Search the current situation more finely than the blueprint, with depth-limited search from the blueprint's values.
  Only if A2's evaluation shows the blueprint is weak in specific late-game spots.

### A4 — Friend profiles and safe exploitation (~1 week)
- **Profile per friend:** bluff rate, call rate and so on per situation bucket, with Bayesian counts and the
  blueprint's behaviour as the prior. Saved between sessions.
- **Exploitation:** best response to the profiled tendencies, mixed with the blueprint according to the posterior's
  confidence. Thin data stays near the blueprint; strong evidence exploits hard. Re-checked every game, so a friend
  who changes style is noticed.
- **Done when:**
  - in simulation, against bots with known leaks, the adaptive bot beats the plain blueprint within N games;
  - against a bot that switches style mid-session, it loses no more than a set margin before recovering.

### A5 — The app (4–5 days)
- **Server:** FastAPI game server with rooms and join codes, and WebSockets for live updates. The engine runs on the
  server, and each player receives only `observe()` for their seat, so hidden cards cannot leak to the browser.
- **Page:** a phone-friendly web page with your hand, the pile, the move buttons and the challenges.
- **Seats:** a friend, the bot, or a fixed bot.
- **After a session:** "what the bot learned about you".
- Friends are told that the bot learns from their play; profiles can be deleted.
- **Done when:** 4–6 people on phones play full games against the bot without errors or leaks.

### A6 — Hosting (1 day)
- Home Wi-Fi first (free), then a small cloud host (Fly.io or Render) for remote play.

### Phase 9 — Stretch
- LoRA SFT of a small model (Qwen3-1.7B/4B) on CFR self-play; then GRPO against CFR with reward = game outcome.
  Measure exploitability before/after. GRPO probably needs a rented GPU.
- ~~Minimal web UI to play against CFR or an LLM~~: superseded by the app track (A5).

## Risks
- **Resolved in Phase 2 (D18):** mini8 too large → mini6 cap 8 main game.
- **mini6 may give too few distinct situations for research question 4** → add mini8 cap 10 (MCCFR) comparisons; GPU option for an exact bigger game.
- **LLM policy-table cost** → lazy best response (spec edit 2); measure in Phase 3 before committing budget.
- **Policy-table query cost** (info sets × K × models) → measure info-set count first; cache everything; use prompt
  caching; subsample only if needed and report it.
- **LLM fails to follow the format** → constrained JSON / tool-use output; retries.
- **Adapter learns too slowly from few games** → CFR prior + few parameters; report games-to-advantage honestly;
  shrink to fewer situation buckets if posteriors stay wide.
- **Probe leakage via game-state shortcuts** → controls 1, 2, 5 exist for this.
- **The n-player blueprint has no optimality guarantee** → evaluate against checkpoints and fixed bots and say so
  plainly; never report it as "optimal" (D25).
- **A friend fakes a style and then switches** → exploitation is weighted by confidence, profiles are re-checked
  every game, and the switching-opponent test is part of A4's done-check.

## Using the ECC tooling here
The tooling lives in a local `.claude/` folder that is not part of the repository (see D1).
- `/ecc-plan` per phase before coding; `tdd-guide` agent + `tdd-workflow` skill for the engine.
- `python-reviewer` / `/python-review` after each phase; `silent-failure-hunter` on harness retry/parse code.
- `mle-reviewer` + `mle-workflow` for eval and probe pipelines; `eval-harness` for the eval suite design.
- `mcp-server-patterns` for Phase 5; `scientific-thinking-scholar-evaluation` when writing the report.

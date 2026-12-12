# Decisions & How It Works

A running log of how each part works, why it's built that way, and why each tool was picked over the alternatives.
Newest entries at the bottom.

---

## D1 — Claude Code tooling: curated ECC install (Phase 0 prep)

**What:** A hand-picked subset of everything-claude-code (ECC) is copied into `.claude/`: agents, skills, commands
and rules. See `.claude/ECC-MANIFEST.md`.

**How it works:** Claude Code reads `.claude/` in the project automatically.
- `agents/*.md` are subagents with their own prompt and tool limits. Example: `python-reviewer` reviews code but can't
  edit it.
- `skills/*/SKILL.md` are instructions loaded only when a task matches the skill's description, so they cost little
  context until used.
- `commands/*.md` become slash commands.
- `rules/**/*.md` are loaded as standing instructions. The Python rules have `paths: **/*.py` frontmatter, so they
  apply only while working on Python files.

**Why curated instead of ECC's installer:** The installer's smallest profile planned 755 files, including rules for
~20 languages. Rules load into context, so unused ones waste tokens and can give conflicting advice. A small set
fitted to Python, ML and research keeps Claude focused.

**Why no hooks:** Hooks are scripts that run automatically on events like file edits. They are powerful but opaque,
and they slow every edit. We get the same checks explicitly with `ruff`/`pytest` in CI and the review agents.

**Renames:** ECC's `/plan` and `/code-review` collided with Claude Code built-ins, so they became `/ecc-plan` and
`/ecc-code-review`.

## D2 — Python 3.12 managed by `uv`

**Why 3.12, not the installed 3.14:** OpenSpiel ships compiled C++ wheels, and those take a while to support new
Python versions. 3.12 is the safe version that every dependency we need (open_spiel, torch, transformers, nnsight)
supports.

**Why `uv` over pip+venv / poetry / conda:**
- `uv` installs the Python version itself, so no pyenv or Homebrew is needed (this Mac has neither).
- It writes a lockfile (`uv.lock`), which serves the "reproducible from config + seed" criterion: exact dependency
  versions are pinned.
- It's 10–100× faster than pip.
- Poetry doesn't manage Python versions. Conda is heavy and its solver is slow. We need no non-Python binaries beyond
  what wheels already provide.

## D3 — Measuring LLM exploitability from a policy table, not game logs

**The problem:** Exploitability = how much a *best response* wins against a strategy. Computing a best response
needs the strategy's action probabilities at **every** information set, including ones the LLM rarely reaches in
real games.

**The approach:** MiniBluff is small, so we can list every information set. We ask the LLM at each one K times and use
the action frequencies as its strategy. Then OpenSpiel's best-response code runs on that table exactly as it does on
the CFR policy, so CFR and the LLMs are measured the same way.

**Alternative rejected:** Estimating the strategy only from sampled games leaves most information sets unobserved.
Any value filled in for those (uniform, nearest neighbour) would bias the exploitability number.

## D4 — Separating forced and voluntary bluffs

A bluff is **forced** when you don't hold enough cards of the required rank, so lying is the only legal move. It is
**voluntary** when you could have told the truth. Equilibrium play differs sharply between the two. Forced lies are
also predictable from the hand alone, so lie probes are scored on voluntary decisions. Otherwise a probe could score
well just by reading "this player has no 3s".

## D5 — Adaptive exploiter: Bayesian opponent model + Restricted Nash Response (Phase 6b)

**Goal:** CFR can't be beaten on average, but it also doesn't exploit weak opponents. The adapter starts as CFR and
learns to exploit a specific opponent (a bot, an LLM, or a human) from a limited number of games.

**How it works (a loop run after each game):**
1. **Opponent model.** A few readable parameters: bluff rate (forced/voluntary), call rate by pile size and cards left,
   and cards played when bluffing vs. truthful. Each is a Beta distribution whose prior is CFR's value, so with no data
   the adapter *is* CFR. Observations update the counts, and older games count less, so it tracks opponents who change
   style.
2. **Correcting for partial observation.** An opponent's bluff is seen only when we call, so the observed bluffs are a
   biased sample shaped by our own calling policy. We know our calling probability p at each decision, so each revealed
   play is weighted by 1/p (inverse-propensity weighting). This undoes the bias.
3. **Response.** The model gives a full opponent policy; the best response to it comes from the same OpenSpiel code
   as D3. Instead of playing that best response directly, we compute a **Restricted Nash Response** (Johanson,
   Zinkevich & Bowling, 2007). It is the best strategy against an opponent assumed to follow the model with
   probability w and to play adversarially otherwise. As w goes from 0 to 1 the strategy moves from CFR (safe) to the
   pure best response (greedy). w rises as the model's posteriors narrow.

**Why this over the alternatives:**
- *Pure best response to the model:* gains the most if the model is right, but loses badly if it's wrong or the
  opponent adapts. RNR caps the downside.
- *Neural opponent model / meta-learning (as in poker-AI research):* needs thousands of games from many opponents;
  we have a handful of opponents and few games each. It's also opaque, while ours can print "you over-call on big
  piles".
- *Online RL against the opponent:* far too sample-hungry for tens of games, and exploitable while it learns.
- The chosen design reuses Phase 1–3 code (engine, OpenSpiel wrapper, best response). MiniBluff's small tree makes
  recomputing after every game cheap.

**What it adds to the research:** Exploitability (research question 3) is the most a perfect counter could win in
theory, assuming it knows the opponent's strategy exactly. The adapter measures how much of that can be won by
learning online with limited games. The gap is research question 7.

**Scope:** game actions only (no faces or voice, consistent with the spec's non-goals); a terminal game, not a web
app.

## D6 — Project skeleton: `uv` library with a `src/` layout (Phase 0)

**How it works:** `uv init --lib` created `pyproject.toml`, the single file that describes the project:
- name, Python version range, dependencies
- the build backend
- the settings for every tool (ruff, mypy, pytest, coverage)

`uv sync` reads it, creates `.venv/`, and installs exactly the versions pinned in `uv.lock`. `uv run <cmd>` runs a
command inside that environment without activating it.

**Why a `src/` layout:** the code lives in `src/bluffnash/`, not `./bluffnash/`. That way tests import the
*installed* package, not whatever is in the current folder, so a missing file or broken packaging shows up in tests
instead of only on someone else's machine.

**Why `requires-python = ">=3.12,<3.13"`:** it pins exactly one Python minor version, so the lockfile resolves once
and every machine, including CI, gets the same environment. We loosen it only when OpenSpiel ships newer wheels.

**Why install `uv` via `pip`:** this Mac has no Homebrew, and the alternative is piping a shell script from the
internet into `sh`. `pip install uv` gets the same binary from PyPI. After that, `uv python install 3.12` fetched a
standalone Python build, which leaves the system Python untouched.

**Dependencies now vs. later:** only the core (`numpy`, `pydantic`, `pyyaml`, `open_spiel`) is installed. OpenSpiel
was added on day 0 to retire the biggest platform risk early: it installs and runs on Apple Silicon with Python
3.12, as the Kuhn poker smoke test shows. Heavy packages (torch, transformers, nnsight, anthropic, mcp) come in the
phases that need them, to keep installs and CI fast.

## D7 — Quality tools: ruff, mypy (strict), pytest + hypothesis

- **ruff** (lint + format) replaces flake8, isort, black and pyupgrade with one fast tool. The rule groups chosen
  catch real bugs (`B` bugbear: mutable default arguments etc.; `F`: unused or undefined names) plus import order and
  modern 3.12 syntax. `.claude/` is excluded because ruff also formats code blocks inside Markdown, and the ECC docs
  are vendored text, not our code.
- **mypy `strict`:** every function must be typed and `Any` can't leak silently. For a rule engine this catches whole
  classes of bugs (a `None` hand, a mixed-up card/rank type) before tests even run. OpenSpiel ships no type stubs, so
  `pyspiel` is explicitly marked as untyped rather than switching checking off globally.
  *Alternative:* pyright is faster and stricter in places. mypy is the more common reviewer expectation and
  integrates with pydantic. Either would work; this is a coin-flip choice, not a strong preference.
- **pytest** with `--strict-markers --strict-config`: a typo in a marker or a config key fails loudly instead of being
  silently ignored. The `slow` marker separates long runs (CFR convergence, 100k-game soaks) from the fast loop.
- **hypothesis** (property-based testing): instead of hand-picked examples, we state invariants ("cards are never
  created or destroyed", "every game ends by the turn cap") and hypothesis generates thousands of random games trying
  to break them. When it finds one, it shrinks it to the smallest failing case. This is the strongest tool we have for
  making the rule engine trustworthy.
- **pytest-cov** with branch coverage: shows which `if` branches the tests never take, not just which lines.

## D8 — CI on GitHub Actions, macOS arm64

CI runs the same four checks you run locally (`ruff check`, `ruff format --check`, `mypy`, `pytest`) on every push and
pull request.
- `uv sync --locked` fails if `uv.lock` is out of date with `pyproject.toml`, so the lockfile can't drift.
- The runner is `macos-14` (Apple Silicon), the same platform as development, so "works on my machine" means
  "works in CI".

*Trade-off:* macOS runners are slower to start than Linux. Linux can be added as a second job later if we want
proof it runs elsewhere.

## D9 — Repo conventions: CLAUDE.md, .gitignore, results policy

- **CLAUDE.md** is read by Claude Code at the start of every session. It holds the commands and the invariants that
  must never break: one rule engine, reproducible from config + seed, no hidden-information leaks, ground-truth labels
  on every move. Putting them there means every future session follows them without being told again.
- **.gitignore** keeps raw experiment output (`results/*`), LLM response caches, activation dumps and model weights out
  of git. They're large and regenerable. Small summary tables and figures go in `reports/` and are committed.
  `.env` is ignored so API keys can't be committed by accident.
- **LICENSE:** MIT, matching `pyproject.toml`, for a public research repo. The package author field lists your name
  only, without your email, since the repo will be public.

## D10 — Cards as rank-count vectors (Phase 1)

**How it works:** a hand, the pile or a play is a tuple of counts per rank. In mini8 (ranks A, 2, 3, 4),
`(2, 1, 0, 0)` means "A A 2". Playing cards is subtraction from the hand and addition to the pile
(`cards.sub`, `cards.add`). Listing every possible play of k cards (`cards.sub_multisets`) uses
`itertools.combinations_with_replacement` over the ranks held, keeping only combinations the hand can cover.

**Why not a list of card objects with suits:** suits never matter in Bluff. With suits, "A♠ A♥" and "A♥ A♠" would be
different states that mean the same thing. That would multiply the number of states for no information, and make
the game tree CFR has to solve several times bigger. Count vectors make equivalent states identical, so they're
merged for free. They're also small, immutable and hashable, so they work as dict keys for strategy tables.

**Performance note:** the first version generated plays with a recursive Python function. Profiling showed 90% of
the time went there in the full game: a hand that picked up the pile can hold 30+ cards and thousands of possible
plays. Switching to `itertools` (written in C), and checking a single action directly instead of listing every
legal action (`is_legal`), made full-game simulation 2.5× faster. A property test checks that `is_legal` always
agrees with `legal_actions`.

## D11 — Immutable states and pure `apply(state, action) -> new_state`

**How it works:** `GameState` is a frozen dataclass. `apply` never modifies a state; it returns a new one built with
`dataclasses.replace`. A game is the sequence of states s0 → s1 → s2 …

**Why:**
- **CFR and best-response code walk the game tree:** from one state they try *every* action and recurse. With
  mutable state you'd have to undo each move exactly, which is a classic source of bugs. With immutable states you
  just keep the parent.
- **Safe to share:** players, the logger and the labeller all look at the same state object, and none of them can
  corrupt it.
- **Easy to test:** `apply` is a pure function, so a test is "this state + this action → that state".

*Cost:* copying tuples on each move is slower than mutating in place. It's negligible for MiniBluff. If CFR on mini10
needs more speed, the OpenSpiel wrapper can cache states or we can optimise the hot path. Correctness comes first.

**Every decision is an explicit action**, including "decline to challenge" and a forced pass. Nothing happens
automatically between actions. That makes the engine a textbook *extensive-form game* (a tree of decision nodes),
which is exactly what OpenSpiel expects in Phase 2. It also means every challenge decision gets logged and labelled,
which the call-rate analysis needs.

## D12 — Config as a validated pydantic model; states as plain dataclasses

- **`RulesConfig` uses pydantic**, because configs come from YAML files and users. Pydantic checks types and
  ranges (`num_players` 2–6) and runs our cross-field rules: deck large enough to deal, `min_play ≤ max_play`, and
  two-player games must have dead cards. A typo like `max_turn:` is rejected (`extra="forbid"`) instead of silently
  ignored. `get_config("mini8", max_turns=14)` re-validates the overrides. That's how the "cap + 4" robustness runs
  will be made.
- **Game states use plain frozen dataclasses**, because states are created millions of times inside game loops and
  CFR, and pydantic's validation on every construction would be slow. States are only ever built by our own
  trusted code. The deal is validated once in `new_game` (right number of cards, each rank exactly `num_suits`
  times).

## D13 — Rule decisions the spec left open

| Question | Decision | Reason |
|---|---|---|
| What does `allow_single_final=off` mean? | A player with fewer than `min_play` cards can only pass; they can still challenge | Gives the switch a real effect. "On" generalises the spec's "plays it alone" to any short hand. Games still end via the turn cap |
| Does a pass advance the sequence rank? | No | A pass makes no claim, so the next player claims the same rank |
| Which turns count toward `max_turns`? | Plays and passes. Challenge decisions aren't turns | Matches the spec's "turn" and the mini caps (8/10/12 plays) |
| same_rank: what counts as "everyone else passed"? | `num_players − 1` passes in a row since the last play | Stuck players' passes count too |
| Is a same_rank bluff "forced" if passing was possible? | No. Forced means no *honest* option, and passing is honest | Keeps "forced" meaning "lying was unavoidable" |
| Turn order and seats | Player 0 starts; seat effects are removed later by duplicate deals with seats swapped | Keeps the engine simple; fairness is handled in evaluation |

## D14 — Ground-truth labels, observations and testing strategy

**Labels** (`labels.py`): before each decision we record, from the *full* state, what the analysis needs:
- `is_lie`: any card off-rank.
- `forced`: no honest option.
- `claim_was_lie`: for challenge decisions, the truth of the claim being judged, so call accuracy can be scored.
- `certain_lie`: your own hand plus the claim size exceed the number of copies in the deck, as in "I hold both Aces
  and they claimed one". This is the calling-side version of a forced bluff.

Labels use hidden information, so they live in a separate record that's never shown to players.

**Observations** (`observation.py`) are built field by field from public state plus the viewer's own hand. The pending
claim shows how many cards and which rank, never the cards themselves. A property test moves a card between an
opponent's hand and the dead cards and checks the viewer's observation is unchanged. Any accidental leak of hidden
information fails that test.

**Testing strategy:** three layers, each catching different bugs.
1. **Hand-written scenarios** (`test_engine_rules.py`): one per rule and per config switch, written *before* the
   engine. They caught two mistakes in my own scenarios. Both times the engine was right: a player who played their
   last two cards correctly *won* rather than continuing. Writing tests first forces you to think about what should
   happen before seeing what does.
2. **Property tests with hypothesis** (`test_engine_properties.py`): random configs (2–4 players, 1–3 suits, every
   switch combination) × random games, checking invariants at every step: cards conserved, game ends by the cap,
   zero-sum rewards, deterministic replay, no information leaks, `is_legal` agrees with `legal_actions`.
3. **Soak test** (`scripts/soak_engine.py`): 100k random games per preset config across all CPU cores, with every
   invariant checked at every step. A failure prints its seed, which replays the exact game.

*Why random agents for testing:* a uniformly random player tries moves no sensible player would, such as challenging
everything, bluffing with every card, or getting stuck. That's exactly the kind of odd path where rule bugs hide.

## D15 — Phase 1 review (ECC `python-reviewer` agent)

A separate reviewer agent traced the engine against the rules. It found **no rule, information-leak, label or
determinism bugs**. It raised three low-severity hardening points, all fixed:
- `observe(state, -1)` would have silently returned the last seat's hand, because Python allows negative indexing.
  It now raises. That matters once the MCP server passes player numbers from outside.
- `play_game(initial_state=...)` now rejects a mid-game state or a config mismatch. Otherwise the log would record
  the wrong "deal".
- `label_decision` accepts the already-computed legal actions, so the game loop doesn't list them twice.

It also listed ten untested edge cases. They're now in `tests/test_engine_edge_cases.py`:
- same_rank pass counting and set-aside leader
- stuck players in same_rank
- challenge order wrapping around a 4-player table
- winning on the final turn beats a draw
- JSONL round-trip with a non-zero first player
- the invariant checker detecting deliberately broken states. A checker that can never fail proves nothing.

**Why an independent reviewer:** the same mind that wrote the code tends to repeat its own assumptions when
reviewing it. A fresh agent with only the rules and the code reads it the way a stranger would. That's the role
code review plays on a team.

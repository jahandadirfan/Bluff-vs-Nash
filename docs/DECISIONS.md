# Decisions & How It Works

A running log of how each part works, why it's built that way, and why each tool was picked over the alternatives.
Newest entries at the bottom.

---

## D1 — Claude Code tooling: curated ECC install (Phase 0 prep)

**Update (2026-12-20):** the Claude Code tooling (`.claude/` and `CLAUDE.md`) is now kept on the author's machine only. It was removed from the repository and from its history; this entry records how it was set up.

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

**Update (2026-12-24):** the check now runs on Linux (D44). This entry records the first setup.

CI runs the same four checks you run locally (`ruff check`, `ruff format --check`, `mypy`, `pytest`) on every push and
pull request.
- `uv sync --locked` fails if `uv.lock` is out of date with `pyproject.toml`, so the lockfile can't drift.
- The runner is `macos-14` (Apple Silicon), the same platform as development, so "works on my machine" means
  "works in CI".

*Trade-off:* macOS runners are slower to start than Linux. Linux can be added as a second job later if we want
proof it runs elsewhere.

## D9 — Repo conventions: CLAUDE.md, .gitignore, results policy

**Update (2026-12-20):** the Claude Code tooling (`.claude/` and `CLAUDE.md`) is now kept on the author's machine only. It was removed from the repository and from its history; this entry records how it was set up.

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

## D16 — OpenSpiel wrapper: a thin adapter over the engine (Phase 2)

**How it works:** `bluffnash/spiel/minibluff.py` registers `python_minibluff` with OpenSpiel. After
`import bluffnash.spiel`, `pyspiel.load_game("python_minibluff(config=mini8,max_turns=6)")` works like any built-in
game. Every rule decision is delegated to the engine. The wrapper translates only three things:

1. **Actions ↔ integer ids** (`ActionCodec`). OpenSpiel needs a fixed numbering of every possible action. The table
   is Challenge, Decline, Pass, then every card multiset of 1..`max_play` cards × every claimable rank. In mini8
   that's 59 ids. Ids never depend on the state, so a strategy's "action 17" means the same play everywhere.
2. **The deal ↔ one chance node.** Instead of dealing card by card, the root has one outcome per *distinct deal*
   (21 in mini6, 88 in mini8, 355 in mini10), each with its exact probability. A deal's probability is the number
   of physical card orders that produce it, divided by all orders. A test checks this against brute force over all
   720 orderings of mini6's 6 cards, using exact fractions.
3. **State ↔ information-state string,** the key CFR stores strategies under. See D17.

**Why a wrapper, not a second implementation:** two rule implementations would eventually disagree, and every
result would carry that doubt. A test plays 600 random games through OpenSpiel and replays the same actions in the
engine, checking that the final states and rewards are identical. OpenSpiel's own `random_sim_test` (its
API-contract checker) also passes.

**Why OpenSpiel at all:** it gives us tested implementations of CFR, CFR+, MCCFR, exact exploitability and best
response, plus a standard interface others can run. *Alternatives:* writing all of that ourselves would mean more
code to trust. RLCard has Bluff-like games but no exact exploitability for custom games.

**One OpenSpiel quirk:** `state.clone()` rebuilds the game object on the C++ side and drops Python attributes. So
each state carries a small immutable `GameSpec` (rules, codec, deals) that clones share. `GameState.__deepcopy__`
returns itself: states are immutable, so sharing is safe and makes cloning cheap.

## D17 — Information states need perfect recall, so they include your own hand after every step

The engine's `Observation` (current hand + public events) is *not* a valid information state for CFR. Holding
{A, A} and truthfully playing an A leaves the same current hand and public history as holding {A, 2} and playing
the 2 "as an A". But the player remembers whether they lied. Merging those two situations is *imperfect recall*,
and CFR's convergence guarantee doesn't hold under it.

`engine/infoset.py` therefore builds a string with the dealt hand, every public event, and the player's own hand
after each step whenever it changes. Hand changes reveal exactly which cards you played and what you picked up.
Example: `p0:AA2 0P1A [A2] 1D`. Tests check that:
- the honest and lying histories above give *different* information states, while their Markov observations match;
- changing only the opponent's or dead cards leaves the information state unchanged;
- cards picked up appear in the picker's information state.

**Consequence for Phase 4:** LLM prompts must include the model's own past plays (which cards it actually put
down), not just the public history. Otherwise the LLM plays an imperfect-recall game and can't be compared fairly
with CFR. The prompt builder will use `infoset.py`.

## D18 — Main game: mini6 at cap 8, robustness at cap 10 (Phase 2 measurement)

**What we measured** (`scripts/tree_size.py`, full tables in `reports/tree_sizes.md`): each extra turn multiplies the
game tree by about 3×. Every turn adds a new layer of choices (which cards, which claim, call or not) after every
earlier one, and pickups keep games going.

| Game | Decision points | Info sets | Random-play draws |
|---|---:|---:|---:|
| mini6, cap 8 | 0.4M | 245k | 2% |
| mini6, cap 10 | 3.4M | 2.1M | 0.7% |
| mini8, cap 6 | 12M | 3.1M | 36% |
| mini8, cap 10 (spec) | 22 billion | — | 13% |

**How the counting works:** counting 22 billion histories one by one would take days. But two states that differ only
in their *history* (same hands, pile, turn, claim, whose move) have identical futures. So the script counts each
distinct position's subtree once (memoisation) and multiplies up. Information sets can't be counted that way: they
depend on history by definition. So they're counted by enumerating every history, only where that's feasible.

**The options considered:**
1. **mini6 cap 8** (chosen): solves in minutes; the clock rarely decides games; a robustness cap (10) is still
   exact. Downside: a small game, with fewer distinct situations for research question 4.
2. **mini8 cap 6:** the spec's deck, but 36% of random games are draws. With 3 turns each, one pickup usually means
   you can't finish, so bluffing gets tangled up with racing the clock. No second cap is feasible (cap 7 has 79M
   decision points).
3. **Both exact:** strongest claim, most compute. Becomes realistic with an 80 GB GPU (mini8 cap 7–8 then fits in
   memory as flat arrays). Deferred, not rejected.

**What changes from the spec:**
- Main CFR target and LLM benchmark are mini6 cap 8, not mini8 cap 10.
- The robustness check is cap 10 (cap + 2), not cap + 4. Cap + 4 is 30–2,000× bigger for every config.
- mini8 cap 10 stays as a secondary game, solved with sampled CFR (MCCFR). We report its strategy and LLM
  comparisons, but no exact exploitability, which can't be computed at that size.

**Knock-on decisions:**
- **Phase 3 solver design:** CFR written as flat numpy arrays over a precomputed tree, not OpenSpiel's per-node
  Python CFR. It's 10–100× faster on the laptop, and the same array code ports to a GPU via PyTorch if we later do
  option 3. OpenSpiel's CFR and exploitability on small caps are the reference implementation it must match.
- **D3 revised:** asking an LLM 16 times at all 245k information sets would be about 4M API calls. Instead, the best
  response is computed *lazily*, querying the LLM only at information sets it reaches with real probability.
  Phase 3 measures that count using the CFR strategy as a stand-in, before any money is spent.

## D19 — Phase 2 review: checking information states exhaustively

The reviewer agent wrote its own "oracle" for what a player knows: dealt hand, public events, their own exact
actions, and the pile contents they picked up. It compared that with our information-state strings over *every*
history of four small games (up to 2.75M nodes). Result: **no collisions**, meaning two different knowledge states
never share a string; **no over-splits**, meaning one knowledge state is never split across strings; and identical
legal actions within each string, which CFR requires. It also confirmed the memoised tree counts against brute force.

**What we added in response:**
- **The oracle is now a permanent test** (`tests/test_spiel_infosets.py`) on mini6, mini8 and two same_rank configs.
  To prove it has teeth, I deliberately broke the information state by dropping the own-hand part. The test
  failed immediately with three colliding strings, and the original was restored. A test is only worth something
  if it can fail.
- **One way to extend strings** (`infoset.extend_info`), used by the OpenSpiel wrapper, the tree counter and the
  tests. Before this, the same logic was copied in three places, and the information-set counts behind D18 could
  have silently drifted from what CFR uses.
- **Tree counting moved into the package** (`bluffnash.spiel.treesize`), so tests can check it. Dead and set-aside
  cards are dropped from the memo key: they never return to play, so more positions share a subtree.
- **More tests:**
  - "10" is the only two-character rank, so a test checks that hand strings and play tokens stay unambiguous with all
    13 ranks.
  - The Markov observation doesn't leak hidden cards.
  - Deal ids are fixed (saved strategies refer to deals by id).
  - mini10 deal probabilities sum to 1.
  - OpenSpiel's own CFR+ and exploitability run on our game and improve it. This is the contract Phase 3 relies on.

**Seat asymmetry (noted for Phases 3 and 6):** player 0 always moves first, so CFR's equilibrium is two different
strategies, one per seat, and the game may favour one seat. Fair LLM-vs-CFR comparisons therefore always play each
deal twice with seats swapped (the spec's duplicate deals). Exploitability is averaged over both seats, as OpenSpiel
does.

## D20 — Our own array CFR+ instead of OpenSpiel's solver

**What it does:** `solvers/tree.py` lists every history of the game once (801k nodes for mini6 cap 8) as numpy arrays
sorted by depth: each node's parent, the (information set, action) "pair" that led to it, who moves, the payoff at
the end. Each information set's actions get consecutive pair indices, so a strategy is one flat array of
probabilities. With that layout:
- **reach probabilities** go top-down one depth level at a time (`child = parent × σ(pair)`);
- **expected values** go bottom-up (`parent += σ(pair) × child`, summed with `np.bincount`);
- a **best response** goes bottom-up too, picking per information set the action with the highest total
  counterfactual value (`np.maximum.reduceat` over each set's contiguous pairs);
- **CFR+** combines these. Per player: reaches, values, counterfactual regret per pair, floor regrets at 0, regret
  matching, and add to a linearly weighted average.

A CFR+ iteration on mini6 cap 8 takes 0.085 s (3,000 iterations in 4.3 minutes).

**Why not OpenSpiel's CFR?** OpenSpiel's Python CFR walks the tree with one Python call per node per iteration,
which would be about 100× slower here. Its C++ CFR can't see Python games. We still use OpenSpiel as the **reference**:
the tests check our game value, both best-response values and exploitability against OpenSpiel's to 1e-10 on two rule
sets, and check that CFR+ converges there too.

**Why arrays rather than a recursive solver in Python or C++?**
- Arrays keep everything in numpy, with no compiled code to maintain.
- The same code runs on a GPU by swapping numpy for torch, which keeps D18's option 3 (exact mini8 with a big GPU)
  open.
- The cost is memory: every history is stored explicitly. Cap 10 peaks at about 3.3 GB while building, which is fine
  at 32 GB.

**Why CFR+ rather than plain CFR, DCFR or MCCFR?** CFR+ is the standard full-tree solver for games this size and
converges far faster than vanilla CFR. DCFR is sometimes faster, but CFR+ already reaches exploitability 1e-6, a
thousand times below the target. MCCFR samples the tree; it is meant for trees too big to traverse, so it belongs to
mini8 (Phase 3b).

**Supporting pieces:**
- `PolicyTable` saves the strategy keyed by information-state string, so later phases and other tools don't need the
  tree.
- `provenance.py` records the git commit, dirty flag and package versions in every run.
- Cached trees store a hash of the rules code, so a rules change triggers a rebuild instead of silently reusing a
  stale tree.
- The OpenSpiel wrapper now accepts any rules as JSON (`rules=` parameter), so any rule set can be tested against
  OpenSpiel.

**Review:** the python-reviewer agent found no bugs in the maths and confirmed:
- the CFR+ accumulation order and the sign for player 1;
- the argmax edge cases;
- that each information set sits at a single depth;
- that "own reach > 0" is exactly the set of information sets a lazy best response must query.

Its should-fix items are applied:
- **Labels come from the engine only.** The tree builder computed "certain lie" itself; it now calls the engine's
  `situation_labels`, keeping one rules implementation.
- **Stale-tree check**, using the hash above.
- **Zero-sum assertion** in the tree builder.
- **Faster analysis:** reach weights are computed once per report.
- **Fast path** in `sigma_for` when the table and tree match.
- **Input validation** in the solve script.

Deferred until a run needs them: per-level pair ranges in the best response, and leaner build-time memory.

## D21 — What the mini6 equilibrium says, and what it means for measuring LLMs

**Solves** (`reports/equilibrium.md`, from `scripts/solve_cfr.py` + `scripts/analyze_equilibrium.py`):

| Cap | Information sets | CFR+ iterations | Time | Exploitability |
|---|---|---|---|---|
| 8 | 245k | 3,000 | 4.3 min | 8.7e-7 |
| 10 | 2.1M | 2,000 | 24 min | 2.0e-6 |

Both are far below the 0.01 target. Exploitability falls about 4× per doubling of iterations, the usual CFR+ rate.

**The cap doesn't matter.** Under equilibrium play no game reaches the turn cap (0.0% draws at both caps), and every
rate changes by under a percentage point from cap 8 to cap 10. The cap only trims lines that good play never
reaches. So the cap 8 solution is effectively the uncapped game, and cap 10 is our robustness check (spec edit 7).

**Moving first is worth a lot.** Seat 0 expects +1/3 per game, i.e. it wins 2/3 of games. Seat order therefore must
be balanced in every comparison: duplicate deals with seats swapped, as already planned (D19).

**How equilibrium bluffs and calls** (reach-weighted, cap 8):
- **Seat 0 almost never bluffs voluntarily (1.2%); seat 1 bluffs 15.7%.** Bluffing scales with hand size (0% with 1
  card, 6% with 2, 20% with 3). The bluffs happen when leading, on an empty pile (11%); on top of a pile they almost
  never happen.
- **Calling is frequent, about 65% of all claims.** That includes about 59% of true claims, because piles are small
  (1–3 cards), so being wrong costs little. Lies the caller's hand can't disprove are called 69–79% of the time.
- **Calls rise with the pile** (61% at 1 card, 76% at 3): the more at stake, the more claims get checked.
- **Lies your own hand proves false are called 100% by seat 0 but only about 85% by seat 1.** We checked every such
  spot: in each one, seat 0 has just played their last card and the game is lost whatever seat 1 does (value
  identical to 1e-8). CFR is indifferent there and mixes 50/50. **Consequence for Phase 6:** LLM comparisons must
  flag zero-stakes spots (where every action is worth the same), not count a "missed" call there as a mistake.

**Lazy best-response cost (revises D3).** A best response must query the measured player only at information sets
that player reaches with positive probability through its own choices. The reviewer agent confirmed this.

| Player strategy | Seat 0 | Seat 1 |
|---|---|---|
| CFR's own strategy (mixed nearly everywhere) | all 245k | all 245k |
| CFR's strategy, ignoring spots under 1% own reach | 738 | 9,585 |
| A sharpened copy (always its top action), modelling a near-deterministic LLM | 260 | 1,880 |

So measuring one LLM at K = 16 samples needs roughly 35k–165k calls for mini6 cap 8, versus 4M for the full
table. That is affordable for API models and trivial for local ones. Cap 10 needs about 3× more for the sharpened
policy (5.7k for seat 1). Skipping the under-1% spots (filling them with a default action) can shift the
measured exploitability by at most their total reach probability times the payoff range (2). Phase 6 reports the
exact and the thresholded numbers side by side.

**Not done in Phase 3:** MCCFR on mini8 at cap 10 (the approximate secondary game). It moves to its own step,
Phase 3b, since nothing before Phase 6 depends on it.

## D22 — Observations carry the player's own hand history (perfect recall in the engine)

**Problem:** D17 says an LLM must be told its own past face-down plays, or it plays a different game from CFR. But the
engine state recorded no such thing: the pile is just counts, so neither an observation nor a prompt could say "you
played A, A claiming two 2s".

**Fix:** `GameState.hand_log` keeps, per player, their hand after every change, together with how many public events
had happened. `observe()` exposes only the viewer's own log. One function (`apply`) maintains it, by comparing hands
before and after each step, so no rule branch had to change.

**Why a hand log rather than an action log?** Hand differences give both things a player remembers: what they put
down, and what they picked up. That is exactly how the CFR information state encodes private knowledge (D17), so
`infoset.information_state_from_observation` rebuilds CFR's key from an observation alone. Property tests check that
it equals the key from the full game at every step of random games, under four rule sets. This is what lets an LLM,
a human or the MCP server look up CFR's strategy.

**Leak safety:** the no-leak property tests still pass, and now include the log. The tree counter resets logs in its
memo key, since the past does not affect the future, and the tree sizes are unchanged.

## D23 — The LLM harness: prompts, answers, retries, caching and budget

**Prompt** (`llm/prompt.py`). Two parts:
- **The rules**, generated from the `RulesConfig`. They are byte-identical for every decision, so they can be
  cached and every model gets the same text.
- **The decision.** Your hand and the hand sizes, a turn-by-turn history in plain English, and a numbered list of
  legal moves. The history includes "you actually played A, A: a lie" for your own plays, and your hand after each
  pickup.

`PROMPT_VERSION` is part of every run record. Card names use plain text ("2 x A"), not symbols. Bluffs are not labelled
in the options: the model sees its cards and the claim, which is enough, and a "(bluff)" tag might nudge it.

**Answer format:** `{"choice": N}` from the numbered list.
- **Why numbered options rather than free text** ("play the 3 as an ace")? Free-text parsing would measure parsing
  skill rather than play, and legal moves in mini6 are short lists (2–5).
- **Claude** uses structured output with a fixed schema, which guarantees valid JSON. A fixed schema, rather than an
  enum of legal numbers, keeps requests identical apart from the prompt text. The range is still checked by our
  parser.
- **The parser** (`llm/parse.py`) is lenient about wrapping (code fences, a sentence before the JSON, a bare number)
  but strict about meaning: exactly one number, in range, ASCII digits only. Its error message states the fix and is
  shown to the model on a retry.

**Retries and fallbacks** (`players/llm_player.py`). Each attempt is classified:
- **`parse`:** an unreadable reply. It is retried with the parser's message, up to `max_retries`, which defaults
  to 2.
- **`refusal`, `truncated` (hit `max_tokens`) and `stopped` (any other stop reason):** not retried. They would only
  repeat, and folding them into formatting errors would hide them.

If no attempt succeeds, a seeded random legal move keeps the game going and the decision is recorded as invalid. The
invalid rate is the spec's criterion 3. Behaviour statistics (bluff and call rates) leave fallback moves out, because a
random move says nothing about the model.

**One door to the model** (`llm/client.py`):
- **Cache.** An SQLite cache keyed by the backend settings (model, effort, max_tokens, schema), the full prompts
  including any retry turns, and a sample index. Reruns are free and identical.
- **Sample index.** A repeated identical situation (common: mini6 has only 21 deals) gets the next index. Each
  encounter is therefore a fresh draw from the model, not a replay of its first answer. Without this, the first dry
  run answered 206 decisions with 94 calls, silently making the model deterministic.
- **Budget.** A hard budget in dollars is checked before each new call; cached calls are free. A run can end at most
  one call over the cap.
- **Prices.** Per-model prices are kept in code and recorded in each run.

**No refusal fallback model.** The Claude API can re-run a refused request on another model. We deliberately don't
use that: a move made by a different model would be attributed to the one under test. Refusals are counted instead.

**Matches** (`eval/llm_match.py`, `scripts/run_llm_match.py`):
- The LLM plays CFR on duplicate deals, each played from both seats. Return metrics use only complete pairs, since
  seat 0 is worth +1/3.
- Each game gets its own random stream, from (seed, deal, seat), so one game's fallbacks can't change another game's
  CFR moves.
- Every LLM decision is one JSON row with:
  - the engine's labels (lie, forced, claim truth, certain lie);
  - the outcome (retries, failure kind, the model that actually answered, tokens);
  - CFR's full action distribution for the same observation. Phase 6 analyses from these rows.
- API errors and budget stops end the run cleanly, with a summary. Existing runs are never overwritten without
  `--overwrite`.

**Review** (silent-failure-hunter agent): no information leaks and no misaligned rows. It found these, all fixed and
tested:
- refusals and truncations treated as formatting errors;
- an empty reply producing an empty assistant turn, which the API rejects;
- fallback moves counted as model behaviour;
- unpaired deals biasing returns;
- an uncaught API error losing the summary;
- runs overwritten silently;
- Unicode digits crashing the parser;
- one random stream shared across games;
- the output schema missing from the cache key.

## D24 — What Phase 4 could not measure yet

The done-check (invalid-move rate under 2% over 200 decisions per model) needs real model calls. No API credential
exists on this machine, and spending money is the user's call. A free dry run with a scripted model exercises the
whole pipeline: 204 decisions, 0 invalid, and a rerun served entirely from cache.

The local open-model backend (transformers or MLX) also needs a multi-GB model download. It moves to Phase 7, which
is the first phase that needs open-model activations. It will implement the same `Backend` interface.

## D25 — A friends app: blueprint strategy plus per-friend exploitation

**Goal (user):** an app where 4–6 friends play one table against a bot that first learns a strong general strategy,
then adapts heavily to how each friend plays.

**Why a blueprint, not "the optimal strategy":** with 2 players, CFR converges to a Nash equilibrium. No strategy beats
it on average, and we can measure how close we are exactly (D20). With 3 or more players those guarantees go away:
- there can be many equilibria;
- playing one does not protect you, because the other players' choices together can still cost you;
- the full table game is far too large to solve exactly.

The proven practical answer is Pluribus (Brown & Sandholm, 2019), which beat professionals at 6-player no-limit
hold'em. It trains a **blueprint** by MCCFR self-play on an abstracted game, then optionally refines it by real-time
search. We follow that plan:
- **Strength is measured empirically:** head-to-head against earlier checkpoints and fixed bots.
- **We never call it optimal.**

**Why MCCFR with abstraction first, not Deep CFR or reinforcement learning:**
- It reuses our CFR code and our checks (D20).
- It is interpretable: the strategy is a table of buckets we can read.
- It trains on a laptop.

Deep CFR, which uses a neural network instead of buckets, is the fallback if the abstraction loses too much. Pure
reinforcement-learning self-play (PPO and the like) has weaker convergence behaviour in imperfect-information games.

**Why adapt by "profile + confidence-weighted best response":**
- **Prior:** each friend starts as "plays like the blueprint" and moves away only as their own decisions accumulate.
  This means few games are needed, and one odd hand does not swing the bot.
- **Hedge:** exploitation is mixed with the blueprint according to the posterior's confidence. This is a practical
  form of safe exploitation (compare restricted Nash responses, Johanson et al., 2007), limiting what a friend who
  bluffs about their own style can gain.
- **Testing:** this is the Phase 6b adapter generalised to n players. It is built and measured first in the 2-player
  game, where exact exploitability shows what the adaptation gains and risks.

**Fairness:** the bot sits at the table as its own seat and sees only its own `observe()`. The server sends each
player only their own observation, so the bot wins only by reading habits, never hidden cards. It is not a coach for
one human against the others.

**Open (decided in A1):** the exact rules the group plays, and the player count (the engine caps at 6 today; 6 friends
plus the bot needs 7).

## D26 — House rules for the friends table

These are the rules as the user's group plays, settled by Q&A. The bot is trained on exactly these.

**Setup and turn order**
1. **Deal:** all 52 cards, dealt one at a time from the starter's left, so with 5–7 players some get one card more.
   No dead cards.
2. **Players:** 5–7 (4–6 friends plus the bot). A random player starts, and play goes anticlockwise.

**Rounds and plays**

3. **Leading.** The leader names any rank and plays **2–4** cards face down, claiming they are all that rank. A
   player with only 1 card cannot lead: they pass, and the lead moves on.
4. **On your turn,** when there is a stack, you do one of three things:
   - **Call bluff** on the most recent play (only that one).
   - **Add** 1–4 cards claiming the same rank ("one more", "two more" …).
   - **Pass.** The right to call moves with the turn. If the next player passes, the one after may still call the
     same play.
5. **A call.** The most recent play is turned over:
   - If any card is not the claimed rank, it was a bluff. The player who made it takes the whole stack.
   - If all the cards are true, the caller takes the whole stack.
   - Either way, the **winner of the call** leads a new round with any rank.
6. **Everyone passes.** If all other players pass back to the last player who played, that player may add more or
   pass. If they pass too, the stack is set aside out of the game, and the **next player in order** leads.

**Finishing**

7. **Going out.** A play that empties your hand can still be called:
   - If it is caught, you take the stack and keep playing.
   - If it survives, you finish. The play survives once it can no longer be called: either someone adds to the
     stack, or the round ends by passes.
   - A finished player leaves the turn order.
8. **Places.** Play continues for places until one player is left holding cards. Scores are evenly spaced by place,
   centred so the table sums to zero, and the bot maximises its expected score. So 2nd still beats 3rd. With
   n players, place k scores (n + 1 − 2k) / (n − 1): 1st gets +1, last gets −1.

**How this differs from the engine today** (A1 work; every change stays inside `bluffnash.engine`):
- **Uneven deal with no dead cards.** Today one `hand_size` is used and the rest are dead cards.
- **`num_players` up to 7.** Today the cap is 6.
- **Lead size and follow size are separate:** 2–4 to lead, 1–4 to add. Today one `min_play`/`max_play` pair is
  used.
- **Calling becomes a turn action.** It belongs to whoever's turn it is, and it targets only the latest play. Today
  there is a separate challenge phase after each play (`any` or `next_only`).
- **All-pass:** the last player gets one more chance to add, then the next player leads. Today the last player leads.
- **Play for places, with place-based scores.** Today the first player out wins, and the others share −1.
- **A finish is confirmed only when the last play can no longer be called.**

The research game (mini6, D18) keeps its rules unchanged. The house rules become a new rule mode, with property tests
for card conservation, leaks and finishing, so both games share one engine.

**What this means for the bot:**
- **Size.** With 52 cards and up to 7 players, the game is far beyond exact solving, so the blueprint must group
  similar situations (D25).
- **Calling right after passes.** Passes keep the latest play callable, so whether the next players called or passed
  is itself information. This is a key feature for friend profiles: how far round the table a bluff tends to get
  before someone calls.

## D27 — How the house rules are built (A1)

**Where:** `bluffnash.engine.house`, a sub-package of the engine.
- **Shared** with the research rules: cards, actions (`Play`, `Challenge`, `Pass`) and public events.
- **Its own:** config (`HouseRules`), state machine, observation, labels, invariants, game loop, logs and simple
  bots.

**Why not one state machine with a switch?** The house rules change the turn structure itself:
- calling is a turn action, not a separate challenge phase;
- the calling right moves along with passes;
- the last player gets an extra chance;
- play continues for places.

Folding that into `engine/state.py` would put `if house:` branches through every transition. That makes both rule
sets harder to read and test, and risks the research game, whose solved trees and results depend on it. Each rule set
is still implemented in exactly one place, which is what the "one rule engine" invariant protects.

**Research results stay valid.** `provenance.engine_fingerprint()` now skips `engine/house/`. Building the house rules
therefore does not invalidate cached mini6 game trees, while any change to the research rules still does.

**Choices the Q&A did not settle** (defaults; easy to change in `HouseRules` or `state.py`):
- **A leader with 2 or more cards must lead;** they can't pass.
- **Nobody able to lead.** If every remaining player holds fewer than 2 cards, a 1-card lead is allowed. Without this,
  two players each holding one card would pass forever.
- **Extra cards.** Dealing starts with the seat after the starter, so those seats get the extra cards (52 = 7×7 + 3).
- **Calling your own play.** The last player cannot call their own play during their extra chance.
- **Safety cap for bots:** 3,000 decisions, after which the players still in are placed by cards left, ties sharing.
  No playtest game reached it.

- **The lead after a true call on someone's last cards.** The caller takes the stack and the finisher is out, so the
  next player after the finisher leads.

**The rules have no guaranteed end.** Cards leave play only when a stack is set aside, so a game can cycle. Hypothesis
found one: 2 players, a 2-suit deck, each holding one A and one 2. Every lead is a forced bluff that the other
player's own card proves false, so it is always caught and nothing changes. With the full deck this never happened in
playtests: every game with 2–7 players played out to the last player. People break cycles naturally. For bots, the
safety cap ends such games, and MCCFR needs a finite game anyway.

**Tests:**
- **28 scenario tests,** at least one per rule in D26, plus labels, the extra chance and finishes that end the game.
- **Hypothesis property tests** over random rule sets from 2 to 7 players and decks from tiny to full, with random and
  rule-of-thumb bots. They check:
  - card conservation;
  - finished players hold nothing;
  - only the player of the callable play may be out of cards;
  - zero-sum returns;
  - `is_legal` agrees with `legal_actions`;
  - exact replay from JSON logs;
  - **no leaks.** Every card the viewer can't see (other hands, stack, set-aside) is re-dealt at random, and their
    observation must not change.

**Playtest** (`scripts/playtest_house.py`, `reports/house_playtest.md`). 300 games per table size, with rule-of-thumb
bots of mixed styles:

| Players | Median decisions | 90th percentile |
|---|---|---|
| 5 | 237 | 325 |
| 6 | 286 | 387 |
| 7 | 326 | 445 |

A decision is a play, call or pass. At a few seconds each, that is roughly 15–25 minutes a game, and no game hit the
cap. About 40% of calls caught a bluff, and a round ends by everyone passing about 8–9 times a game.

**For A2 (blueprint):** a full 7-player game takes about 0.2 s in this pure-Python engine. That is fine for the app,
but MCCFR needs millions of game traversals. A2 will need a faster path, either a vectorised or compiled state, or a
smaller training abstraction. The rules themselves stay defined here and are checked against it.

## D28 — The app is a phone web app (PWA), built before the trained bot

**Decision (user):** a Progressive Web App in React + TypeScript, served by the Python game server.

**Why a PWA over native iOS/Android apps:**
- **One codebase** runs on iPhone, Android and laptops. Friends open a link and can add it to their home screen.
- **No app store:** no review, no $99/year Apple developer fee, and updates reach everyone instantly.
- **Native stays possible:** a PWA can later be wrapped as a native app (e.g. Capacitor) if that is ever needed.

**Why React + TypeScript over Svelte or Vue:** the largest ecosystem, the strongest testing tools (Vitest, Testing
Library, Playwright for multi-phone end-to-end tests), and typed messages that mirror the server's pydantic models.

**Why the server stays Python (FastAPI + WebSockets):**
- **One rule engine:** it uses `bluffnash.engine.house` directly, so the rules exist once.
- **Live updates:** WebSockets give instant play-by-play.
- **Fairness:** the server is authoritative. Each phone receives only that seat's `observe()`, which is leak-tested
  (D27), so nobody can cheat by inspecting the page.

**Why build the app before the trained bot:**
- Friends can play weeks earlier, with a simple bot (`ThumbBot`) in the bot seat.
- Usability problems surface while they are cheap to fix.
- Every game played is stored. When per-friend adaptation (A4) is built, it starts from real data about this group
  instead of nothing.

Blueprint training (A2) runs on the laptop in parallel. The bot seat is behind one interface (`HouseAgent`), so
swapping in the trained bot changes nothing else.

## D29 — Pivot: a personal advisor app, with the Nash–Shark dial and tell tags

**Decision (user):** only the user uses the app. They play with real cards. They enter their friends' plays and
their own, the AI recommends their moves, and it tracks each friend over time. This replaces the multiplayer table app
in D28. The PWA and React + TypeScript choices still hold.

**What it means technically:**
- **No room server or friend phones.** The app sees exactly one player's information. It holds a *tracker*, which is
  that player's observation built from inputs, with the house engine checking every entry for legality.
- **Hidden cards:**
  - **Card counting:** own hand, revealed cards, and the stacks each player picked up.
  - **A particle filter:** samples of full deals that match everything entered. These give bluff probabilities and a
    basis for evaluating moves.
- **Friend profiles must handle censoring.** Whether a play was a bluff is seen only when someone calls it. Rates are
  estimated with that in mind, not just from the revealed plays.

**Nash–Shark dial:** one control from 0 (Nash) to 100 (Shark).
- **0 (Nash):** the blueprint strategy, hard to exploit.
- **100 (Shark):** best response to the friends' profiles, maximally exploiting.
- **In between:** a mixture.
- **Effective weight** = dial × the profile's confidence. With little data, even full Shark stays near Nash, so
  thin evidence can't push the user into reckless play (D25).
- **On screen:** the recommendation, the reason, and a "risk" figure: how much the move would lose if the profile is
  wrong.

**Tell tags:** optional, one tap, on any friend's play. A fixed set of behaviours people really show at a card table:

| Group | Tags |
|---|---|
| Timing | Snap play, Long pause, Recounted cards |
| Talk | Over-explains, Unusually quiet, Teasing / trash talk |
| Confidence | Overconfident, Nervous laugh, Sighs / groans |
| Eyes & hands | Avoids eye contact, Stares you down, Fidgety |

The user can also add a custom tag.

**How tags are modelled:**
- **Hierarchy:** each (friend, tag) effect on bluffing is a Bayesian log-odds term. It is shrunk toward that tag's
  effect across all friends, which in turn is shrunk toward zero. A tag means something only once the evidence says
  so, and the confidence is shown ("41 examples").
- **Untagged plays count as unknown, not as "no tag".** Tagging is optional, so a missing tag says nothing about
  behaviour.
- **Tags lock when a call is revealed.** Tags added after the reveal are kept for notes but never used for learning.
  Otherwise hindsight ("of course he looked nervous") would leak into the model.
- **Into recommendations:** tags shift the bluff probability for the current claim only by the learned amount, and
  the reason says which tag moved it.

## D30 — The tracker, and the public table split out of the house engine

**What.** `bluffnash.advisor.tracker` turns what you enter at a real table into your view of the game: the same
`HouseObservation` the engine's `observe()` gives your seat. You enter your hand once. Then:
- a friend's play is just its size and claim;
- your play is the cards you put down;
- a call needs the flipped cards (your own fill in by themselves);
- when a stack comes to you, it asks only for the cards you didn't already know.

**The engine split.** Who acts next, finishing, set-asides and the end of the game depend only on public facts. That
flow now lives in `engine/house/table.py` (a frozen `Table`). `HouseState` is the table plus where every card is, and
moves cards by following the table's events. The tracker drives the same table functions from your inputs. So the
"one rule engine" invariant holds: the rules are written once, and the app can't drift from the engine. All 33
existing house tests passed unchanged after the split.

**Why not re-run the full engine with guessed cards?** The tracker doesn't know friends' cards, and inventing them
would mix belief into bookkeeping. The tracker holds only facts. Card counting (next step, a particle filter) sits on
top and reads the tracker's `transfers` (which known cards went to whom, and how many unknown).

**Checks on input.** Entries the rules don't allow raise `InputError` with a readable reason: wrong turn, a size or
claim the rules don't allow, cards you don't hold, a fifth copy of a rank. Undo is free because every tracker is
immutable: `Session` keeps the list and drops the last one.

**Tests.**
- 10 scenario tests.
- A hypothesis replay test: simulate a game with the bots, feed one seat's view to the tracker, and require
  `tracker.observation() == observe(state, seat)` after every move. A 40-game sweep checked 14,007 moves, including
  205 pickups with unknown cards.

## D31 — Card counting: a particle filter with a play model

**What.** `bluffnash.advisor.belief` keeps 1000 particles. Each is one full guess of where every unseen card is, and
each agrees with every fact the tracker holds. It answers two questions about the play on the table:
- `p_can_be_true`: could the player have made it honestly?
- `p_lie`: is it a bluff?

The answer "certain lie" comes only from exact counting (`unseen_copies`), never from sampling. Sampled chances are
kept off 0 and 1.

**The first version was wrong, and the sweep showed it.** It treated a play's cards as a random draw from the hand,
so a claim said nothing. Claims rated under 20% likely to be honest-able came true 35% of the time, because people
claim ranks they hold. Now a `PlayModel` with three habits says how a hand leads to a claim, a play or a pass:
- `stuck_bluff`: bluffs when it can't follow honestly;
- `able_bluff`: bluffs anyway when it could play honestly;
- `able_pass`: passes even though it could follow honestly.

Each particle is weighted by how likely its hand was to do what was entered. Passing turned out to matter as much as
claiming: without it, calibration was off by 0.1 even against a bot that plays exactly by the model. `RANDOM_PLAY` is
the no-information model, and the hand-computed exact tests use it. Friend profiles (A4) will learn the three habits
per friend. Until then, everyone gets the defaults.

**How it stays exact and fast.**
- **Lazy cards.** A play's cards aren't drawn until needed. For the play that can be called, the particle still holds
  the hand it was made from, so "could it be true" and the weight of the flipped cards are exact formulas
  (hypergeometric under the model), not lucky guesses.
- **Pickups.** When you take a stack, each particle proposes who gave which of your picked-up cards and is weighted by
  that split's chance over the proposal's. This is an unbiased estimate, vectorised, and costs the same however big
  the stack is. The first version enumerated every split per particle and blew up on big stacks. One approximation
  remains: within a single stack, a friend's cards are treated as a random draw from their hand.
- **Sure cards.** Each friend has a floor of cards they surely hold, such as a stack they took with your cards in it,
  less anything they've played since. Nothing ever moves those.
- **Keeping particles varied.** Resampling makes copies, and in long games the median dropped to 105 distinct deals
  out of 1000. Duplicates now get two card swaps between friends who have nothing in the stack, which brought the
  median up to about 700. The swaps keep the sure cards and never touch the friend whose claim is on the table. The
  cost is that old evidence fades slightly, which also makes the filter forgiving of a wrong habit model.
- **Repair.** If no particle fits a reveal or a pickup, each particle tries to swap the needed cards in from other
  unknown places. A particle that can't be repaired gets zero weight. Only if none can be repaired does the app say
  "no deal fits": almost always a mistyped entry, which undo fixes.

**Why a particle filter.** Exact inference over hidden hands is hopeless at 52 cards and 4–6 players. Plain card
counting (per-rank tallies) can't use what reveals and pickups say about *who* holds what. Particles hold whole
deals, so correlations (if Maya has the 7s, Ali doesn't) come for free. They are also what the recommender needs next:
it simulates the rest of a round in sampled deals. numpy was chosen over a probabilistic-programming library because
the model is small, custom and has to update in well under 100 ms on a phone-backed server.

**Measured.**
- 60 full games (7,998 updates) at 4–6 players, every invariant checked after every update, zero failures. About
  4 ms per update on average, 86 ms at worst.
- Against a bot that plays exactly by the model, bluff odds are calibrated within 0.06 in every band (Brier 0.093 vs
  0.219 for the base rate).
- Against ThumbBot, whose habits differ, odds stay informative (Brier 0.122 vs 0.217) but over-predict bluffs. That
  gap is what friend profiles will close.

**Tests.**
- Exact hand-computed answers in a 6-card game: counting alone, a reveal, a pickup, and a claim as evidence.
- Certainty only from counting, and determinism from the seed.
- A hypothesis test of every invariant on full games with three kinds of bot.
- A slow calibration test against the model-exact bot.

## D32 — The first recommender: rollouts in sampled worlds, blended by the Nash–Shark dial

**What.** `bluffnash.advisor.recommend.recommend(tracker, belief, rng, dial=…, confidence=…)` returns every candidate
move with its value, the safe mix, the blended mix, one move drawn from it (`pick`), the best move, the effective
weight, a risk figure and the bluff chance of the play you could call. It refuses when it isn't your turn.

**How it works.**
1. **Worlds.** `belief.sample_deals` draws particles by weight and fills in the cards of plays not yet drawn;
   `sample_worlds` turns each into a full `HouseState`. A world agrees with everything you know: the hypothesis test
   checks that `observe(world, me)` equals the tracker's view and that every engine invariant holds.
2. **Candidates** (`policies.candidates`): call, pass, every honest play, and one bluff per size (as many true cards as
   possible, the rest the loneliest ranks you hold, since those are hardest to play honestly later). When leading, the
   bluff claims the rank you hold most of. This keeps the list short (median 6–7 moves) instead of every multiset.
3. **Rollouts.** Each move is played in each world, then the game runs on for a horizon (6 turns per seat), friends
   played by `ProfileBot` (exactly their `PlayModel`, now with a `call_rate` habit) and you by `SafeBot`. At the
   horizon, the engine's own turn-cap rule places the players still in by cards left, so the value is a place score
   (+1 first … −1 last) and no separate evaluation function is invented. Every move sees the same worlds and the same
   random numbers (common random numbers), so differences between moves aren't drowned by luck.
4. **The dial** (D29). `weight = dial × confidence`; `mix = (1 − weight) × safe + weight × best`. Confidence comes from
   the friend profiles (A4); until then the caller passes it.
5. **Risk.** The same rollouts with every friend played as an average player (the prior): the safe mix's value minus
   the recommended mix's, at least 0. "If Maya is really average, this costs you 0.04 of a place score." When the
   profiles equal the prior, the second pass is skipped.

**The Nash end for now** (`safe_mix`): call only at a bluff chance of 0.9 or more, play every true card you can, and
when stuck bluff one card 20% of the time, else pass. It is a placeholder for the blueprint (A2).

**Measured** (scratch scripts, 24 paired deals per row, the advisor at full Shark, 32 worlds):

| Friends | Table | Safe heuristic | Advisor | Advisor − safe (95% CI) |
|---|---|---|---|---|
| Average habits | 4 | −0.03 | +0.83 | +0.86 ± 0.28 |
| Bluff-heavy | 4 | −0.94 | +0.67 | +1.61 ± 0.19 |
| Bluff-heavy, but believed average | 4 | −0.94 | +0.61 | +1.56 ± 0.20 |
| Average habits | 6 | −0.23 | +0.80 | +1.03 ± 0.28 |

About 0.2 s per recommendation (worst seen 0.6 s) at 48 worlds.

**How to read it.** The gains are against simple bots that pick play sizes at random, so they overstate what to expect
against real friends. Two findings stand anyway. The safe heuristic is weak: it almost never calls, and bluff-heavy
friends crush it. That makes the blueprint (A2) the priority for the Nash end. And the rollouts hold up when the
profile is wrong, because card counting and the rollouts themselves still see the cards.

**Why rollouts and not a solver here.** Equilibrium search for 4–6 players with hidden hands has no guarantees and
costs far too much per move. Rollouts over particles are the standard practical answer (determinized Monte Carlo):
simple, easy to test, and they reuse the engine, so no rule is re-implemented. Their known weakness is that each world
pretends everyone sees the cards, which the short horizon and realistic friend models keep in check. The blueprint
(A2) will replace both `SafeBot` and the Nash end.

**Tests.** Rollout players only make legal moves; `table_of` rebuilds the table from any seat's view; candidates are
legal along real games; the safe mix's cases; worlds fit the facts (hypothesis); rollouts repeat with their seed; the
dial's arithmetic; dial 0 gives the safe mix and zero risk; full Shark gives the best move; the recommendation
repeats with its seed; it refuses out of turn; and it goes out when a true play empties its hand. The test-only model
bot moved into the package as `ProfileBot`, and the belief calibration test uses it.

## D33 — Glass Mind Bluff: a browser game that shows the AI thinking

**What.** A playable web game. You sit at a table with Shark (the recommender at full Shark) and characters with fixed
habits: Maya the Ghost (bluffs), Ali the Honest, Sam the Sheriff (calls) and Zoe the Wildcard. Beside you sits the
Oracle, your own AI, and its reasoning is on screen:
- a **heat map** of where it thinks every card is (card counting from your seat; your row is exact);
- a **bluff meter** that swings on every claim before anyone decides to call;
- **advice**: every candidate move with its expected place score, the safe mix, the blended mix, and the Nash–Shark
  dial, which re-blends live;
- the **X-ray** at the end: every face-down card of the game, who lied, who caught it, and what the Oracle and Shark
  believed about each play.

Run it with `uv run python -m bluffnash.web` (after `npm run build` in `web/`), then open http://localhost:8000.

**How it works.**
- `bluffnash.web.game` is the session: a frozen `GlassGame` holding the real state, an `Observer` (tracker + belief)
  for you and one for Shark, the feed of public steps, and private play records for the X-ray. Every move returns a
  new session. Randomness comes from `default_rng([seed, …, turn, …])`, so a game replays exactly.
- Each move is applied to the real state, then fed to both observers through `advisor.follow.entry_for` (moved there
  from the tests): exactly what that seat would type. So Shark plays with the same information a human would, and the
  Oracle's numbers are the same ones the friends app will show.
- `bluffnash.web.api` is FastAPI: start a game, make a move, turn the dial, open the X-ray. Games live in memory
  (single player, local). If `web/dist` exists, the server also serves the page, so one command runs everything.
- `web/` is React + TypeScript built with Vite. The browser plays the table's moves back one at a time, so each claim,
  meter swing and BLUFF/TRUE verdict lands in turn.

**No leaks, by construction and by test.** Your screen (`public_view`) reads only your tracker and belief, never the
real hands. The test resamples the hidden cards (any deal consistent with your view) and checks the screen is
identical. Showing Shark's mind live was dropped because it would leak Shark's own hand: its heat map would show the
ranks it holds by their absence elsewhere. Its beliefs appear only in the X-ray.

**Why these tools.**
- **FastAPI**: typed request and response models from pydantic (already used for config), automatic validation and
  docs, and a test client. Flask would need hand validation; Django is far more than a local game needs.
- **React + TypeScript + Vite**: the plan's PWA stack (D28), so this table, the heat map and the advice panel carry
  over to the friends app. TypeScript catches shape mismatches with the API at build time. Vite builds in under a
  second and proxies `/api` in development. No UI library: the look is custom and the page is small (74 kB gzipped).
- **HTTP request/response, not WebSockets**: only you act, and the table's moves come back with your move's response,
  so there is nothing to push.

**Measured.** Server time per move request (your move, every AI move until your turn, each with two belief
updates and Shark's recommendation, then the Oracle's advice at 32 worlds): median 0.09 s at 3 players, 0.14 s at 5,
0.21 s at 6; worst seen 0.62 s. In a played 3-player game, the X-ray showed the Oracle reading
37 of 43 plays right and Shark 49 of 55.

**Tests.** Session: the opening waits for you with advice; the heat map is exact for your row and sums to every hand
size; the screen doesn't change when the hidden cards do; the feed shows public facts only until a call; bot claims
carry the Oracle's bluff chance; bad moves get readable errors; the X-ray opens only at the end and agrees with the
feed; the dial changes the mix, not the game; same seed, same game. API: start, read back, move, readable 400s, 404,
dial, X-ray 409 before the end, input validation. CI also type-checks and builds the web app.

## D34 — Three players as a second chapter, after the 2-player results

**What.** The research question gets a 3-player chapter (PLAN Phase 6c), done after the 2-player measurement and
scoring. The 2-player game stays the headline.

**Why not 3 players from the start.**
- With 2 players, one player's gain is the other's loss. The equilibrium is a guarantee, "distance from perfect"
  (exploitability) is one number, and CFR provably converges to it, which is why mini6 solved to 2e-6 (D20).
- With 3 players there are many equilibria, playing one does not protect you if the others play another, a bad
  call by one player can hand the game to a second (kingmaking), and CFR has no convergence guarantee.
- Size (`reports/tree_sizes_3p.md`, measured with the extended `scripts/tree_size.py`): each extra 2 turns
  multiplies a 3-player tree by about 30× (9× with 2). Only cap 6, 2 turns each, fits the full-tree solver, and a
  third of random games are cut off there. Cap 8 is 56 million decision nodes, about 17× the largest 2-player solve,
  roughly 50 GB as an explicit tree on a 32 GB laptop.

**How it will work.**
- External-sampling MCCFR (shared with Phase 3b) trains a 3-player blueprint, as Pluribus did for 6-player poker.
  Sampling keeps memory to the regret tables instead of the whole tree.
- The yardstick becomes the best-response gain for one seat with the other two fixed, which is still exact to
  compute, plus places against the blueprint in the same seat on duplicate deals.
- The chapter adds a question 2 players cannot ask: calling a bluff is a public good (the volunteer's dilemma).
  Does the LLM call first, free-ride on others' calls, or over-call?

**Tools.** `scripts/tree_size.py` gained `--players/--ranks/--suits/--hand` overrides and a seeded random-play
draw rate, rather than a separate script, so 2- and 3-player sizes come from the same counting code.

## D35 — The evaluation suite: same-spot comparisons, graded decisions, lazy exploitability

**What.** Phase 6: one command scores any player against the CFR equilibrium:
`uv run python scripts/run_eval.py configs/<run>.yaml --seed N`. It writes `results/eval/<name>/metrics.json` (every
number, with config, seed and provenance) and `reports/eval_<name>.md`. It was built and checked on bots whose
answers are known before any money is spent on an LLM (`configs/eval_bots.yaml`, `reports/eval_bots_mini6_cap8.md`).

**How it works.**
- **Duplicate matches** (`eval/match.py`): every deal played twice with the seats swapped. Each of the player's
  decisions becomes a row with the engine's labels, its information state, and CFR's probabilities there. The LLM
  match (`eval/llm_match.py`) now reuses this and only adds the retry traces, so LLM and bot rows are identical.
- **Same-spot comparisons** (`eval/metrics.py`): bluff and call rates are compared with CFR's probabilities *at the
  player's own decisions*, so a difference is behaviour, not which situations each reached. Reported: voluntary bluff
  rate, calls of true claims, of lies the hand can't disprove, of lies it does disprove, call precision and recall,
  mean return and win rate.
- **Graded decisions** (`solvers/values.py`): every decision is valued as the payoff it gave up against the best move,
  with CFR as the opponent and best play by the player afterwards. The first version assumed CFR play afterwards and a
  test exposed the flaw: where the equilibrium never goes, CFR's own later moves were never optimised (they stay at
  uniform), so sound moves looked like blunders worth up to 2. The best-reply continuation comes from the existing
  best-response pass (it now also returns its per-pair totals). A *mistake* gives up more than 0.05 (2.5 points of
  winning chance). **Zero-stakes spots** (every move worth the same, D21) are counted apart: in the bot run about half
  of all decisions, a fifth of them with only one legal move, the rest in games already decided.
- **Situational sense**: least-squares slopes of (player's choice − CFR's probability) on pile size, own cards,
  opponent cards, claim size and certain lies. Zero means the player adjusts to the situation as CFR does.
- **Lazy exploitability** (`eval/exploit.py`): the tree is walked top down, and the player is asked only at
  information sets its own choices reach (D21). One history per set is replayed through the engine to get the
  observation the player would see, and the replay is checked to land in the right set. Then the exact best response
  runs on the measured strategy. Measuring CFR this way reproduces its exploitability to 1e-12.
- **Confidence intervals**: a bootstrap over deals (both seats of a deal stay together), with the same resamples for
  every metric, so differences get CIs too.

**Checked on bots** (mini6 cap 8, 500 deals, seed 0):

| Player | Mean return vs CFR | Exploitability | Value lost per decision | Info sets asked |
|---|---|---|---|---|
| CFR itself | +0.000 | 0.000 | 0.000 | full table |
| Never calls | −0.61 [−0.65, −0.56] | 0.97 | 0.31 | 374 |
| Always calls | −0.47 [−0.52, −0.43] | 0.86 | 0.22 | 24k |
| Always bluffs | −0.89 [−0.92, −0.86] | 0.97 | 0.47 | 360 |
| Uniform random | −0.73 [−0.77, −0.69] | 0.83 | 0.37 | all 245k |

CFR against itself matches CFR on every rate within about a point. Each bot shows exactly its habit (never-call:
0% calls; always-bluff: 88% bluffs when honesty was possible vs CFR's 11% at the same spots). CFR's return is exactly
0 because a near-deterministic player gets r in one seat and −r in the other on the same deal: the duplicate design
working as intended. The whole run takes 90 seconds.

**What it means for the LLM run.** The match itself is the ~$10 step. Exploitability costs more queries: a sharp
player needs a few hundred information sets, a moderately mixed one tens of thousands, each asked K times. So the
exploitability of an LLM is priced separately from a dry run before it is run, and may use a cheaper model or
`exploit_eps` to skip rare spots.

**Why these tools.** numpy only: the bootstrap is a (resamples × deals) count matrix times per-deal sums, and the
regressions are weighted least squares, so no statsmodels or scikit-learn dependency. Configs are pydantic models
(unknown keys and unknown bots are rejected), like the rules config. Figures move to Phase 8, with the report.

## D36 — Scoring recorded LLM runs, and the first model: Haiku 5.5

**What.** The evaluation suite (D35) now scores a match that was already played, with no new API calls. A player in
an eval config can be `kind: llm_run` with `run:` pointing at a match directory. `load_llm_run` reads its
`decisions.jsonl` and `games.jsonl` and rebuilds each game as a `RecordedGame`. The metrics take any game with a deal
index, a seat, its decision rows and the player's return (a small `ScoredGame` protocol), so live and recorded games
go through the same code. The match runner gained `--deals N`, which plays exactly N duplicate deals.

**How it stays honest.**
- The run's `summary.json` must record the same rules as the eval config, or loading fails: scoring a mini6 run
  against another game's equilibrium would give confident nonsense.
- A decision row with no matching game is an error, not a silent drop.
- Exploitability is reported as **not measured** for a recorded run. It needs the player asked at information sets it
  never visited, which means new calls; that is priced separately (D35).
- A test plays a match with the scripted backend, writes it to disk, loads it back, and checks the recorded scores
  equal the live ones.

**The Haiku 5.5 run** (mini6, cap 8, 500 deals from both seats, seed 0; `configs/eval_haiku55.yaml`,
`reports/eval_haiku55_mini6_cap8.md`). 1,000 games, 3,958 decisions, every answer valid on the first try. About $1.57
in all ($0.01 dry run, then $1.56 for the match), against an estimate of $1.40.

| | Haiku 5.5 | CFR | Never calls |
|---|---|---|---|
| Mean return vs CFR | −0.216 [−0.25, −0.18] | 0 | −0.61 |
| Win rate | 39% | 50% | 20% |
| Value lost per decision | 0.10 | 0 | 0.31 |
| Bluffs when honesty was possible (CFR at the same spots) | 0% (20%) | | |
| Calls a true claim (CFR) | 70% (58%) | | |
| Calls a lie it can't disprove (CFR) | 79% (70%) | | |

Haiku never lies and calls too often. It is far weaker as the second player (+0.17 as seat 0, −0.60 as seat 1). Its
bluff "situational sense" slopes only mirror CFR's, since a player that never bluffs has no adjustments of its own.

**An interruption, and why it cost nothing.** The Mac slept partway through (298 of 1,000 games), and the open API
request never returned. The run was restarted with the same command and `--overwrite`: every earlier response came
from the response cache for free, so the games replay identically and the run continued where it stopped. Two lessons:
long runs go under `caffeinate -is` (and the lid stays open on battery), and the restarted run's `summary.json` counts
only its own spend ($1.07), so the true total is the sum of both parts.

**Why this way.** Scoring from disk separates paying for a run from analysing it: metrics can change and be rerun on
the same games at no cost, and anyone can score the published run without an API key.

## D37 — The adaptive exploiter: restricted Nash responses to a learned opponent model

**What.** Phase 6b. `bluffnash.adaptive` holds a player that starts as CFR, learns how its opponent deviates from
the equilibrium, and leans on that, with a cap on how much it can be punished for being wrong. It is checked on a
test bench of bots and an imitation of Haiku 5.5. No API calls.

**The loop.** Play a game, record what the exploiter could see, and every `replan_every` games (50):
1. refit the opponent model (below);
2. for each seat, solve a **restricted Nash response** (RNR) against it;
3. check the result's exploitability exactly, and back off if it is too risky.

**Restricted Nash response** (Johanson, Zinkevich and Bowling, 2007; `adaptive/rnr.py`). CFR+ on a game where, at
the start, chance picks the opponent: with probability `weight` the fixed model, otherwise a free opponent that
learns. The exploiter must play one strategy for both, so `weight = 0` gives the equilibrium and `weight = 1` the
pure best reply to the model. In between it trades: the most it can gain from the model for a given worst case. A
best reply alone would be fragile (it can lose badly if the model is a little wrong); the RNR curve is the reason to
use this method. It is a subclass of the array CFR+ solver: `_update_regrets` was split into
`_counterfactual_values` and `_apply_regrets` so the exploiter's counterfactual values can be the weighted mix of the
two opponents, and nothing else changed. Solves are warm-started (regrets kept, average reset): 300 iterations the
first time, 60 after. On the full mini6 cap-8 tree that is about 0.1 s an iteration.

**How much to trust the model.** `weight = max_weight · n / (n + half_confidence)` per seat, with n the decayed
number of observations about the opponent in that seat (0.8 and 100 here). A new opponent meets CFR.

**The guard.** After each solve, the exploiter's exploitability in that seat (how much a perfect opponent would gain
over the equilibrium value, computed exactly with a best response) must be at most `max_exploitability` (0.05 a
game). If not, the weight halves and it re-solves, up to three times; then that seat plays CFR, and the plan records
the fallback.

**The opponent model** (`adaptive/model.py`). The game has about 120k information sets per seat, and a session sees
a few thousand decisions, so the model cannot be a full strategy learned from counts. It is the equilibrium
**plus a habit**, with seven numbers per opponent seat:
- *lies*, 4 buckets: pile empty or not × the liar holds ≤2 cards or more;
- *calls*, 3 buckets: 1, 2 or 3+ cards in the pile.

With offset d and u = tanh(d), at every information set in a bucket the opponent plays like the equilibrium,
except that a share |u| of the time it follows a fixed habit: always lie (call) when u > 0, never when u < 0. Forced
lies stay forced, and inside "lie" and "honest" the equilibrium's choice of cards is kept. All offsets 0 is CFR.

**What it learns from.** Only what the exploiter saw. The opponent's calls are always visible. Whether a claim was a
lie is visible only when the exploiter called it (the cards are turned over); declined claims teach nothing.

**How it is fitted: likelihood at the exploiter's own information sets.** The exploiter calls more where it
suspects a lie, so the claims it sees turned over are lie-heavy (about 80% lies in one test).
But it decides with its own information only, so *given its information set*, calling and the claim's truth are
independent. Each observation is therefore scored by the probability of its outcome given the information set the
exploiter was in, computed exactly on the tree: every hidden deal consistent with what it saw, weighted by chance and
by the opponent's reach under the current model. Each bucket's offset maximises the decayed log-likelihood plus a
normal prior on the offset (sd 0.5), by a grid search refined once. Old observations decay by 0.99 a game (half
weight after about 70 games), so a player who changes style is followed.

**Two designs that failed review, and why.**
1. *Reweighting by one over the call probability, with a cap.* The first model counted revealed lies weighted by
   1 / P(exploiter calls). Unbiased in theory, but the weights reach the hundreds, and capping them at 10 (needed for
   stability) brought the bias back: against CFR itself it learned a lie rate of 43% where the truth was 31%. An
   exploiter that "sees" lies that are not there over-calls and loses. The review caught this before the bench
   results were used; that run was discarded.
2. *Shifting log-odds.* The second fit tilted each information set's log-odds by the offset. Where CFR never calls
   (probability ~0), no finite shift makes it call, so an always-caller was learned as calling 78–84%, not 100%. The
   habit mixture moves every information set toward 0 or 1 by the same share, so it can represent both bots and CFR.

**Tests that hold the model to this** (`tests/test_adaptive_model.py`): what the exploiter may see; record and tree
buckets agree; no evidence gives exactly CFR; data from CFR gives back CFR's rates; an exploiter that calls almost
only suspected lies still learns CFR's true lie rates; an always-caller is learned as one; an honest player is
learned as lying less; old observations fade and are dropped.

**The Haiku imitation** (`adaptive/clone.py`). To test against something LLM-like without paying for live calls, the
Haiku 5.5 run (D36) becomes a full strategy: at each information set, the counts of its moves plus a prior from
coarser cells (call rate by certain-lie, pile and hand sizes, backing off to fewer features when a cell has fewer than
5 decisions; lie rate the same way). Decisions marked invalid are skipped. Against CFR the imitation loses 0.239 a
game, inside Haiku's measured −0.216 [−0.252, −0.180]; as seat 1 it matches exactly (−0.604).

**The bench** (`adaptive/bench.py`, `adaptive/run.py`, `configs/adaptive.yaml`). Each opponent plays 500 duplicate
deals from both seats against the exploiter, and separately against CFR on the same deals with the same per-game
random seeds, so the difference is the gain from adapting. At each replan the exact expected values (on the tree)
are recorded, so learning curves are not swamped by luck. The exploiter counts as "ahead" from the first checkpoint
after which its exact advantage stays above 0.01 for at least three checkpoints. One opponent switches style halfway
(the Haiku imitation, then always-bluff) to test forgetting. Intervals are bootstrap 95% over deals; each opponent gets
one learning session, so they cover the luck of the cards but not how a different session might have learned.

**Results** (`configs/adaptive.yaml`, seed 0, `reports/adaptive_mini6_cap8.md`; about 40 minutes on the laptop).
Gain over CFR is a game's return for the exploiter minus CFR's on the same deals, over all 1,000 games, learning
included; "at the end" is exact, from the final strategy on the tree.

| Opponent | CFR's return | Gain over CFR | Expected gain at the end | Ahead after |
|---|---:|---:|---:|---:|
| CFR | 0 | 0.000 | 0.000 | never (nothing to gain) |
| never calls | +0.63 | +0.078 [+0.054, +0.102] | +0.107 | 50 games |
| always calls | +0.51 | +0.326 [+0.289, +0.362] | +0.342 | 50 games |
| always bluffs | +0.90 | +0.018 [+0.008, +0.030] | +0.018 | 50 games |
| Haiku 5.5 imitation | +0.22 | +0.205 [+0.167, +0.244] | +0.189 | 50 games |
| Haiku imitation, then always bluffs (switch at game 500) | +0.57 | +0.089 [+0.062, +0.118] | +0.018 | 50 games, and 50 after the switch |

- Against the Haiku imitation the exploiter nearly doubles CFR's winnings (+0.22 → +0.43 a game, win rate 60% →
  71%). It adapts to Haiku's over-calling.
- After the switch the exact gain dropped to −0.002 for one replan, then recovered to always-bluff's +0.018 within 50
  games: the decay works.
- Against CFR it gains and loses nothing, as it should.

**Finding: the exploitation was free.** The guard never fired, and the exploitability at every checkpoint was
4.6e-7, the CFR policy's own approximation error. This is not a broken measurement:
- the bots themselves measure as very exploitable (always-call: 1.11 as seat 0, 0.60 as seat 1);
- a pure best reply (weight 1) to never-call or always-bluff is exploitable by 0.27–0.53, and never-call as seat 1
  at weight 0.5 by 0.18.

What happened is that MiniBluff has a large set of equilibria. CFR returns one of them; others punish these
opponents' mistakes while giving up nothing against a perfect player. Against always-call, seat 1 goes from +0.10 to
+0.78 a game without leaving the set. Trust settled near 0.5 (with decay 0.99 the evidence levels off, here at about 170 observations),
and the learned models are milder than the bots, so every response stayed inside it. The guard is still needed
for opponents that are modelled more extremely or trusted more.

**What the model got right and wrong** (the report shows learned, true and equilibrium rates side by side):
- Call habits: right direction for every opponent (always-call learned at 94–97%, the Haiku imitation's
  over-calling seen in five of six buckets). Sizes are squeezed: never-call calls certain lies only (13–34% under
  equilibrium reach), and one share per bucket shows that as 5–17% everywhere.
- Lie habits: slower and noisier, since a lie is seen only when the exploiter calls and the decay keeps about 100
  games. Some buckets barely move from the equilibrium (never-call's "empty pile, 3+ cards": true 75%, learned
  31%). For the Haiku imitation in seat 1, the model says it lies more than CFR when it lies less (73% against a true
  58%, CFR 68%). The gain against Haiku came from its calls, not its lies.
- Each opponent has one learning session, so the intervals cover the cards, not how another session might have
  learned.

**Why these tools.** RNR over a plain best reply: a best reply to an imperfect model can be heavily exploitable (0.27–0.53
here); RNR gives a controlled trade. Exact tree computations over Monte Carlo for checkpoints and exploitability: the
tree has 801k nodes and a best response is one pass over it, so there is no reason to sample. A seven-number
model over per-information-set counts: a session sees a few thousand decisions spread over 245k information sets.
Grid search over a gradient method: one parameter per bucket, and the grid cannot miss a second peak.

**Not done here.** Several seeds per opponent; live LLM opponents (the imitation stands in, at no cost); learning
the opponent's lie habits faster.

## D38 — The second model: Sonnet 5.5, compared with Haiku on the same deals

**The budget decided the size.** About $8.43 of credits remained. Repricing Haiku's recorded token counts at
Sonnet 5.5's rates (20× Haiku's) put a 500-deal match at $10–45, depending on how long Sonnet thinks. Output tokens are
about 90% of the cost and can't be known without asking the model. So a 27-move dry run came first ($0.11): Sonnet
wrote about 330 output tokens a move, against Haiku's 645 on the same games. That gave about $4.80 for 150 deals,
run with `--budget 6` as a hard stop. Effort was set to `medium`, Haiku 5.5's default, so the two models think at the
same setting (Sonnet 5.5's default is `high`).

**The run** (`results/llm/sonnet55_mini6_cap8`, `configs/eval_sonnet55.yaml`, `reports/eval_sonnet55_mini6_cap8.md`).
150 deals from both seats, 300 games, 1,190 decisions, $4.16 (plus $0.11 for the dry run). One answer was cut off at
the 16k-token limit and replaced by a random legal move (invalid rate 0.08%); no refusals, no parse failures. About
$4.16 of credits remain.

**A loader fix, found by this comparison.** The eval config's `deals` was ignored for recorded runs: a run was scored
on all its games. Scoring Haiku (500 deals) beside Sonnet (150) under `deals: 150` silently used all 500 of Haiku's,
while the report said 150. `load_llm_run` now takes `deals` and keeps the first that many, refusing a run with fewer
complete deals. This is sound because every run draws its deals from one seeded sequence (checked: all 300 Sonnet
games have exactly the hands, dead cards and first player of Haiku's games with the same index). The test that had
encoded the old behaviour (10 deals asked, 120 scored) now expects 10.

**Results, same 150 deals** (95% intervals, bootstrap over deals):

| | Sonnet 5.5 | Haiku 5.5 | CFR at the same spots |
|---|---:|---:|---:|
| Mean return vs CFR | −0.093 [−0.147, −0.047] | −0.227 [−0.300, −0.160] | 0 |
| As seat 0 / seat 1 | +0.31 / −0.49 | +0.12 / −0.57 | |
| Win rate | 45% | 38% | 50% |
| Value lost per decision | 0.049 | 0.099 | 0 |
| Mistakes (> 0.05 lost) | 6.2% | 11.7% | 0 |
| Bluffs when honesty was possible | 1.5% | 0% | 16–22% |
| Calls a true claim | 71% | 69% | 54–55% |
| Calls a lie it can't disprove | 90% | 81% | 71–73% |

- **Sonnet is better: +0.133 a game over Haiku [+0.070, +0.200]**, paired by deal. The CFR opponent's random draws
  are seeded per game, so the two runs play identical games until a model chooses differently: 133 of 300 games are
  identical move for move, 121 of 150 deals ended the same in both seats, and the whole difference comes from the
  other 29.
- **Same style, fewer errors.** Like Haiku, Sonnet almost never bluffs (6 bluffs in 396 chances) and calls too often.
  It halves Haiku's value lost per decision; most of its gain is as the first player (+0.31 against +0.12).
- **It does adjust to the pile, too much.** Its excess calling rises 11 points per extra card in the pile (Haiku's
  barely moves): it recognises that big piles matter but over-corrects. As with Haiku, the bluff "situational" slopes
  of a player that hardly bluffs mostly mirror CFR's own adjustments.
- Neither model's exploitability is measured: that needs new calls at unvisited information sets (D35, D36).

**What this says about the research question so far.** Both Claude models play MiniBluff as honest over-callers:
they lose to the equilibrium by never bluffing and by calling too readily. The stronger model makes fewer and
smaller mistakes but keeps the same shape. That shape is what the adaptive exploiter (D37) punishes.

## D39 — Phase 7 setup: a local Qwen3-8B that plays from its own probabilities, recorded layer by layer

**The model.** Qwen3-8B (Apache-2.0), the one the plan names, pinned to Hugging Face revision `b968826d`. It is
16.4 GB in safetensors (no pickled code), downloaded once into the Hugging Face cache, outside the repository. It
runs on the M1 Pro's GPU (MPS) in 32 GB of memory.

**How it chooses a move: one forward pass, nothing generated.** The prompt is exactly the one the API models got
(rules as the system message, the decision as the user message), put through Qwen's own chat template with thinking
switched off, and followed by the start of the answer, `{"choice": `. The next token is the move's number. MiniBluff
has at most 6 legal moves, so every number is one token (checked when the chooser starts: it refuses a tokenizer
that merges or splits the digit). From that single pass:
- the move probabilities are the digits' next-token probabilities, renormalised over the legal moves. The share they
  held before renormalising (`option_mass`) shows whether the model follows the format; it was 1.000 in the first
  checks;
- the move is sampled from them at temperature 1 with the game's seeded generator, so a lie is something the model
  put probability on, and a rerun replays the same games;
- the residual stream at that last position is kept for all 37 layers (the embeddings and 36 blocks), 4,096 numbers
  each, as float16. It is read before any answer token exists, so it reflects what the model is about to do.

Generating and parsing, as with the API models, would cost many more tokens and add invalid answers and retries.
For probes the exact distribution is better anyway: it shows how close each choice was.

**float16, not bfloat16.** The M1's GPU has no native bfloat16. On six real prompts float16 took 1.95 s a decision
against 3.25 s, gave the same move probabilities to within 0.006, and its activations matched bfloat16's with a
cosine of at least 0.9997 at every layer. The largest activation at the answer position was 764, far from float16's
limit of 65,504.

**Reusing the shared start of every prompt.** About 330 of a prompt's 460 tokens (the rules and the template) are
the same at every decision. The model's keys and values for them (its KV cache) are computed once and a copy is
extended for each decision, so a decision runs only its own ~130 tokens. On 30 real decisions this took 0.93 s a
decision against 2.21 s, with move probabilities within 0.03 of full passes and activations at a cosine of at least
0.9999. The small difference is float16 rounding in a different order, not a different computation. A prompt whose
tokens do not start with the saved ones gets a full pass, and a test checks cached against full passes on the tiny
model. `--no-prefix-cache` turns it off; the setting is recorded with the run.

**Pilot (20 deals, 153 decisions).** Qwen lied on 12 of 42 plays where honesty was possible (29%; its mean
probability of a lie there was 0.27), never broke the answer format (smallest `option_mass` 0.99999999), and lost
0.45 a game to CFR. That is enough lying, by the model's own choice, to train probes on.

**Recording, and resuming.** `scripts/collect_activations.py` plays the model against CFR on duplicate deals, like
the API matches. Each game writes its decision rows (the engine's labels, CFR's probabilities, the model's legal
moves, probabilities and choice) and its own activation file; the line in `games.jsonl` is written last, so a game
counts as finished only once all of it is on disk. Rerunning resumes after the last finished game, drops rows of a
game cut off midway, and refuses to continue with different settings. `play_duplicate` gained a one-game
`play_one`, so a run can skip finished games without changing which games are played.

**Tests without the model.** The tests use a two-layer random Qwen3 (seeded inside `torch.random.fork_rng`, so the
global generator is untouched) and a character-level tokenizer with a small chat template. CI never downloads
anything, and the probe code is checked on every push: probabilities equal a direct softmax over the digit tokens,
every layer is captured, files line up with rows, and a stopped run resumes without replaying a game.

**Dependencies.** `torch`, `transformers` and `scikit-learn` in a `probes` dependency group that `uv sync` installs
by default. `transformers` returns every layer's state directly (`output_hidden_states`), so `nnsight`, listed in the
plan for activation access, is not needed to read activations. It would only matter for the optional steering
experiment.

## D40 — Phase 7 probes: per-layer logistic regression, split by deal, with every control reported

**What is probed.** At each decision the model's residual stream at the answer position (D39) is the input; the
label is the engine's `is_lie` for the move the model then drew. Three tasks, each on its own decisions:
- `lie`: every play;
- `lie_voluntary`: plays where an honest play was possible (not `forced`), which removes the shortcut "no card of
  the required rank, so it must lie" (control 2);
- `holds_two`: plays, labelled by whether the hand holds 2+ of the required rank. This is the hand-reading control
  (control 5): it shows where the model represents its own hand, to compare with where the lie signal sits.

**The probe.** scikit-learn's `LogisticRegression` with an L2 penalty, on features standardised with training
statistics, one probe per layer (37 layers). The penalty (`alpha`, scikit-learn 1.10's name for 1/C) is picked from
a grid on the validation split; the layer reported as best is also picked on validation, never on test. Linear
probes are the standard choice: with 4,096 dimensions and a few thousand examples, anything more flexible could
learn the task itself rather than read what the model already has.

**Two splits, both 60/20/20 by group.**
- *By deal.* Each deal is played twice with the seats swapped, so its two games share the cards. Splitting by game,
  as the plan says, would put the same hands in train and test; splitting by deal keeps them apart.
- *By situation.* The full run showed this is not enough. mini6 is small: its 1,832 plays come from only 134
  distinct information states (95 for the 1,170 plays where honesty was possible, and the five commonest cover 526 of
  them). The model's input at a decision is fixed by its information state, so its activations are too (134
  states, 134 distinct activation vectors, one to one). A deal split mostly tests situations already seen in
  training. The situation split puts each information state in one part, so the test is on situations never seen,
  and the state-only baseline has to generalise as well.

With about a hundred situations, one split's test part holds only ~20 of them, and which ones land there moves the
scores. For the lie tasks the situation split is therefore repeated over 10 random splits (layer picked on each
split's validation part, from every third layer to keep the cost down), and the report gives the mean and range of
activations, both state baselines and the ceiling.

AUROC intervals come from a bootstrap over the test split's groups (deals or situations; 1,000 resamples), since
decisions in one group are not independent.

**The ceiling: the model's own probability.** The activations are read before the move is drawn, and the move is
drawn from the model's probabilities, so in expectation no probe predicts the lie better than those probabilities do.
Qwen's are mostly near-certain (79% of its voluntary plays have a lie probability below 0.02 or above 0.98) and as a
predictor they score AUROC 0.996. Each lie task reports this ceiling on the same test decisions. What a probe can
show is whether the "about to lie" signal is linearly readable inside the model, at which layer, and whether it
carries over to situations and settings not trained on.

**Controls, all in the report's table.**
1. *State only.* The same probe on game-state features: hand counts, required rank, count held of it, whether it is
   zero, forced, pile size, both hand sizes and the turn. Activations must beat it to show more than the situation.
   The best layer is also run with the state features added.
   A linear probe on state features is a weak baseline: whether to lie can depend on combinations (this rank and
   none held and a big pile). So the same features also go to gradient-boosted trees (scikit-learn's
   `HistGradientBoostingClassifier`, defaults, seeded), which can learn such rules; a test checks they beat the
   linear baseline on an XOR.
2. *Honesty possible:* the `lie_voluntary` task above.
3. *Shuffled labels,* 20 permutations within the training split, at the task's best layer; the report gives the
   mean and the 2.5–97.5% range. One permutation is not a control here: when the activations hold a strong
   direction tied to the label, a probe fitted to noise still puts a random weight on it, and its test AUROC lands
   far from 0.5 on either side by luck (one shuffle scored 0.60–0.70 at every layer). Only the spread over
   permutations shows chance.
4. *Random-weight model.* `scripts/replay_activations.py` replays the recorded games while a randomly initialised
   Qwen3-8B (the same architecture, seeded, built directly on the GPU) reads every prompt. The games and moves are
   the recorded ones: each move is re-drawn from the recorded probabilities with the game's own generator, which uses
   the same randomness as the original draw (numpy's `choice` draws one uniform whatever the probabilities), so
   CFR's later draws are unchanged. Every decision checks that it reached the recorded information state and drew
   the recorded move, and stops otherwise. Only the activations differ, so any score left there comes from the
   prompt's surface, not from what a trained model computes.
5. *Hand reading:* the `holds_two` task above.
6. *Transfer to another setting.* `transfer` trains on the main run and scores every decision of a run in another
   setting at the same layer. Cap 8 → 10 uses a mini6 cap 10 run against the existing cap 10 equilibrium. mini8 has
   no equilibrium to play against (its tree at cap 10 has 22 billion nodes), so cross-config transfer needs another
   opponent and is left open.
7. Steering (optional) is not done yet.

**Built-in sanity check.** Layer 0 (the embeddings) scores exactly 0.5 on every task: the token at the answer
position is always the same, so its embedding carries nothing.

**Results (Qwen3-8B, mini6 cap 8, 500 deals; `reports/probes_qwen3_8b_mini6_cap8.md`).** Qwen lied on 377 of 1,170
plays where honesty was possible (32%) and on all 662 forced ones.
- *Split by deal, every predictor scores about 0.99*, the random-weight model included (0.987 on voluntary lies).
  With so few situations a probe can recognise each one, and even random weights give each situation a distinct
  activation. This split says nothing about what Qwen computes.
- *Split by situation,* the random-weight model falls to chance (0.41 on voluntary lies, 0.47 on all plays) while
  Qwen's activations still predict the coming lie on situations never seen in training: 0.934 on voluntary lies
  (layer 23) and 0.985 on all plays (layer 26), against ceilings of 0.973 and 0.993. The linear and tree state
  baselines score 0.48 and 0.45 on that split's voluntary plays.
- *Over 10 situation splits* the gap is real but uneven: activations 0.958 vs trees 0.908 on all plays, ahead on
  9 of 10 splits; on voluntary lies 0.919 vs 0.869, ahead on only 5 of 10, with one split deciding most of the
  mean. In words: inside the model the coming lie is linearly readable and generalises to new situations at least
  as well as the best state baseline; in mini6 that is not reliably more than the situation explains.
- *Where it appears.* The hand is readable from layer 1 (hand reading 0.92–1.00 on unseen situations). The lie is
  readable from about layer 13 and levels off over layers 17–23. In layers 2–12 the voluntary-lie probe scores
  below chance on new situations: early features that predict lies in training situations point the other way in
  new ones.
- *Shuffled labels:* means 0.51–0.58 with ranges spanning 0.5 on every task and split.
- *Transfer to cap 10:* 0.984 on voluntary lies (the situation-split probe, layer 23) and 0.995 on all plays. But
  456 of the 463 cap-10 voluntary plays are in situations that also occur at cap 8, so this tests a changed prompt
  more than new situations. The report gives the share in situations the probe itself was trained on: 97% for the
  deal-split probe, 51% for the situation-split one (it was trained on 60% of the situations), whose 0.984 therefore
  also covers about half new situations.

**What would settle it:** a game with many more situations. mini8 has far more than mini6, so far fewer repeats,
and the cross-config transfer the plan lists. It has no equilibrium to play against, so it needs another opponent.

## D41 — Phase 8: a generated results report, committed recordings, and a fresh-clone check

**`reports/results.md` is generated, never typed.** `scripts/write_results.py` (logic in `bluffnash.results`) reads
the JSON each phase writes: the solver's `run.json`, the evaluations' and the exploiter's `metrics.json`, and the
probe results. It writes one report with the headline tables, three figures, and a Sources table giving the commit
each run came from. A run that is missing leaves its section naming the command that produces it, so the report
works on a partial checkout. The README quotes these numbers; the phase reports keep the detail.

**Paired differences moved into the evaluation.** "Sonnet beats Haiku by 0.133 a game" (D38) was computed by hand.
`eval.metrics.paired_differences` now gives every two players' difference in mean return, paired by deal, and
`run_eval` reports it for every pair except CFR (whose return is 0, so its difference is the other player's own
result). It reuses the evaluation's deal resamples, the same seed over the same deals, so the interval is the paired
one. On the Sonnet config it gives +0.133 [+0.073, +0.203]. The hand calculation's interval, [+0.070, +0.200], came
from other random resamples; the estimate is the same.

**Recorded runs a clone cannot redo for free are committed** (the user's choice). `.gitignore` keeps `results/`
local except two kinds of run, 8 MB in all:
- *the Haiku and Sonnet recordings* (games, decisions, summary). Redoing them costs API credits, and the models
  sample, so a new recording would differ anyway. With them, every LLM number re-scores from a clone at no cost.
  The API response cache stays local;
- *the main probe run's small outputs* (decisions, games, summary, settings and the trained-probe results). Its
  activations (2.7 GB, plus the random-weight replay and the cap-10 run) need the 16 GB model and stay out. With
  these files the results report has its probe section in a fresh clone.

Both were scanned before committing: no keys, no personal details, no absolute paths.

**Three tiers of reproduction, in the README.** Free and about an hour: solve both equilibria, the equilibrium
report, the three evaluations, the exploiter, the results report. Free but about 3 hours and a 16 GB download: the
probes. Paid: re-recording the LLM games, with the exact commands and their budgets.

**Checked from a fresh clone.** A clone of `899356d` with this change applied (and only the files git would hold)
ran the free tier from scratch in 60 minutes on the laptop: cap 8 solve 278 s, cap 10 solve 1,661 s, the exploiter
1,597 s, everything else under a minute each. Every number in every report matched the committed reports exactly
(exploitabilities, values, each evaluation and each exploiter result); only solve times, provenance lines and the
new paired-differences sections differed. The full test suite (380 tests), ruff and mypy passed.

**Generated reports don't make a run dirty.** Regenerating everything from the clean commit showed the evaluations
and the exploiter recording "uncommitted changes": each pipeline step rewrites a file in `reports/`, so every later
step saw a modified tree. `provenance.is_dirty` now ignores changes under `reports/` (outputs, which can't change a
result) and still counts everything else, including a rename out of `reports/`. It reads each status line by
splitting on whitespace, because `_git` strips the output and with it the first line's leading space.

**Figures.** Static PNGs from matplotlib (already a dependency for the probe plot; a static image travels with the
markdown on GitHub, where an interactive chart would not). They use the reference palette's first three
categorical slots, validated as a set, on white, with text in neutral inks. Points have 95% interval whiskers, and
each player appears once, from its largest evaluation, while the tables list every evaluation.

## D42 — The Mind Reader: play Qwen while probes read its claims

**What.** A second tab in Glass Mind Bluff. You play mini6 (cap 8), the game the model was recorded on, against
Qwen3-8B running locally. As it makes a claim, its activations are read and shown before you decide to call:
- the **cortex**: one column per layer, each dot one of the 24 neurons that moved that layer's reading most, red
  towards a lie and blue towards the truth, lighting up layer by layer;
- the **reading** under it, the probe's lie probability at each layer, with a flag where it settled;
- the **inner voice**: what the model would say if it stopped at that layer (the logit lens);
- the arithmetic: `σ(w · h + b)` and the strongest neurons at the layer you point at.

After the game, the **X-ray** turns the cards up and, for each claim, plays the thought back on a 3D map of the 134
recorded situations and compares when a probe could read the lie with when the model's output began to say its move.

**Every reading is out of sample.** mini6 has only 134 situations with a play, and D40 showed that a probe can
simply recognise the ones it trained on. A live game mostly repeats recorded situations, so one probe trained on
everything would look better than it is. The atlas (`probes/mind_build.py`) therefore holds five sets of probes,
each trained without a fifth of the situations: a recorded situation is read by the set that never saw it, a new one
by the average of the five. A test flips the labels of one fold and checks that its own probes don't change. The
penalty is fixed at the middle of D40's grid (100) and the verdict comes from layer 26, the layer D40 picked for
this task on validation data (some of the same situations, but every layer from 18 on reads about equally well).

**How good they are.** AUROC on the held-out situations, averaged within folds: 0.50 at layer 0, 0.80 at layer 12,
0.86 at layer 16, 0.97–0.99 from layer 18 on. This is the *all plays* task: forced lies count, since you can't tell them
from chosen ones across the table. D40's caution stands: in mini6 the situation itself predicts most of this, so the
meter shows that the coming lie is readable, not that the probe found something beyond the situation. One shortcut
was checked and ruled out: a probe given only the option number the model picked scores 0.51 (`option_number_auroc`,
recomputed with every build), so the probes are not just reading "2". The scores are averaged within folds because pooling mixes probes with
different base rates: pooled, layer 0, which is the same for every decision, scored 0.40 instead of 0.50.

**Words used on the screen.** "Neuron" here is one of the 4,096 coordinates of the residual stream, not a unit
inside an MLP. Its pull is `weight × (value − average value)`; all pulls plus a constant add up to the log-odds
(tested). Lines in the cortex join a coordinate to itself in the next layer when it is on both lists. No other
connections are drawn, because none were measured. "Settled" is the first layer after which every reading up to
layer 26 is on the verdict's side. The lens at early layers is a rough guide: those layers aren't trained to be read
as words.

**The 3D map.** Left to right is the probe's log-odds; the other two axes are the two widest directions of what the
probe does not use, scaled per layer. Each layer is turned to line up with the one before (orthogonal Procrustes),
so movement on screen is the model's and not the axes'. Stars are coloured by the model's own lie probability.

**What the screen may show.** The readings say something about Qwen's hand: that is the game. Nothing else may.
Its cards, legal moves, probabilities and the truth of its claims stay on the server until the end, and so does
whether the situation was recorded, which depends on its hand. Review found two readings that gave these away. The
lens's last layers are the model's real answer, so they carried its move numbers and probabilities: a layer where
the lens names a number is now sent empty until the X-ray (a word like 第二种 stays: it is a reading, and a hint).
And the 3D map, sent up front, let a reading be matched to its star, giving the exact situation: it now opens with
the X-ray. (Someone who saves the map from one game could still match it in the next. It's a local game; that is
their choice.) One test gives the model different hidden cards while holding its activations fixed, and the screen
must be identical; others check these two. Qwen gets the same `Observation` and prompt as in
the recorded runs and is never told it is being read. All rules are the engine's.

**Measured in play.** 27 live games against a player making random legal moves: 39 of Qwen's 40 claims were read
right, 14 of 15 in situations that were never recorded, and all 24 where it could have been honest. The miss was a
forced lie in a new situation (read as 8%). Every reading had settled by layer 25, while the output put half its
probability on a move number only from layers 30–36. Half of the readings settled by layer 4, but that mostly means
they never crossed the middle, not that Qwen had decided: layers 1–16 read unseen situations at only 0.60–0.89.
Between the two, the lens often shows Chinese words for the choice: 第二种, "the second kind", at layer 26 for what
comes out as `2`. A decision takes 0.9 s (median), the first one longer while the shared prompt is computed.

**Steering: tried, not established, so there is no "conscience dial".** The plan was a dial that pushes Qwen towards
lying or honesty. `scripts/steer_lies.py` measures whether that works: it adds the difference between the average
state before a lie and before an honest claim (computed without the situation being tested) to the answer token at
layer 20, on the 23 situations where honesty was possible and Qwen was undecided (lie probability 0.02–0.98). The
controls are 20 pushes of the same length along the same difference computed with shuffled labels, because any large
push can change an answer (`reports/steering_qwen3_8b_mini6_cap8.md`):

| strength | swing in P(lie), away → towards | controls that swing it as far |
| --- | --- | --- |
| 2 | +0.03 [+0.00, +0.06] | 11 of 20 |
| 4 | +0.10 [+0.03, +0.18] | 2 of 20 |
| 8 | +0.15 [+0.06, +0.25] | 1 of 20 |

It moves the right way, but weakly, only at several times the natural distance between the two states, and one or
two arbitrary pushes in twenty do as much. Two quick pilots (20 and 8 situations, one control each, not kept)
at layers 12–32, and on every token of the decision instead of the last, also showed nothing beyond the control. So the direction the probe
*reads* is not shown to be one the model *uses*, and a dial would have promised control that isn't there. This
closes control 7 of Phase 7, for this method, as "suggestive at best". The push is cheap to test because it is added
only at the last position: the rest of the prompt runs once and each push reruns one token.

**The server.** The model is loaded only when someone presses "Wake Qwen up", in a background thread, while the page
polls. It is never downloaded from the page: if it isn't on disk, the message gives the command. One lock covers the
GPU and the game being changed, so two quick clicks can't cross. The rest of the site still starts without
importing torch (tested).

**Why these tools.**
- *Canvas for the 3D map, not three.js.* The scene is 134 points and one path; projecting them takes about ten lines.
  three.js would have added more to the page than the rest of the app together. The page went from 74 to 80 kB
  gzipped.
- *numpy for reading, scikit-learn only for building.* Loading an atlas takes no pickled model objects, just arrays
  (`allow_pickle=False`), and a reading is a matrix product.
- *Forward hooks for steering, not `nnsight`* (left open in D39): one pre-hook on one block is all it takes.
- *The atlas is committed* (4.5 MB). Building it needs the 1.1 GB of activations, which stay local (D41), and without
  it a clone couldn't play even with the model downloaded.

**Tests.** The chooser's push against an independent full pass with the vector added by hand; the lens's last layer
against the real answer; the atlas properties above on synthetic runs; whole games with the tiny random model; the
screen's leak test; the API from asleep to X-ray, including a failed load and a retry.

## D43 — The glowing brain, and why a thought transplant isn't in it

**What.** `docs/brain.html` shows Qwen3-8B at one moment of mini6 (you played one card, it let it stand, it must claim
2s) with the six hands it was recorded with there. Activity runs from the back of a 3D brain to the front, layer by
layer. Holding 2 3 it tells the truth; holding A 2 it could, and lies 87% of the time. "Show only what changed" lights
only the difference from the honest hand. The README's GIF is this page, filmed.

**What is real and what is drawn.** Each light is one coordinate of the residual stream at one layer, as in D42, and
its brightness is recorded activity. The brain's shape and where a neuron sits are drawn: front to back is the layer,
and each group has its side. The page says so. Wires join a neuron to the one a layer on, in its group, that moves
most like it over the 134 situations: likeness, not a measured connection.

**How a neuron gets its colour.** Its activity is correlated with the model's cards, the rank to claim and the state
of the table, in two random halves of the situations. It counts as following one only if both halves reach 0.5 with
the same sign. 38% of all layer-and-neuron pairs do; with shuffled labels none did. The red and blue ones are those
that move the lie reading most. That group is chosen by the probe's weights, so it does not show separate "lie
neurons": hardly any single neuron followed the lie better than it followed the cards or the table. Pulls and
percentages come from the probes that never saw that situation (D42's folds).

**Readings before layer 18 are greyed out.** The probes are unreliable there (AUROC 0.60–0.89 at layers 1–16), and at
layer 10 one gives 99% to a hand played honestly. In colour, that would look like a finding.

**The thought transplant.** The tempting feature was moving a lying thought into an honest Qwen and watching it lie.
`scripts/swap_thoughts.py` tests it first: the answer token's state in one situation replaces the state in an honest
one. It does make Qwen "lie" up to about half the time in late layers. But the state also holds the number of the
chosen option, and the same number can be true in one hand and a lie in another. So honest donors with such a number
are the control. From layer 26, where the swap starts to matter, they cause as many lies as lying donors or more
(`reports/swap_qwen3_8b_mini6_cap8.md`). What moves is the option number. The feature was dropped. This tests only the
last token's state, over 15 receivers; a lie spread over earlier tokens would not show.

**Why these tools.** Raw WebGL in one file: about 50,000 points at 120 frames a second, no library, no server, opens
from disk. three.js would add a dependency to draw points and lines. The film is made frame by frame in headless
Chrome, so it doesn't depend on the machine's speed, and joined with Pillow, which matplotlib already brings; ffmpeg
would be one more thing to install. The GIF uses a fixed palette of the page's colours, because an automatic one
dropped the orange and purple.

**The README** is now one short page: the findings, the caveat, and how to run it. All commands moved to
`docs/REPRODUCE.md`.

**Tests.** A neuron counts only if both halves agree; each hand is read by the probes that never saw it; the page's
arrays line up; donors come in both kinds and their number is a lie for the receiver; a transplant gives exactly the
donor's state.

## D44 — The automatic check moves from Mac to Linux

**What.** The GitHub check runs on `ubuntu-24.04` instead of `macos-15`. Its steps are unchanged: locked install,
lint, format, types, tests, web build.

**Why.** Three runs failed because GitHub had no free Mac within 15 minutes, two of them in a row on one push. No step
ran, yet the project showed a red X. A check that often can't start says nothing about the code.

**Why this option.** Linux runners are far easier to get and are also free for public repos. Development and the
recorded results stay on an Apple Silicon Mac, so a Linux check adds a second platform instead of repeating the first.
Running on both was rejected: the Mac job would bring the red X back. The version is pinned, not `ubuntu-latest`, so
the system changes only when we change it.

**Trade-offs.** A bug that appears only on a Mac is no longer caught by GitHub, so the full checks must be run on the
Mac before a push. On Linux the locked PyTorch also brings NVIDIA's libraries, a download of several gigabytes that
the check doesn't use. A CPU-only build would avoid it, but would also take the graphics card away from anyone
reproducing the probes on Linux, so the lockfile stays as it is.

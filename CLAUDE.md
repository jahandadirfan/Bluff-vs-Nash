# Bluff vs. Nash

Research codebase: compare LLM bluffing and calling in MiniBluff against a CFR equilibrium, probe open-model
activations for lies, and build an adaptive exploiter. The plan is `docs/PLAN.md` (phases, done-checks, spec edits).
Every design choice and how it works goes in `docs/DECISIONS.md` (numbered D1, D2, …).

## Commands
- Install: `uv sync`
- Tests: `uv run pytest` (fast) · `uv run pytest -m slow` (long) · `uv run pytest --cov`
- Lint/format: `uv run ruff check . --fix` · `uv run ruff format .`
- Types: `uv run mypy`
- Run all four before calling a change done; CI runs the same on macOS arm64.

## Layout
`src/bluffnash/{engine,spiel,solvers,players,llm,mcp,eval,adaptive,probes}`, `tests/`, `configs/` (YAML experiment
configs), `results/` (raw run output, gitignored), `reports/` (generated figures and tables), `scripts/`.

## Invariants
- **One rule engine.** `bluffnash.engine` is the only implementation of the rules. The OpenSpiel wrapper, players,
  MCP server and eval all call it; never re-implement rules elsewhere.
- **Reproducible from config + seed.** No unseeded randomness. Pass a `numpy.random.Generator` explicitly; never use
  global RNG state. Results record their config, seed, git commit and package versions.
- **No hidden-information leaks.** A player's observation contains only its own hand and public history. Test this
  for every observation and prompt builder.
- **Ground truth on every move:** `is_lie`, `forced`, `certain_lie` (for the caller), pile size, cards left.
- Python 3.12 only (OpenSpiel wheels). Strict mypy; typed public functions; frozen dataclasses or pydantic models for
  state and config.

## Working style
- Test-first for engine and solver code (property tests with hypothesis for invariants).
- After each component, explain to the user how it works, why it's designed that way, and why its tools were chosen
  over the alternatives. Add the same as a new entry in `docs/DECISIONS.md`.
- Secrets (API keys) come from environment variables or `.env` (gitignored). Never commit them.

## Claude Code tooling
A curated ECC install lives in `.claude/` (see `.claude/ECC-MANIFEST.md`). Useful here: `tdd-guide` and
`python-reviewer` agents, `mle-reviewer` for eval and probe code, `silent-failure-hunter` for LLM retry and parse
code, `/python-review`, `/test-coverage`.

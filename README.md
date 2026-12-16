# Bluff vs. Nash

How far do large language models drift from game-theoretically optimal bluffing and bluff-calling? This project
solves a reduced version of the card game Bluff (MiniBluff) with counterfactual regret minimization, benchmarks LLMs
against that equilibrium, and tests whether a model's activations reveal a lie before it plays one.

**Status:** under construction. See [docs/PLAN.md](docs/PLAN.md).

## Setup

```bash
uv sync
uv run pytest
```

Requires [uv](https://docs.astral.sh/uv/). Python 3.12 is installed automatically.

## Glass Mind Bluff (play in the browser)

Play Bluff against AI opponents while your own AI, the Oracle, shows its card counting, the bluff chance of every
claim and the move it would make. At the end, the X-ray turns every card face up.

```bash
(cd web && npm install && npm run build)
uv run python -m bluffnash.web
```

Then open http://localhost:8000. For frontend work, run `npm run dev` in `web/` (it forwards `/api` to the server).

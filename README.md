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

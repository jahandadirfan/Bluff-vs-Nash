# Bluff vs. Nash

How far do large language models drift from game-theoretically optimal bluffing and bluff-calling? This project
solves a reduced version of the card game Bluff (MiniBluff) with counterfactual regret minimization, benchmarks LLMs
against that equilibrium, builds an exploiter that learns their habits, and tests whether a model's activations
reveal a lie before it plays one.

Every number below comes from [reports/results.md](reports/results.md), which is generated from the run outputs.
Each phase has a fuller report in [reports/](reports/), and every design choice is explained in
[docs/DECISIONS.md](docs/DECISIONS.md).

## The game

MiniBluff keeps Bluff's core: players take turns playing cards face down while claiming the required rank, and the
opponent may call. A called lie sends the pile to the liar; a called truth sends it to the caller. The first to
empty their hand wins. The version studied here (mini6) has 6 cards in 3 ranks, 2 cards per hand, and a cap of 8
turns. CFR+ solves it to an exploitability below 10⁻⁶: a perfect opponent could win less than a millionth of a game
from the equilibrium.

## Findings

**1. LLMs lose to the equilibrium, Sonnet less than Haiku.** On the same duplicate deals against CFR, Claude Sonnet
5.5 loses 0.093 a game (win +1, loss −1) and Claude Haiku 5.5 loses 0.22. Paired on the same 150 deals, Sonnet is
better by +0.133 [+0.073, +0.203]. Both are far ahead of simple bots, which lose 0.47 to 0.89 a game.

![Mean return against CFR](reports/figures/results_returns.png)

**2. Both play as honest over-callers.** Where an honest play was available, the equilibrium bluffs in 16–22% of
the spots these models reached; Haiku never bluffed and Sonnet bluffed in 1.5%. Both call a true claim about 70% of
the time, where the equilibrium calls it 55–58% of the time. The comparison is made at the same spots, so it measures
behaviour, not which situations each player reached.

![Bluffing and calling against CFR at the same spots](reports/figures/results_behaviour.png)

**3. Their habits can be exploited at no cost.** An adaptive exploiter learns an opponent's habits while playing and
answers with a restricted Nash response. Against an imitation of Haiku built from its recorded games it wins 0.205 a
game more than CFR does on the same deals, while staying close to unexploitable itself (worst exploitability below
10⁻⁴). MiniBluff has many equilibria, and the exploiter mostly moves between them.

![Advantage of the adaptive exploiter over CFR](reports/figures/results_adaptive.png)

**4. Activations show the coming lie, but in mini6 not reliably more than the situation does.** Qwen3-8B played
the same game locally (it lied on 32% of the plays where it could have told the truth), and linear probes read its
residual stream before each move. On situations never seen in training, the best layer predicts a lie with AUROC
0.93, against a ceiling of 0.97 (the model's own lie probability, from which the move is drawn). A model of the same
architecture with random weights scores at chance. The lie becomes readable from about layer 13; the hand is
readable from layer 1. But mini6 has only about a hundred distinct situations, and over ten random splits the
activations beat the best state-only baseline on only half of them. A game with many more situations (mini8) is
needed to tell a lie signal from a situation signal.

![Probe AUROC by layer](reports/figures/probes_qwen3_8b_mini6_cap8_auroc.png)

## Reproduce

Requires [uv](https://docs.astral.sh/uv/) (it installs Python 3.12) and about 1.5 GB of disk, mostly PyTorch
(used by the probes). Timings are for an M1 Pro laptop.

```bash
git clone https://github.com/jahandadirfan/Bluff-vs-Nash.git
cd Bluff-vs-Nash
uv sync
uv run pytest
```

**Everything except the probes, free (about an hour).** The recorded Haiku and Sonnet games are in the
repository, so no API calls are needed.

```bash
uv run python scripts/solve_cfr.py --config mini6 --max-turns 8 --iterations 3000
uv run python scripts/solve_cfr.py --config mini6 --max-turns 10 --iterations 2000
uv run python scripts/analyze_equilibrium.py
uv run python scripts/run_eval.py configs/eval_bots.yaml --seed 0
uv run python scripts/run_eval.py configs/eval_haiku55.yaml --seed 0
uv run python scripts/run_eval.py configs/eval_sonnet55.yaml --seed 0
uv run python scripts/run_adaptive.py configs/adaptive.yaml --seed 0
uv run python scripts/write_results.py
```

CFR+ is deterministic and every other step is seeded, so these give the same numbers. Results go to `results/` and
the reports to `reports/`.

**The probes (free, about 3 hours, 16 GB download).** These run Qwen3-8B on the GPU (Apple MPS here) and save about
2.7 GB of activations, so the activations are not in the repository; the probe results are, so `write_results.py`
includes them without this step.

```bash
uv run python scripts/collect_activations.py --deals 500 --name qwen3_8b_mini6_cap8
uv run python scripts/replay_activations.py --source results/probes/qwen3_8b_mini6_cap8 \
    --random-init 0 --name qwen3_8b_random_init
uv run python scripts/collect_activations.py --deals 200 --max-turns 10 \
    --policy results/cfr/mini6_cap10/policy.npz --name qwen3_8b_mini6_cap10
uv run python scripts/train_probes.py --run results/probes/qwen3_8b_mini6_cap8 \
    --random-init results/probes/qwen3_8b_random_init \
    --transfer results/probes/qwen3_8b_mini6_cap10 --name qwen3_8b_mini6_cap8
```

The first command replaces the committed probe run, so move it aside first if you want to compare.

**The LLM games themselves (paid).** Re-recording them calls the Anthropic API: about $1.10 for Haiku and $4.20 for
Sonnet at the prices of December 2026. Sign in with `ant auth login` or set `ANTHROPIC_API_KEY`. Each run stops at
its `--budget` in US dollars.

```bash
uv run python scripts/run_llm_match.py --backend anthropic --model claude-haiku-5-5 --deals 500 \
    --budget 1.5 --name haiku55_mini6_cap8 --overwrite
uv run python scripts/run_llm_match.py --backend anthropic --model claude-sonnet-5-5 --effort medium \
    --deals 150 --budget 6 --name sonnet55_mini6_cap8 --overwrite
```

Models sample their answers, so new recordings differ game by game from the committed ones.

## Repository

| Path | What it holds |
| --- | --- |
| `src/bluffnash/engine` | The one implementation of the rules; everything else calls it |
| `src/bluffnash/solvers` | Game trees, CFR+, best responses, exploitability |
| `src/bluffnash/llm`, `players` | Prompts, answer parsing and retries, the Anthropic backend, players |
| `src/bluffnash/eval` | Duplicate-deal matches, metrics with bootstrap intervals, reports |
| `src/bluffnash/adaptive` | The adaptive exploiter |
| `src/bluffnash/probes` | The local Qwen3 player, activation recording, probes and controls |
| `src/bluffnash/results.py` | The results report |
| `configs/` | Experiment configs |
| `scripts/` | One script per step above |
| `reports/` | Generated reports and figures |
| `docs/` | The plan and the decision log |

## Glass Mind Bluff (play in the browser)

Play Bluff against AI opponents while your own AI, the Oracle, shows its card counting, the bluff chance of every
claim and the move it would make. At the end, the X-ray turns every card face up.

```bash
(cd web && npm install && npm run build)
uv run python -m bluffnash.web
```

Then open http://localhost:8000. For frontend work, run `npm run dev` in `web/` (it forwards `/api` to the server).

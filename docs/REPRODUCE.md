# Reproduce everything

The short version is in the [README](../README.md). Run every command from the repository's root.

Requires [uv](https://docs.astral.sh/uv/) (it installs Python 3.12) and about 1.5 GB of disk, mostly PyTorch (used
by the probes). Timings are for an M1 Pro laptop.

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

The first command replaces the committed probe run, so move it aside first if you want to compare. More steps use
the activations, and their results are committed too:

```bash
RUN=results/probes/qwen3_8b_mini6_cap8
uv run python scripts/build_mind.py --run $RUN      # the Mind Reader's atlas
uv run python scripts/steer_lies.py --run $RUN      # pushing the model towards a lie
uv run python scripts/swap_thoughts.py --run $RUN   # moving a lying thought into an honest model
uv run python scripts/build_brain.py --run $RUN     # docs/brain.html
node scripts/film_brain.mjs /tmp/brain 960 540 10   # its GIF; needs Google Chrome and Node 22
uv run python scripts/make_gif.py /tmp/brain docs/media/brain.gif
```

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

## The games

```bash
(cd web && npm install && npm run build)
uv run python -m bluffnash.web        # then open http://localhost:8000
```

The Mind Reader tab also needs Qwen3-8B on disk (16 GB) and about as much free memory:

```bash
uv run hf download Qwen/Qwen3-8B --revision b968826d9c46dd6066d109eabc6255188de91218
```

For frontend work, run `npm run dev` in `web/` (it forwards `/api` to the server).

## Where things are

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

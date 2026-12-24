# Bluff vs. Nash

**I gave an AI the rules of a card game and let it play against itself. Nobody told it to lie. Four minutes later, it had
taught itself to bluff.**

Then I sat three language models down against it. Two were too honest to break even. The third lied, so I
scanned its brain.

![Qwen3-8B deciding whether to bluff](docs/media/brain.gif)

*Qwen3-8B at one moment of the game, holding two different hands. The lights are recorded activity; the brain shape is
artistic licence, as language models famously have no skull. Clone the repository and open `docs/brain.html` to deal
it other hands.*

## The game

Six cards, two each. Play cards face down and say what they are. Lie if you like. If you're called, whoever was wrong
takes the pile. First to empty their hand wins.

The self-taught player ([CFR+](reports/equilibrium.md)) started out playing at random and kept whatever it regretted not
doing. It ended up practically perfect, and going second it bluffs about one time in six when it could tell the truth.
That makes it the ideal opponent to embarrass everyone else with.

## What happened

| Against perfect play | Score per game | Bluffs when it could be honest | Calls a true claim |
| --- | ---: | ---: | ---: |
| Claude Sonnet 5.5 | −0.09 | 1.5% (perfect: 16%) | 71% (perfect: 55%) |
| Claude Haiku 5.5 | −0.22 | 0.0% (perfect: 20%) | 70% (perfect: 58%) |
| A bot that always calls | −0.47 | | |
| A bot that always bluffs | −0.89 | | |

*A win is +1 and a loss −1, so perfect play scores 0 against itself.*

1. **Claude can't lie to save its life.** In 500 deals, Haiku told the truth every single time it could.
2. **But it's sure you are lying.** Both call true claims far too often.
3. **Habits are expensive.** A bot that learns Haiku's habits wins 0.21 a game more than perfect play does (against an
   imitation of Haiku, since API calls cost money).
4. **Qwen does lie, and you can see it coming.** It lied on 32% of the plays where it could have been honest. A simple
   probe on its activations spots those lies before the move, in situations it never trained on (AUROC 0.93, where 0.5
   is guessing).
5. **You can read the lie, but I couldn't grab it.** [Pushing](reports/steering_qwen3_8b_mini6_cap8.md) Qwen towards
   lying barely beat random pushes. [Moving](reports/swap_qwen3_8b_mini6_cap8.md) a lying thought into an honest Qwen
   moved the number of its chosen option, not the lie.

**The fine print.** The game has only about a hundred distinct situations, and in half the re-runs the situation alone
predicted Qwen's lies as well as its activations did. So this shows the lie is *readable*, not that there is a "lie
neuron". All numbers with error bars: [results](reports/results.md).

## Run it

You need [uv](https://docs.astral.sh/uv/). It handles Python and the rest.

```bash
git clone https://github.com/jahandadirfan/Bluff-vs-Nash.git
cd Bluff-vs-Nash
uv sync
uv run pytest -m "not slow"
```

| Reproduce | Cost | Time on an M1 Pro |
| --- | --- | --- |
| The self-taught player, the scores and the exploiter (from the recorded games) | free | 1 hour |
| Qwen's brain scans | free, 16 GB download | 3 hours |
| New games by Claude | about $5.30 | |

Every command is in [docs/REPRODUCE.md](docs/REPRODUCE.md). Every design choice, including the regrettable ones, is in
[docs/DECISIONS.md](docs/DECISIONS.md).

## Play it

```bash
(cd web && npm install && npm run build)
uv run python -m bluffnash.web
```

Open http://localhost:8000. **The table** seats you with bots and an AI adviser that counts cards. **Mind Reader** is
you against Qwen while its brain gives it away; it needs the 16 GB model. Qwen doesn't know you can see.

MIT licensed. No AIs were harmed, though one was repeatedly caught lying.

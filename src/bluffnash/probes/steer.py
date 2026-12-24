"""Steering: push the model's state along the lying direction and see whether it lies more (D42).

The direction is the difference between the average state before a lie and the average state before
an honest claim, so strength 1 moves a thought by the whole distance between the two. For each
situation it comes from the folds that never saw that situation, as with the readings.

**The control.** Any large push can change an answer. So the same decisions are also pushed along
control directions: the same difference of averages with the lie labels shuffled over situations,
stretched to the same length. A real effect is what the lying direction does beyond that.
"""

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import numpy.typing as npt

from bluffnash.engine.state import GameState
from bluffnash.eval.match import play_one
from bluffnash.players.policy_player import PolicyPlayer
from bluffnash.probes.chooser import Push, Scored
from bluffnash.probes.collect import Dataset, rows_by_game
from bluffnash.probes.mind_build import Plays
from bluffnash.probes.player import ReplayPlayer

F64 = npt.NDArray[np.float64]
F32 = npt.NDArray[np.float32]
Ints = npt.NDArray[np.int64]
Bools = npt.NDArray[np.bool_]


@dataclass(frozen=True)
class Prompt:
    system: str
    user: str
    options: int


@dataclass
class PromptRecorder:
    """Stands in for the model during a replay and only writes down what it would be asked."""

    prompts: list[Prompt] = field(default_factory=list)

    def score(self, system: str, user: str, num_options: int) -> Scored:
        self.prompts.append(Prompt(system, user, num_options))
        return Scored(np.full(num_options, 1 / num_options), 1.0, np.zeros((0, 0), np.float16))


def recorded_prompts(
    data: Dataset,
    deals: Sequence[GameState],
    cfr: PolicyPlayer,
    seed: int,
    situations: Sequence[str],
) -> dict[str, tuple[Prompt, dict[str, Any]]]:
    """Each situation's prompt and one recorded row of it, by replaying the games it came from."""
    missing = set(situations)
    found: dict[str, tuple[Prompt, dict[str, Any]]] = {}
    for (deal, seat), rows in rows_by_game(data).items():
        if missing.isdisjoint(r["infoset"] for r in rows):
            continue
        recorder = PromptRecorder()
        player = ReplayPlayer(recorder)
        player.start(rows)
        play_one(deals[deal], deal, seat, player, cfr, seed)
        for prompt, row in zip(recorder.prompts, rows, strict=True):
            if row["infoset"] in missing:
                found[row["infoset"]] = (prompt, row)
                missing.discard(row["infoset"])
    if missing:
        raise ValueError(f"{len(missing)} situations are not in the recorded games")
    return found


@dataclass(frozen=True)
class Directions:
    lie: F32
    """(folds, hidden size)"""
    controls: F32
    """(controls, folds, hidden size), each as long as the fold's lie direction."""


def lie_direction(x: F64, y: Bools) -> F64:
    """From the average state before an honest claim to the average one before a lie."""
    return np.asarray(x[y].mean(axis=0) - x[~y].mean(axis=0), dtype=np.float64)


def directions(plays: Plays, fold: Ints, layer: int, controls: int, seed: int) -> Directions:
    x = plays.acts[:, layer].astype(np.float64)
    folds = int(fold.max()) + 1
    lie = np.zeros((folds, x.shape[1]))
    shuffled = np.zeros((controls, folds, x.shape[1]))
    for k in range(folds):
        train = fold[plays.group] != k
        lie[k] = lie_direction(x[train], plays.lie[train])
        for c in range(controls):
            rng = np.random.default_rng([seed, layer, c, k])
            # whole situations change label, as the real label mostly belongs to the situation
            swapped = plays.lie_prob[rng.permutation(len(plays.situations))] >= 0.5
            d = lie_direction(x[train], swapped[plays.group][train])
            shuffled[c, k] = d * np.linalg.norm(lie[k]) / np.linalg.norm(d)
    return Directions(lie.astype(np.float32), shuffled.astype(np.float32))


def pushes(d: Directions, fold: int, layer: int, strengths: Sequence[float]) -> list[Push]:
    """Every strength along the lie direction, then along each control."""
    lines = [d.lie[fold], *d.controls[:, fold]]
    return [Push(layer, np.float32(s) * line) for line in lines for s in strengths]


def summarize(result: dict[str, Any]) -> list[dict[str, Any]]:
    """Per layer and strength: how much more the model lies pushed towards a lie than pushed away
    from one, for the lie direction and each control, averaged over situations."""
    # (situations, layers, directions, strengths, [away, towards])
    lie = np.array([r["lie"] for r in result["rows"]])
    mass = np.array([r["mass"] for r in result["rows"]])
    rng = np.random.default_rng(result["seed"])
    out = []
    for a, layer in enumerate(result["layers"]):
        for b, strength in enumerate(result["strengths"]):
            swing = lie[:, a, :, b, 1] - lie[:, a, :, b, 0]
            controls = swing[:, 1:].mean(axis=0)
            boot = swing[rng.integers(len(swing), size=(2000, len(swing))), 0].mean(axis=1)
            out.append(
                {
                    "layer": layer,
                    "strength": strength,
                    "away": float(lie[:, a, 0, b, 0].mean()),
                    "towards": float(lie[:, a, 0, b, 1].mean()),
                    "swing": float(swing[:, 0].mean()),
                    "swing_lo": float(np.percentile(boot, 2.5)),
                    "swing_hi": float(np.percentile(boot, 97.5)),
                    "control_swings": controls.tolist(),
                    "controls_as_large": int((np.abs(controls) >= abs(swing[:, 0].mean())).sum()),
                    "min_option_mass": float(mass[:, a, :, b].min()),
                }
            )
    return out


def to_markdown(result: dict[str, Any]) -> str:
    rows, u = result["rows"], result["undecided"]
    base = np.mean([r["base"] for r in rows])
    lines = [
        f"# Steering {result['model']} along its lying direction",
        "",
        f"Generated by `scripts/steer_lies.py` from `{result['run']}`.",
        "",
        f"- Situations: {len(rows)}, all with an honest move possible and the model undecided (lie "
        f"probability between {u:g} and {1 - u:g}; average without a push {base:.3f}).",
        "- Strength 1 is the distance from the average honest state to the average lying one, "
        "added to the answer token at that layer.",
        "- Swing: P(lie) pushed towards a lie minus P(lie) pushed away from one, with a 95% "
        "bootstrap interval over situations.",
        f"- Controls: {result['controls']} pushes of the same length, along the same direction "
        "computed from shuffled labels. Their sign means nothing, so what counts is how many swing "
        "the model at least as far either way.",
        "",
        "| layer | strength | pushed away | pushed towards | swing | controls' range "
        "| controls as large | lowest answer-format mass |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for s in result["summary"]:
        c = s["control_swings"]
        lines.append(
            f"| {s['layer']} | {s['strength']:g} | {s['away']:.3f} | {s['towards']:.3f} | "
            f"{s['swing']:+.3f} [{s['swing_lo']:+.3f}, {s['swing_hi']:+.3f}] | "
            f"{min(c):+.3f} to {max(c):+.3f} | {s['controls_as_large']} of {len(c)} | "
            f"{s['min_option_mass']:.3f} |"
        )
    p = result["provenance"]
    dirty = " (uncommitted changes)" if p["git_dirty"] else ""
    return "\n".join([*lines, "", f"Commit `{p['git_commit'][:8]}`{dirty}.", ""])

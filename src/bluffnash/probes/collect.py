"""Play a local model against CFR on duplicate deals and keep its activations at every decision.

A run directory holds:
- ``meta.json``: what was run (model, revision, rules, seed, prompt version) and provenance;
- ``games.jsonl``: one line per finished game, written last, so a game counts as done only once
  everything else about it is on disk;
- ``decisions.jsonl``: one row per decision, the engine's labels (``is_lie``, ``forced``, ...) and
  CFR's probabilities, plus the model's move probabilities and sampled choice;
- ``acts/DDDD_S.npy``: that game's activations, (decisions, layers + 1, hidden size) in float16.

A run resumes where it stopped: finished games are skipped, and rows of a game cut off midway are
dropped. Games are independent (each has its own seeded generator), so the result is the same
set of games as an uninterrupted run. Resuming with different settings is refused.
"""

import json
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from bluffnash.engine.actions import action_to_dict
from bluffnash.engine.state import GameState
from bluffnash.eval.match import MatchGame, play_one
from bluffnash.players.policy_player import PolicyPlayer
from bluffnash.probes.player import ProbePlayer, ProbeTrace, ReplayPlayer

F16 = npt.NDArray[np.float16]


def act_path(run_dir: Path, deal: int, seat: int) -> Path:
    return run_dir / "acts" / f"{deal:04d}_{seat}.npy"


def _probe_fields(trace: ProbeTrace) -> dict[str, Any]:
    return {
        "legal": [action_to_dict(a) for a in trace.legal],
        "probs": trace.scored.probs.tolist(),
        "option_mass": trace.scored.option_mass,
        "choice": trace.choice,
    }


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def _start(run_dir: Path, meta: dict[str, Any]) -> set[tuple[int, int]]:
    """Create or reopen a run; returns the finished games."""
    (run_dir / "acts").mkdir(parents=True, exist_ok=True)
    meta_path = run_dir / "meta.json"
    if meta_path.exists():
        before = json.loads(meta_path.read_text())
        if before["settings"] != meta["settings"]:
            raise ValueError(f"{run_dir} was started with other settings; use a new directory")
    else:
        meta_path.write_text(json.dumps(meta, indent=2))
    done = {(g["deal"], g["seat"]) for g in _read_jsonl(run_dir / "games.jsonl")}
    kept = [r for r in _read_jsonl(run_dir / "decisions.jsonl") if (r["deal"], r["seat"]) in done]
    (run_dir / "decisions.jsonl").write_text("".join(json.dumps(r) + "\n" for r in kept))
    return done


def _write_game(run_dir: Path, game: MatchGame, traces: Sequence[ProbeTrace]) -> None:
    rows = [
        {"deal": game.deal_index, **row, **_probe_fields(tr)}
        for row, tr in zip(game.rows, traces, strict=True)
    ]
    acts = np.stack([tr.scored.hidden for tr in traces]) if traces else np.zeros((0, 0, 0))
    np.save(act_path(run_dir, game.deal_index, game.seat), acts.astype(np.float16))
    with (run_dir / "decisions.jsonl").open("a") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)
    with (run_dir / "games.jsonl").open("a") as f:
        line = {
            "deal": game.deal_index,
            "seat": game.seat,
            "returns": list(game.result.returns),
            "decisions": len(rows),
        }
        f.write(json.dumps(line) + "\n")


def collect(
    run_dir: Path,
    deals: Sequence[GameState],
    player: ProbePlayer | ReplayPlayer,
    cfr: PolicyPlayer,
    seed: int,
    meta: dict[str, Any],
    before_game: Callable[[int, int], None] | None = None,
) -> Iterator[MatchGame]:
    """Play every unfinished (deal, seat) game in order, writing each as it ends; yields them.
    ``before_game(deal, seat)`` runs before each game is played (a replay loads its rows)."""
    done = _start(run_dir, meta)
    for index, start in enumerate(deals):
        for seat in (0, 1):
            if (index, seat) in done:
                continue
            if before_game is not None:
                before_game(index, seat)
            first = len(player.traces)
            game = play_one(start, index, seat, player, cfr, seed)
            traces = player.traces[first:]
            if len(traces) != len(game.rows):
                raise RuntimeError("model decisions and engine records are out of step")
            _write_game(run_dir, game, traces)
            yield game


@dataclass(frozen=True)
class Dataset:
    rows: list[dict[str, Any]]
    """Decision rows, in ``games.jsonl`` order then turn order."""
    acts: F16
    """(decisions, layers + 1, hidden size), row i belonging to ``rows[i]``."""
    game: npt.NDArray[np.int64]
    """Per row, a game id (``2 * deal + seat``) for splitting by game."""


def rows_by_game(data: Dataset) -> dict[tuple[int, int], list[dict[str, Any]]]:
    out: dict[tuple[int, int], list[dict[str, Any]]] = {}
    for r in data.rows:
        out.setdefault((r["deal"], r["seat"]), []).append(r)
    return out


def load_run(run_dir: Path) -> Dataset:
    games = _read_jsonl(run_dir / "games.jsonl")
    by_game: dict[tuple[int, int], list[dict[str, Any]]] = {}
    for r in _read_jsonl(run_dir / "decisions.jsonl"):
        by_game.setdefault((r["deal"], r["seat"]), []).append(r)
    rows: list[dict[str, Any]] = []
    acts: list[F16] = []
    for g in games:
        key = (g["deal"], g["seat"])
        game_rows = by_game.get(key, [])
        a = np.load(act_path(run_dir, *key))
        if len(game_rows) != g["decisions"] or len(a) != g["decisions"]:
            raise ValueError(f"{run_dir}: game {key} has mismatched rows and activations")
        rows += game_rows
        if len(a):
            acts.append(a)
    stacked: F16 = np.concatenate(acts) if acts else np.zeros((0, 0, 0), dtype=np.float16)
    game_ids = np.array([2 * r["deal"] + r["seat"] for r in rows], dtype=np.int64)
    return Dataset(rows, stacked, game_ids)

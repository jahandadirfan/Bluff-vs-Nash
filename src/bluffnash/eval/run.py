"""One evaluation run from a YAML config and a seed: every player against CFR, every number.

For each player: duplicate-deal games against CFR (``eval.match``), the comparison with CFR at the
same spots and the value of every decision (``eval.metrics``), and how exploitable its strategy is
(``eval.exploit``). The result records its config, seed and provenance, so the same command
regenerates the same tables (``scripts/run_eval.py``, ``eval.report``).
"""

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from bluffnash.engine.config import RulesConfig, get_config
from bluffnash.eval.exploit import measure_policy, strategy_exploitability
from bluffnash.eval.match import duplicate_deals, play_duplicate
from bluffnash.eval.metrics import (
    ScoredGame,
    ValueTable,
    evaluate,
    paired_differences,
    to_jsonable,
)
from bluffnash.eval.strategies import BOTS, PolicyStrategy, Strategy, StrategyAgent
from bluffnash.players.policy_player import PolicyPlayer
from bluffnash.provenance import provenance
from bluffnash.solvers.best_response import game_value
from bluffnash.solvers.policy import PolicyTable
from bluffnash.solvers.tree import F64, GameTree, load_or_build_tree


class GameSpec(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    config: str = "mini6"
    max_turns: int = Field(default=8, ge=1)

    def rules(self) -> RulesConfig:
        return get_config(self.config, max_turns=self.max_turns)


class PlayerSpec(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    name: str
    kind: Literal["cfr", "bot", "llm_run"]
    bot: str | None = None
    """For ``kind: bot``: a name from ``eval.strategies.BOTS``."""
    run: Path | None = None
    """For ``kind: llm_run``: a directory written by ``scripts/run_llm_match.py``. Its games are
    scored as recorded (no new API calls), so its exploitability is not measured."""

    @model_validator(mode="after")
    def _check_kind(self) -> "PlayerSpec":
        if self.kind == "bot" and self.bot not in BOTS:
            raise ValueError(f"bot must be one of {sorted(BOTS)}, got {self.bot!r}")
        if self.kind != "bot" and self.bot is not None:
            raise ValueError(f"a {self.kind} player takes no bot name")
        if (self.kind == "llm_run") != (self.run is not None):
            raise ValueError("an llm_run player needs run, and only it takes one")
        return self


class EvalConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    name: str
    game: GameSpec = GameSpec()
    policy: Path
    tree_cache: Path = Path("results/cfr/trees")
    deals: int = Field(ge=1)
    resamples: int = Field(default=1000, ge=100)
    exploit_eps: float = Field(default=0.0, ge=0.0)
    """Skip information sets the player reaches with own probability at most this (0 = exact)."""
    players: tuple[PlayerSpec, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _unique_names(self) -> "EvalConfig":
        names = [p.name for p in self.players]
        if len(set(names)) != len(names):
            raise ValueError(f"player names must be unique: {names}")
        return self


@dataclass(frozen=True)
class RecordedGame:
    """A game read back from a recorded LLM run."""

    deal_index: int
    seat: int
    returns: tuple[float, ...]
    rows: tuple[dict[str, Any], ...]

    @property
    def player_return(self) -> float:
        return self.returns[self.seat]


def load_llm_run(run_dir: Path, rules: RulesConfig, deals: int | None = None) -> list[RecordedGame]:
    """The games of a recorded LLM run, each with its decision rows, checked against ``rules``.

    With ``deals``, only the first ``deals`` deals (both seats) are kept, and a run with fewer
    complete deals is refused. Every run draws its deals from one seeded sequence, so runs of
    different lengths share their first deals and are compared on the same ones."""
    summary = json.loads((run_dir / "summary.json").read_text())
    if RulesConfig.model_validate(summary["settings"]["rules"]) != rules:
        raise ValueError(f"{run_dir} was played with different rules than the config's game")
    rows: dict[tuple[int, int], list[dict[str, Any]]] = {}
    for line in (run_dir / "decisions.jsonl").read_text().splitlines():
        row = json.loads(line)
        rows.setdefault((row.pop("deal"), row["seat"]), []).append(row)
    games = []
    for line in (run_dir / "games.jsonl").read_text().splitlines():
        g = json.loads(line)
        key = (g["deal"], g["llm_seat"])
        games.append(RecordedGame(key[0], key[1], tuple(g["returns"]), tuple(rows.pop(key, []))))
    if rows:
        raise ValueError(
            f"{run_dir}: decisions for games that are not in games.jsonl: {sorted(rows)}"
        )
    return games if deals is None else _first_deals(games, deals, run_dir)


def _first_deals(games: list[RecordedGame], deals: int, run_dir: Path) -> list[RecordedGame]:
    seats: dict[int, set[int]] = {}
    for g in games:
        seats.setdefault(g.deal_index, set()).add(g.seat)
    complete = 0
    while seats.get(complete) == {0, 1}:
        complete += 1
    if complete < deals:
        raise ValueError(f"{run_dir} has {complete} complete deals; the config asks for {deals}")
    return [g for g in games if g.deal_index < deals]


def _strategy(spec: PlayerSpec, cfr: PolicyPlayer) -> Strategy:
    return PolicyStrategy(cfr) if spec.kind == "cfr" else BOTS[str(spec.bot)]


def _exploit(
    tree: GameTree, sigma: F64, v0: float, queried: tuple[int, int] | None
) -> dict[str, Any]:
    """Exploitability, and per seat how much more a best reply wins than the equilibrium value."""
    ex = strategy_exploitability(tree, sigma)
    return {
        "total": ex.total,
        "gain_vs_seat0": ex.by_seat[0]
        + v0,  # the best reply sits in seat 1, worth -v0 at equilibrium
        "gain_vs_seat1": ex.by_seat[1] - v0,
        "queried_infosets": list(queried) if queried else None,
        "total_infosets": tree.num_infosets,
    }


def run_eval(config: EvalConfig, seed: int) -> dict[str, Any]:
    rules = config.game.rules()
    table = PolicyTable.load(config.policy)
    if table.config != rules:
        raise ValueError(f"{config.policy} was solved for different rules than the config's game")
    tree = load_or_build_tree(rules, config.tree_cache)
    cfr = PolicyPlayer(table)
    cfr_sigma = table.sigma_for(tree)
    v0 = game_value(tree, cfr_sigma)
    values = ValueTable.from_tree(tree, cfr_sigma)
    deals = duplicate_deals(rules, config.deals, seed)
    players: dict[str, Any] = {}
    scored: dict[str, Sequence[ScoredGame]] = {}
    for spec in config.players:
        if spec.kind == "llm_run":
            recorded = load_llm_run(Path(str(spec.run)), rules, deals=config.deals)
            scored[spec.name] = recorded
            report = evaluate(recorded, values, seed=seed + 2, resamples=config.resamples)
            players[spec.name] = {"spec": spec.model_dump(mode="json"), "exploitability": None}
            players[spec.name] |= to_jsonable(report)
            continue
        strategy = _strategy(spec, cfr)
        games = list(play_duplicate(deals, StrategyAgent(strategy), cfr, seed + 1))
        report = evaluate(games, values, seed=seed + 2, resamples=config.resamples)
        if spec.kind != "cfr":  # CFR's return is 0 by symmetry: its difference adds nothing
            scored[spec.name] = games
        if spec.kind == "cfr":
            exploit = _exploit(tree, cfr_sigma, v0, None)
        else:
            measured = measure_policy(tree, strategy, eps=config.exploit_eps)
            exploit = _exploit(tree, measured.sigma, v0, measured.queried)
        players[spec.name] = {
            "spec": spec.model_dump(mode="json"),
            "exploitability": exploit,
        } | to_jsonable(report)
    return {
        "name": config.name,
        "seed": seed,
        "config": config.model_dump(mode="json"),
        "rules": rules.model_dump(),
        "equilibrium_value_seat0": v0,
        "policy_meta": {k: table.meta.get(k) for k in ("iterations", "exploitability")},
        "players": players,
        "paired_differences": to_jsonable(
            paired_differences(scored, seed=seed + 2, resamples=config.resamples)
        ),
        "provenance": provenance(),
    }

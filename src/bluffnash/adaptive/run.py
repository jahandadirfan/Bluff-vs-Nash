"""A Phase 6b run from a YAML config and a seed: the adaptive exploiter against every test opponent.

Opponents are strategy tables over the game tree: CFR itself, the reference bots (measured
exactly, ``eval.exploit.measure_policy``), and imitations of recorded LLM runs (``adaptive.clone``,
no API calls). An opponent can switch to another strategy at a set game (``then`` + ``switch_at``).
"""

from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

from bluffnash.adaptive.adapter import AdapterSettings
from bluffnash.adaptive.bench import AHEAD_MARGIN, Checkpoint, Phase, Session, run_session
from bluffnash.adaptive.clone import clone_policy
from bluffnash.adaptive.model import CALL_LABELS, LIE_LABELS, ModelSettings
from bluffnash.engine.config import RulesConfig
from bluffnash.eval.exploit import measure_policy
from bluffnash.eval.match import duplicate_deals
from bluffnash.eval.run import GameSpec, load_llm_run
from bluffnash.eval.strategies import BOTS
from bluffnash.provenance import provenance
from bluffnash.solvers.best_response import game_value
from bluffnash.solvers.policy import PolicyTable
from bluffnash.solvers.tree import F64, GameTree, load_or_build_tree

MIN_TRAILING = 3
"""Checkpoints in a row above the margin before a player counts as "ahead"."""


class StrategySpec(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    kind: Literal["cfr", "bot", "llm_clone"]
    bot: str | None = None
    run: Path | None = None
    """For ``llm_clone``: a recorded run directory (``scripts/run_llm_match.py``)."""

    @model_validator(mode="after")
    def _check_kind(self) -> "StrategySpec":
        if (self.kind == "bot") != (self.bot is not None):
            raise ValueError("a bot opponent needs bot, and only it takes one")
        if self.bot is not None and self.bot not in BOTS:
            raise ValueError(f"bot must be one of {sorted(BOTS)}, got {self.bot!r}")
        if (self.kind == "llm_clone") != (self.run is not None):
            raise ValueError("an llm_clone opponent needs run, and only it takes one")
        return self


class OpponentSpec(StrategySpec):
    name: str
    then: StrategySpec | None = None
    """Switch to this strategy at game ``switch_at``."""
    switch_at: int | None = Field(default=None, ge=1)

    @model_validator(mode="after")
    def _check_switch(self) -> "OpponentSpec":
        if (self.then is None) != (self.switch_at is None):
            raise ValueError("then and switch_at go together")
        return self


class SettingsSpec(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    prior_scale: float = Field(default=0.5, gt=0)
    decay: float = Field(default=0.99, gt=0, lt=1)
    max_weight: float = Field(default=0.8, ge=0, le=1)
    half_confidence: float = Field(default=100.0, gt=0)
    max_exploitability: float = Field(default=0.05, ge=0)
    first_iterations: int = Field(default=300, ge=1)
    warm_iterations: int = Field(default=60, ge=1)
    guard_steps: int = Field(default=3, ge=0)

    def build(self) -> AdapterSettings:
        model = ModelSettings(self.prior_scale, self.decay)
        return AdapterSettings(model, self.max_weight, self.half_confidence,
                               self.max_exploitability, self.first_iterations,
                               self.warm_iterations, self.guard_steps)  # fmt: skip


class AdaptiveConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    name: str
    game: GameSpec = GameSpec()
    policy: Path
    tree_cache: Path = Path("results/cfr/trees")
    deals: int = Field(ge=1)
    replan_every: int = Field(default=50, ge=1)
    resamples: int = Field(default=1000, ge=100)
    settings: SettingsSpec = SettingsSpec()
    opponents: tuple[OpponentSpec, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _check(self) -> "AdaptiveConfig":
        names = [o.name for o in self.opponents]
        if len(set(names)) != len(names):
            raise ValueError(f"opponent names must be unique: {names}")
        for o in self.opponents:
            room = 2 * self.deals - MIN_TRAILING * self.replan_every
            if o.switch_at is not None and o.switch_at > room:
                raise ValueError(
                    f"{o.name}: switch_at must leave {MIN_TRAILING} replans after it "
                    f"(at most game {room})"
                )
            if o.switch_at is not None and o.switch_at % 2:
                raise ValueError(
                    f"{o.name}: switch_at must be even (a deal's two games stay together)"
                )
        return self


def run_adaptive(config: AdaptiveConfig, seed: int) -> dict[str, Any]:
    rules = config.game.rules()
    table = PolicyTable.load(config.policy)
    if table.config != rules:
        raise ValueError(f"{config.policy} was solved for different rules than the config's game")
    tree = load_or_build_tree(rules, config.tree_cache)
    nash = table.sigma_for(tree)
    deals = duplicate_deals(rules, config.deals, seed)
    settings = config.settings.build()
    results: dict[str, Any] = {}
    for i, spec in enumerate(config.opponents):
        phases = [Phase(0, _strategy(spec, tree, nash, rules), spec.kind)]
        if spec.then is not None and spec.switch_at is not None:
            then = _strategy(spec.then, tree, nash, rules)
            phases.append(Phase(spec.switch_at, then, spec.then.kind))
        session = run_session(tree, nash, phases, deals, settings, config.replan_every, seed + i)
        results[spec.name] = summarise(session, seed + 100 + i, config.resamples)
        results[spec.name]["spec"] = spec.model_dump(mode="json")
    return {
        "name": config.name,
        "seed": seed,
        "config": config.model_dump(mode="json"),
        "rules": rules.model_dump(),
        "equilibrium_value_seat0": game_value(tree, nash),
        "labels": {"lie": list(LIE_LABELS), "call": list(CALL_LABELS)},
        "opponents": results,
        "provenance": provenance(),
    }


def _strategy(spec: StrategySpec, tree: GameTree, nash: F64, rules: RulesConfig) -> F64:
    if spec.kind == "cfr":
        return nash
    if spec.kind == "bot":
        return measure_policy(tree, BOTS[str(spec.bot)]).sigma
    games = load_llm_run(Path(str(spec.run)), rules)
    return clone_policy(tree, (row for g in games for row in g.rows))


def summarise(session: Session, seed: int, resamples: int) -> dict[str, Any]:
    """Every number the report needs, as plain JSON types."""
    mine, base = np.asarray(session.adapter_returns), np.asarray(session.cfr_returns)
    switch = session.phases[1].start if len(session.phases) > 1 else None
    out: dict[str, Any] = {
        "games": len(mine),
        "adapter": _mean_ci(mine, seed, resamples),
        "cfr": _mean_ci(base, seed, resamples),
        "advantage": _mean_ci(mine - base, seed, resamples),
        "adapter_win_rate": float((mine > 0).mean()),
        "cfr_win_rate": float((base > 0).mean()),
        "games_until_ahead": games_until_ahead(session.checkpoints, 0, switch),
        "max_exploitability": max(c.exploitability for c in session.checkpoints),
        "guard_fallbacks": sum(p.fallback for c in session.checkpoints for p in c.plans),
        "checkpoints": [_checkpoint_json(c) for c in session.checkpoints],
        "learned": {
            "lie": session.learned_lie.tolist(),
            "call": session.learned_call.tolist(),
            "prior_lie": session.prior_lie.tolist(),
            "prior_call": session.prior_call.tolist(),
            "true_lie": session.true_lie.tolist(),
            "true_call": session.true_call.tolist(),
            "offsets_lie": session.offsets.lie.tolist(),
            "offsets_call": session.offsets.call.tolist(),
        },
        "switch_at": switch,
    }
    if switch is not None:
        out["after_switch"] = {
            "advantage": _mean_ci(mine[switch:] - base[switch:], seed, resamples),
            "games_until_ahead": games_until_ahead(session.checkpoints, switch, None),
            "worst_advantage": min(c.advantage for c in session.checkpoints if c.games >= switch),
        }
    return out


def games_until_ahead(checkpoints: Sequence[Checkpoint], start: int, end: int | None) -> int | None:
    """Games after ``start`` until the exact expected gain over CFR exceeds ``AHEAD_MARGIN`` and
    stays there up to ``end``, for at least ``MIN_TRAILING`` checkpoints; None if it never does."""
    window = [c for c in checkpoints if c.games >= start and (end is None or c.games < end)]
    for i, c in enumerate(window[: len(window) - MIN_TRAILING + 1]):
        if all(later.advantage > AHEAD_MARGIN for later in window[i:]):
            return c.games - start
    return None


def _mean_ci(x: F64, seed: int, resamples: int) -> dict[str, float]:
    """Mean per game with a 95% bootstrap interval over deals (a deal's two games stay together)."""
    per_deal = x.reshape(-1, 2).mean(axis=1)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(per_deal), size=(resamples, len(per_deal)))
    means = per_deal[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {"mean": float(per_deal.mean()), "lo": float(lo), "hi": float(hi)}


def _checkpoint_json(c: Checkpoint) -> dict[str, Any]:
    return {
        "games": c.games,
        "weights": [p.weight for p in c.plans],
        "exploitability": c.exploitability,
        "adapter_expected": c.adapter_expected,
        "cfr_expected": c.cfr_expected,
    }

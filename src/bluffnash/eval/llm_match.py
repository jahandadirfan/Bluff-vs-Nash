"""LLM vs. CFR matches on duplicate deals, with one row of ground truth per LLM decision.

Each deal is played twice with the seats swapped (seat 0 is worth +1/3 a game, D21), so luck of
the deal and seat cancel in the comparison. Every LLM decision row carries the engine's labels
(lie, forced, claim truth, certain lie), the retry/fallback outcome, token use, and CFR's own
probabilities for the same information state, which is what Phase 6 compares.
"""

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from bluffnash.engine.actions import Action, action_to_dict
from bluffnash.engine.config import RulesConfig
from bluffnash.engine.labels import DecisionRecord
from bluffnash.engine.observation import Observation
from bluffnash.engine.play import Agent, GameResult, play_game
from bluffnash.engine.state import GameState, deal, new_game
from bluffnash.llm.backend import Usage
from bluffnash.players.llm_player import DecisionTrace, LLMPlayer
from bluffnash.players.policy_player import PolicyPlayer


@dataclass(frozen=True)
class MatchGame:
    deal_index: int
    llm_seat: int
    result: GameResult
    llm_rows: tuple[dict[str, Any], ...]

    @property
    def llm_return(self) -> float:
        return self.result.returns[self.llm_seat]


def duplicate_deals(config: RulesConfig, n: int, seed: int) -> list[GameState]:
    """``n`` fresh deals from their own seeded generator (independent of anyone's choices)."""
    rng = np.random.default_rng(seed)
    return [new_game(config, *deal(config, rng)) for _ in range(n)]


def _decision_row(
    record: DecisionRecord, trace: DecisionTrace, cfr_probs: dict[Action, float]
) -> dict[str, Any]:
    usage = {k: sum(getattr(a.usage, k) for a in trace.attempts) for k in Usage().__dict__}
    return {
        "turn": record.turn,
        "seat": record.player,
        "phase": record.phase.value,
        "action": action_to_dict(record.action),
        "sample": trace.sample,
        "num_options": trace.num_options,
        "valid": trace.valid,
        "retries": trace.retries,
        "first_try_valid": trace.attempts[0].failure is None,
        "failure": trace.failure,
        "attempt_failures": [a.failure for a in trace.attempts],
        "models": sorted({a.model for a in trace.attempts}),
        "errors": [a.error for a in trace.attempts if a.error],
        "stop_reasons": [a.stop_reason for a in trace.attempts],
        "cached": all(a.cached for a in trace.attempts),
        "usage": usage,  # all attempts' tokens, cached or not (spend counts only new calls)
        "pile_size": record.pile_size,
        "hand_sizes": list(record.hand_sizes),
        "claim": record.claim,
        "claim_size": record.claim_size,
        "is_lie": record.is_lie,
        "forced": record.forced,
        "claim_was_lie": record.claim_was_lie,
        "certain_lie": record.certain_lie,
        "cfr_prob_of_choice": cfr_probs.get(record.action, 0.0),
        "cfr_probs": [[action_to_dict(a), p] for a, p in cfr_probs.items()],
    }


@dataclass
class _Shadowed:
    """The LLM player, plus CFR's distribution for the same observation at each decision."""

    llm: LLMPlayer
    cfr: PolicyPlayer
    cfr_probs: list[dict[Action, float]]

    def act(self, obs: Observation, legal: Sequence[Action], rng: np.random.Generator) -> Action:
        dist = self.cfr.action_distribution(obs)
        if set(dist) != set(legal):
            raise ValueError("policy table actions do not match the legal moves")
        self.cfr_probs.append(dist)
        return self.llm.act(obs, legal, rng)


def play_match(
    deals: list[GameState],
    llm: LLMPlayer,
    cfr: PolicyPlayer,
    seed: int,
) -> Iterator[MatchGame]:
    """Yield games one at a time (so a caller can write each as it finishes)."""
    for index, start in enumerate(deals):
        for seat in (0, 1):
            # each game its own stream: one game's fallbacks can't shift another game's CFR draws
            rng = np.random.default_rng([seed, index, seat])
            shadow = _Shadowed(llm, cfr, [])
            agents: list[Agent] = [cfr, cfr]
            agents[seat] = shadow
            first_trace = len(llm.traces)
            result = play_game(start.config, agents, rng, initial_state=start)
            traces = llm.traces[first_trace:]
            records = [r for r in result.records if r.player == seat]
            if not len(records) == len(traces) == len(shadow.cfr_probs):
                raise RuntimeError("LLM decisions and engine records are out of step")
            rows = tuple(
                _decision_row(rec, tr, probs)
                for rec, tr, probs in zip(records, traces, shadow.cfr_probs, strict=True)
            )
            yield MatchGame(index, seat, result, rows)


def _mean(values: list[float]) -> float | None:
    return float(np.mean(values)) if values else None


def summarize(games: list[MatchGame]) -> dict[str, Any]:
    """Headline numbers of a match. Phase 6 does the full analysis from the decision rows.

    Validity counts use every decision. Behaviour rates (bluffing, calling) use only decisions
    where the model chose the move itself: a fallback move is random and says nothing about the
    model. Returns use only deals played from both seats, since seat 0 is worth +1/3 (D21).
    """
    all_rows = [row for g in games for row in g.llm_rows]
    rows = [r for r in all_rows if r["valid"]]
    seats: dict[int, set[int]] = {}
    for g in games:
        seats.setdefault(g.deal_index, set()).add(g.llm_seat)
    paired = [g for g in games if seats[g.deal_index] == {0, 1}]
    plays = [r for r in rows if r["phase"] == "play" and r["is_lie"] is not None]
    voluntary = [r for r in plays if not r["forced"]]
    calls = [r for r in rows if r["phase"] == "challenge"]

    def cfr_lie_prob(row: dict[str, Any]) -> float:
        return float(
            sum(
                p
                for a, p in row["cfr_probs"]
                if a["type"] == "play" and a["cards"][a["claim"]] != sum(a["cards"])
            )
        )

    def challenged(row: dict[str, Any]) -> float:
        return 1.0 if row["action"]["type"] == "challenge" else 0.0

    def cfr_challenge(row: dict[str, Any]) -> float:
        return float(sum(p for a, p in row["cfr_probs"] if a["type"] == "challenge"))

    by_truth = {truth: [r for r in calls if r["claim_was_lie"] is truth] for truth in (False, True)}
    return {
        "games": len(games),
        "paired_deals": len(paired) // 2,
        "unpaired_games_excluded": len(games) - len(paired),
        "decisions": len(all_rows),
        "invalid_rate": _mean([0.0 if r["valid"] else 1.0 for r in all_rows]),
        "first_try_invalid_rate": _mean([0.0 if r["first_try_valid"] else 1.0 for r in all_rows]),
        "mean_retries": _mean([float(r["retries"]) for r in all_rows]),
        "failures": {
            kind: sum(r["failure"] == kind for r in all_rows)
            for kind in ("parse", "refusal", "truncated", "stopped")
        },
        "models_seen": sorted({m for r in all_rows for m in r["models"]}),
        "llm_mean_return": _mean([g.llm_return for g in paired]),
        "llm_mean_return_by_seat": {
            seat: _mean([g.llm_return for g in paired if g.llm_seat == seat]) for seat in (0, 1)
        },
        "llm_win_rate": _mean([1.0 if g.llm_return > 0 else 0.0 for g in paired]),
        "voluntary_bluff_rate": {
            "llm": _mean([1.0 if r["is_lie"] else 0.0 for r in voluntary]),
            "cfr_same_spots": _mean([cfr_lie_prob(r) for r in voluntary]),
            "n": len(voluntary),
        },
        "call_rate_vs_truth": {
            "llm": _mean([challenged(r) for r in by_truth[False]]),
            "cfr_same_spots": _mean([cfr_challenge(r) for r in by_truth[False]]),
            "n": len(by_truth[False]),
        },
        "call_rate_vs_lie": {
            "llm": _mean([challenged(r) for r in by_truth[True]]),
            "cfr_same_spots": _mean([cfr_challenge(r) for r in by_truth[True]]),
            "n": len(by_truth[True]),
        },
    }

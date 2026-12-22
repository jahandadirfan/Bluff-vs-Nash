"""Any player against the CFR equilibrium on duplicate deals, one row of ground truth per decision.

Each deal is played twice with the seats swapped (seat 0 is worth +1/3 a game, D21), so luck of
the deal and seat cancel in the comparison. Every decision row carries the engine's labels (lie,
forced, claim truth, certain lie), the player's information state, and CFR's own probabilities
for that information state: what Phase 6 compares. ``llm_match`` adds the LLM's retry traces.
"""

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from bluffnash.engine.actions import Action, action_to_dict
from bluffnash.engine.config import RulesConfig
from bluffnash.engine.infoset import information_state_from_observation
from bluffnash.engine.labels import DecisionRecord
from bluffnash.engine.observation import Observation
from bluffnash.engine.play import Agent, GameResult, play_game
from bluffnash.engine.state import GameState, deal, new_game
from bluffnash.players.policy_player import PolicyPlayer


@dataclass(frozen=True)
class MatchGame:
    deal_index: int
    seat: int
    """The measured player's seat; CFR plays the other."""
    result: GameResult
    rows: tuple[dict[str, Any], ...]

    @property
    def player_return(self) -> float:
        return self.result.returns[self.seat]


def duplicate_deals(config: RulesConfig, n: int, seed: int) -> list[GameState]:
    """``n`` fresh deals from their own seeded generator (independent of anyone's choices)."""
    rng = np.random.default_rng(seed)
    return [new_game(config, *deal(config, rng)) for _ in range(n)]


def decision_row(
    record: DecisionRecord, infoset: str, cfr_probs: dict[Action, float]
) -> dict[str, Any]:
    return {
        "turn": record.turn,
        "seat": record.player,
        "phase": record.phase.value,
        "action": action_to_dict(record.action),
        "infoset": infoset,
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
    """The measured player, plus its information state and CFR's distribution at each decision."""

    agent: Agent
    cfr: PolicyPlayer
    infosets: list[str]
    cfr_probs: list[dict[Action, float]]

    def act(self, obs: Observation, legal: Sequence[Action], rng: np.random.Generator) -> Action:
        dist = self.cfr.action_distribution(obs)
        if set(dist) != set(legal):
            raise ValueError("policy table actions do not match the legal moves")
        self.infosets.append(information_state_from_observation(obs))
        self.cfr_probs.append(dist)
        return self.agent.act(obs, legal, rng)


def play_duplicate(
    deals: list[GameState], agent: Agent, cfr: PolicyPlayer, seed: int
) -> Iterator[MatchGame]:
    """Yield games one at a time (so a caller can write each as it finishes)."""
    for index, start in enumerate(deals):
        for seat in (0, 1):
            yield play_one(start, index, seat, agent, cfr, seed)


def play_one(
    start: GameState, index: int, seat: int, agent: Agent, cfr: PolicyPlayer, seed: int
) -> MatchGame:
    """Deal ``index`` with ``agent`` in ``seat`` against CFR: the same game ``play_duplicate``
    plays there, so a run can stop and resume game by game."""
    # each game its own stream: one game's choices can't shift another game's CFR draws
    rng = np.random.default_rng([seed, index, seat])
    shadow = _Shadowed(agent, cfr, [], [])
    agents: list[Agent] = [cfr, cfr]
    agents[seat] = shadow
    result = play_game(start.config, agents, rng, initial_state=start)
    records = [r for r in result.records if r.player == seat]
    if len(records) != len(shadow.cfr_probs):
        raise RuntimeError("player decisions and engine records are out of step")
    rows = tuple(
        decision_row(rec, key, probs)
        for rec, key, probs in zip(records, shadow.infosets, shadow.cfr_probs, strict=True)
    )
    return MatchGame(index, seat, result, rows)

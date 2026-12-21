"""Test bench: the adaptive exploiter and plain CFR, each against one opponent on the same deals.

A session is a sequence of duplicate deals (each deal twice, seats swapped). Every game is played
twice: once by the exploiter, once by CFR, with the same random stream, so the two are compared on
identical cards and as similar luck as possible. The opponent may change strategy at set game
numbers (a "switch"), to test whether the exploiter notices.

Because every player here is a strategy table over the game tree, the *expected* result of the
exploiter's current strategy against the current opponent is also computed exactly at each replan.
That gives a noise-free learning curve next to the played games.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from bluffnash.adaptive.adapter import AdapterSettings, AdaptiveExploiter, SeatPlan
from bluffnash.adaptive.model import Offsets
from bluffnash.adaptive.rnr import seat_values
from bluffnash.engine.play import Agent, GameResult, play_game
from bluffnash.engine.state import GameState
from bluffnash.players.policy_player import PolicyPlayer
from bluffnash.solvers.policy import PolicyTable
from bluffnash.solvers.tree import F64, GameTree

AHEAD_MARGIN = 0.01
"""Expected gain per game over CFR that counts as "pulled ahead"."""


@dataclass(frozen=True)
class Phase:
    """The opponent's strategy from game ``start`` on."""

    start: int
    sigma: F64
    name: str


@dataclass(frozen=True)
class Checkpoint:
    games: int
    """Games played before this replan."""
    plans: tuple[SeatPlan, SeatPlan]
    adapter_expected: float
    """Exact expected return per game, averaged over both seats, vs the current opponent."""
    cfr_expected: float

    @property
    def advantage(self) -> float:
        return self.adapter_expected - self.cfr_expected

    @property
    def exploitability(self) -> float:
        return (self.plans[0].exploitability + self.plans[1].exploitability) / 2.0


@dataclass(frozen=True)
class Session:
    adapter_returns: tuple[float, ...]
    cfr_returns: tuple[float, ...]
    checkpoints: tuple[Checkpoint, ...]
    phases: tuple[Phase, ...]
    learned_lie: F64
    """(seat, bucket) lie rates of the final model, equilibrium-reach weighted."""
    learned_call: F64
    prior_lie: F64
    """The same rates for the equilibrium itself."""
    prior_call: F64
    true_lie: F64
    """The same rates for the opponent's actual strategy at the end (known on a test bench)."""
    true_call: F64
    offsets: Offsets
    """The final model's offsets from the equilibrium."""


def expected_return(tree: GameTree, sigma: F64, opponent: F64) -> float:
    """``sigma``'s exact expected return per game against ``opponent``, both seats averaged."""
    return sum(seat_values(tree, sigma, opponent, seat)[1] for seat in (0, 1)) / 2.0


def run_session(
    tree: GameTree,
    nash: F64,
    phases: Sequence[Phase],
    deals: Sequence[GameState],
    settings: AdapterSettings,
    replan_every: int,
    seed: int,
) -> Session:
    if not phases or phases[0].start != 0:
        raise ValueError("the first phase must start at game 0")
    if replan_every < 1:
        raise ValueError("replan_every must be at least 1")
    adapter = AdaptiveExploiter(tree, nash, settings)
    cfr = PolicyPlayer(PolicyTable.from_tree(tree, nash))
    opponents = [PolicyPlayer(PolicyTable.from_tree(tree, p.sigma)) for p in phases]
    checkpoints: list[Checkpoint] = []
    mine: list[float] = []
    base: list[float] = []
    for game in range(2 * len(deals)):
        phase = _phase_at(phases, game)
        if game % replan_every == 0:
            plans = adapter.replan() if game else (SeatPlan(0.0, 0.0), SeatPlan(0.0, 0.0))
            checkpoints.append(
                _checkpoint(tree, nash, adapter.sigma, phases[phase].sigma, plans, game)
            )
        index, seat = divmod(game, 2)
        agent = adapter.agent()
        result = _play(deals[index], agent, opponents[phase], seat, seed, index)
        adapter.learn(result.records, seat, agent)
        mine.append(result.returns[seat])
        base.append(_play(deals[index], cfr, opponents[phase], seat, seed, index).returns[seat])
    # a last replan, so the final checkpoint uses everything that was seen
    games = 2 * len(deals)
    last = phases[_phase_at(phases, games - 1)].sigma
    plans = adapter.replan()  # before reading adapter.sigma, which it replaces
    checkpoints.append(_checkpoint(tree, nash, adapter.sigma, last, plans, games))
    fit = adapter.fitter
    return Session(
        adapter_returns=tuple(mine),
        cfr_returns=tuple(base),
        checkpoints=tuple(checkpoints),
        phases=tuple(phases),
        learned_lie=fit.rates(adapter.model_sigma, "lie"),
        learned_call=fit.rates(adapter.model_sigma, "call"),
        prior_lie=fit.rates(nash, "lie"),
        prior_call=fit.rates(nash, "call"),
        true_lie=fit.rates(last, "lie"),
        true_call=fit.rates(last, "call"),
        offsets=adapter.offsets,
    )


def _play(start: GameState, me: Agent, opp: Agent, seat: int, seed: int, index: int) -> GameResult:
    """One game; the exploiter's and CFR's games of a deal and seat share a random stream."""
    agents = [opp, opp]
    agents[seat] = me
    return play_game(start.config, agents, np.random.default_rng([seed, index, seat]),
                     initial_state=start)  # fmt: skip


def _phase_at(phases: Sequence[Phase], game: int) -> int:
    return max(i for i, p in enumerate(phases) if p.start <= game)


def _checkpoint(tree: GameTree, nash: F64, sigma: F64, opponent: F64,
                plans: tuple[SeatPlan, SeatPlan], game: int) -> Checkpoint:  # fmt: skip
    return Checkpoint(game, plans, expected_return(tree, sigma, opponent),
                      expected_return(tree, nash, opponent))  # fmt: skip

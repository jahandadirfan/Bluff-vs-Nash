"""The move recommender: score your candidate moves by rollouts in worlds drawn from the card
counting, then blend the safe heuristic and the best move with the Nash-Shark dial (D29, D32).

1. **Worlds.** Full deals drawn from the particles, so a friend's likely bluff is likely in them.
2. **Rollouts.** For each world and each candidate: make the move, then play on for ``horizon``
   turns, friends by their habits (``ProfileBot``) and you by the safe heuristic. At the horizon
   the engine's turn-cap rule places everyone still in by cards left. A move's value is the mean
   place score (+1 first … -1 last). Every move sees the same worlds and random numbers, so the
   differences between moves are not drowned by luck.
3. **The dial.** ``weight = dial * confidence``. The mix is ``(1 - weight) * safe + weight * best``,
   so thin evidence (low confidence) keeps even full Shark close to safe play.
4. **Risk.** What the mix gives up against safe play if your friends are really average players
   (``prior``): the safe mix's value minus the recommended mix's value under the prior, at least 0.
"""

from collections.abc import Sequence
from dataclasses import dataclass, replace

import numpy as np

from bluffnash.advisor.belief import Belief, PlayModel, p_lie, sample_deals
from bluffnash.advisor.policies import (
    ProfileBot,
    RolloutPlayer,
    SafeBot,
    candidates,
    safe_mix,
)
from bluffnash.advisor.tracker import Tracker
from bluffnash.engine import cards as C
from bluffnash.engine.actions import Action
from bluffnash.engine.house.state import HouseState, apply

DEFAULT_WORLDS = 48
HORIZON_PER_SEAT = 6
"""Default rollout length: this many turns per seat (a few rounds)."""
AVERAGE_PLAYER = PlayModel()
"""The prior the risk line assumes: friends who play like the default habits."""


@dataclass(frozen=True, slots=True)
class Option:
    action: Action
    value: float
    """Mean place score after this move, with friends playing their profiles."""
    nash: float
    """Its probability under the safe heuristic."""
    mix: float
    """Its probability in the recommendation."""


@dataclass(frozen=True, slots=True)
class Recommendation:
    options: tuple[Option, ...]
    best: Action
    """The highest-scoring move: the Shark end."""
    pick: Action
    """One move drawn from the mix: what to play now."""
    weight: float
    """How far toward Shark the mix sits: dial * confidence."""
    risk: float
    """Place score the mix gives up against safe play if friends are really average players."""
    p_lie: float | None
    """Bluff chance of the play you could call, if any."""


# --- worlds and rollouts -------------------------------------------------------------------------


def sample_worlds(
    belief: Belief, tracker: Tracker, k: int, rng: np.random.Generator
) -> list[HouseState]:
    """``k`` full game states that fit everything you know, drawn from the particles."""
    deals = sample_deals(belief, tracker, k, rng)
    seen = len(tracker.table.history)
    worlds = []
    for i in range(k):
        hands = tuple(_counts(row) for row in deals.hands[i])
        log = tuple(
            tracker.hand_log if seat == tracker.me else ((seen, hand),)
            for seat, hand in enumerate(hands)
        )
        worlds.append(
            HouseState(
                table=tracker.table,
                hands=hands,
                pile=_counts(deals.pile[i]),
                discard=_counts(deals.discard[i]),
                last_cards=None if deals.last is None else _counts(deals.last[i]),
                hand_log=log,
            )
        )
    return worlds


def rollout(
    world: HouseState,
    me: int,
    my_player: RolloutPlayer,
    players: Sequence[RolloutPlayer],
    horizon: int,
    rng: np.random.Generator,
) -> float:
    """Play on for at most ``horizon`` turns; your place score at the end (or at the horizon,
    placing those still in by cards left)."""
    cap = min(world.config.max_turns, world.turn + max(horizon, 0))
    config = world.config.model_copy(update={"max_turns": cap})
    state = replace(world, table=replace(world.table, config=config))
    while not state.is_terminal:
        seat = state.current_player
        player = my_player if seat == me else players[seat]
        state = apply(state, player.decide(state.hands[seat], state.table, rng))
    return state.table.returns()[me]


def move_values(
    worlds: Sequence[HouseState],
    me: int,
    moves: Sequence[Action],
    players: Sequence[RolloutPlayer],
    horizon: int,
    seeds: Sequence[int],
) -> np.ndarray:
    """(moves,) mean rollout value of each move. World ``j`` uses seed ``j`` for every move."""
    values = np.zeros((len(moves), len(worlds)))
    for j, world in enumerate(worlds):
        for i, move in enumerate(moves):
            rng = np.random.default_rng(seeds[j])
            values[i, j] = rollout(apply(world, move), me, SafeBot(), players, horizon - 1, rng)
    return values.mean(axis=1)


# --- the dial ------------------------------------------------------------------------------------


def effective_weight(dial: float, confidence: float) -> float:
    if not 0.0 <= dial <= 1.0:
        raise ValueError(f"the dial runs from 0 (Nash) to 1 (Shark), not {dial}")
    if not 0.0 <= confidence <= 1.0:
        raise ValueError(f"confidence must be between 0 and 1, not {confidence}")
    return dial * confidence


def mixed(nash: dict[Action, float], best: Action, weight: float) -> dict[Action, float]:
    """``(1 - weight) * nash + weight * best``, dropping moves left with no chance."""
    mix = {a: (1.0 - weight) * p for a, p in nash.items()}
    mix[best] = mix.get(best, 0.0) + weight
    return {a: p for a, p in mix.items() if p > 0.0}


# --- recommend -----------------------------------------------------------------------------------


def recommend(
    tracker: Tracker,
    belief: Belief,
    rng: np.random.Generator,
    *,
    dial: float = 0.0,
    confidence: float = 1.0,
    worlds: int = DEFAULT_WORLDS,
    horizon: int | None = None,
    prior: PlayModel = AVERAGE_PLAYER,
) -> Recommendation:
    """Your move, scored and blended by the dial. ``belief.models`` are the friends' profiles."""
    t = tracker.table
    if t.is_terminal:
        raise ValueError("the game is over")
    if t.current_player != tracker.me:
        raise ValueError("it isn't your turn")
    weight = effective_weight(dial, confidence)
    me, n = tracker.me, t.config.num_players
    chance = p_lie(belief, tracker)
    nash = safe_mix(tracker.hand, t, chance)
    moves = list(dict.fromkeys([*candidates(tracker.hand, t), *nash]))
    steps = horizon if horizon is not None else HORIZON_PER_SEAT * n
    sampled = sample_worlds(belief, tracker, worlds, rng)
    seeds = [int(s) for s in rng.integers(2**63 - 1, size=worlds)]
    profiles = [ProfileBot(model) for model in belief.models]
    values = move_values(sampled, me, moves, profiles, steps, seeds)
    best = moves[int(np.argmax(values))]
    mix = mixed(nash, best, weight)
    if all(model == prior for seat, model in enumerate(belief.models) if seat != me):
        prior_values = values
    else:
        prior_values = move_values(sampled, me, moves, [ProfileBot(prior)] * n, steps, seeds)
    under_prior = dict(zip(moves, prior_values, strict=True))
    safe_value = sum(p * under_prior[a] for a, p in nash.items())
    mix_value = sum(p * under_prior[a] for a, p in mix.items())
    options = tuple(
        Option(a, float(v), nash.get(a, 0.0), mix.get(a, 0.0))
        for a, v in zip(moves, values, strict=True)
    )
    return Recommendation(
        options=options,
        best=best,
        pick=_draw(mix, rng),
        weight=weight,
        risk=max(0.0, float(safe_value - mix_value)),
        p_lie=chance,
    )


def _draw(mix: dict[Action, float], rng: np.random.Generator) -> Action:
    actions = list(mix)
    probs = np.array(list(mix.values()))
    return actions[int(rng.choice(len(actions), p=probs / probs.sum()))]


def _counts(row: np.ndarray) -> C.Counts:
    return tuple(int(x) for x in row)

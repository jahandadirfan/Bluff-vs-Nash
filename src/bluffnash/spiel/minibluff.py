"""MiniBluff (and any Bluff config) as an OpenSpiel game: ``pyspiel.load_game("python_minibluff")``.

A thin adapter. All rules live in ``bluffnash.engine``; this module only translates:
  - actions  <-> integer ids  (``ActionCodec``: a fixed table of every action the config allows)
  - the deal <-> one chance node whose outcomes are every distinct deal, with exact probabilities
  - states   <-> perfect-recall information-state strings (``bluffnash.engine.infoset``)

Parameters: ``config`` (preset name; default ``mini6``, the main target, D18) and ``max_turns``
(0 = the preset's cap).
"""

import itertools
import math
from dataclasses import dataclass
from fractions import Fraction
from functools import cache
from typing import Any

import numpy as np
import pyspiel

from bluffnash.engine import cards as C
from bluffnash.engine.actions import CHALLENGE, DECLINE, PASS, Action, Play
from bluffnash.engine.config import RulesConfig, get_config
from bluffnash.engine.infoset import extend_info, initial_tokens
from bluffnash.engine.observation import observe
from bluffnash.engine.state import GameState, apply, legal_actions, new_game

SHORT_NAME = "python_minibluff"


# --- action encoding -----------------------------------------------------------------------------


class ActionCodec:
    """Fixed integer ids for every action a config can ever produce.

    Ids 0-2 are Challenge, Decline, Pass; then every Play (card multiset of 1..max_play cards with
    at most ``num_suits`` of a rank, times every claimable rank). Ids never depend on the state,
    which OpenSpiel requires and which keeps strategy tables comparable across states.
    """

    def __init__(self, config: RulesConfig) -> None:
        plays = [
            Play(cards, claim)
            for size in range(1, config.max_play + 1)
            for cards in C.sub_multisets((config.num_suits,) * config.num_ranks, size)
            for claim in range(config.num_ranks)
        ]
        self.actions: tuple[Action, ...] = (CHALLENGE, DECLINE, PASS, *plays)
        self._ids = {a: i for i, a in enumerate(self.actions)}

    @property
    def num_actions(self) -> int:
        return len(self.actions)

    def encode(self, action: Action) -> int:
        return self._ids[action]

    def decode(self, action_id: int) -> Action:
        return self.actions[action_id]


# --- chance: the deal ----------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Deal:
    hands: tuple[C.Counts, ...]
    dead: C.Counts
    probability: Fraction


def _multinomial(*parts: int) -> int:
    return math.factorial(sum(parts)) // math.prod(math.factorial(p) for p in parts)


@cache
def enumerate_deals(config: RulesConfig) -> tuple[Deal, ...]:
    """Every distinct deal (as rank counts) with its exact probability under a uniform shuffle.

    A deal's probability = (physical card orders producing it) / (all orders); per rank, the
    ``num_suits`` copies split among the hands and the dead pile in multinomially many ways.
    """
    n, r, s = config.num_players, config.num_ranks, config.num_suits
    sizes = (*([config.hand_size] * n), config.dead_cards)
    total_ways = _multinomial(*sizes)
    splits = [p for p in itertools.product(range(s + 1), repeat=n + 1) if sum(p) == s]
    deals: list[Deal] = []

    def rec(rank: int, columns: list[tuple[int, ...]], remaining: tuple[int, ...]) -> None:
        if rank == r:
            if any(remaining):
                return
            groups = tuple(tuple(col[g] for col in columns) for g in range(n + 1))
            ways = math.prod(_multinomial(*col) for col in columns)
            deals.append(Deal(groups[:n], groups[n], Fraction(ways, total_ways)))
            return
        for split in splits:
            if all(a <= b for a, b in zip(split, remaining, strict=True)):
                rest = tuple(b - a for a, b in zip(split, remaining, strict=True))
                rec(rank + 1, [*columns, split], rest)

    rec(0, [], sizes)
    return tuple(deals)


# --- game, state, observer -----------------------------------------------------------------------


@dataclass(frozen=True, slots=True, eq=False)
class GameSpec:
    """Immutable per-game data each state needs. Shared, never copied, by ``state.clone()``
    (OpenSpiel's clone rebuilds the game object without our Python attributes)."""

    rules: RulesConfig
    codec: ActionCodec
    deals: tuple[Deal, ...]

    def __deepcopy__(self, memo: dict[int, object]) -> "GameSpec":
        return self


_GAME_TYPE = pyspiel.GameType(
    short_name=SHORT_NAME,
    long_name="MiniBluff (bluffnash engine)",
    dynamics=pyspiel.GameType.Dynamics.SEQUENTIAL,
    chance_mode=pyspiel.GameType.ChanceMode.EXPLICIT_STOCHASTIC,
    information=pyspiel.GameType.Information.IMPERFECT_INFORMATION,
    utility=pyspiel.GameType.Utility.ZERO_SUM,
    reward_model=pyspiel.GameType.RewardModel.TERMINAL,
    max_num_players=6,
    min_num_players=2,
    provides_information_state_string=True,
    provides_information_state_tensor=False,
    provides_observation_string=True,
    provides_observation_tensor=False,
    parameter_specification={"config": "mini6", "max_turns": 0, "rules": ""},
)


def rules_from_params(params: dict[str, Any]) -> RulesConfig:
    """``rules`` (``RulesConfig`` JSON) wins if given; otherwise a preset plus ``max_turns``."""
    if params.get("rules"):
        return RulesConfig.model_validate_json(str(params["rules"]))
    overrides = {"max_turns": params["max_turns"]} if params.get("max_turns") else {}
    return get_config(str(params.get("config", "mini6")), **overrides)


class MiniBluffGame(pyspiel.Game):  # type: ignore[misc]
    def __init__(self, params: dict[str, Any] | None = None) -> None:
        merged = {**_GAME_TYPE.parameter_specification, **(params or {})}
        rules = rules_from_params(merged)
        codec = ActionCodec(rules)
        info = pyspiel.GameInfo(
            num_distinct_actions=codec.num_actions,
            max_chance_outcomes=len(enumerate_deals(rules)),
            num_players=rules.num_players,
            min_utility=-1.0,
            max_utility=1.0,
            utility_sum=0.0,
            # each turn is one play/pass plus at most n-1 challenge decisions
            max_game_length=rules.max_turns * rules.num_players,
        )
        super().__init__(_GAME_TYPE, info, merged)
        self.spec = GameSpec(rules, codec, enumerate_deals(rules))
        self.rules = rules
        self.codec = codec
        self.deals = self.spec.deals

    def new_initial_state(self) -> "MiniBluffState":
        return MiniBluffState(self, self.spec)

    def make_py_observer(
        self, iig_obs_type: Any = None, params: dict[str, Any] | None = None
    ) -> "MiniBluffObserver":
        perfect_recall = iig_obs_type is not None and iig_obs_type.perfect_recall
        return MiniBluffObserver(perfect_recall)


class MiniBluffState(pyspiel.State):  # type: ignore[misc]
    def __init__(self, game: MiniBluffGame, spec: GameSpec) -> None:
        super().__init__(game)
        self._spec = spec
        self.engine_state: GameState | None = None
        self.infosets: tuple[str, ...] = ()
        """Per-player perfect-recall information state, extended one step at a time."""

    # -- OpenSpiel API --

    def current_player(self) -> int:
        if self.engine_state is None:
            return int(pyspiel.PlayerId.CHANCE)
        if self.engine_state.is_terminal:
            return int(pyspiel.PlayerId.TERMINAL)
        return self.engine_state.current_player

    def _legal_actions(self, player: int) -> list[int]:
        assert self.engine_state is not None
        codec = self._spec.codec
        return sorted(codec.encode(a) for a in legal_actions(self.engine_state))

    def chance_outcomes(self) -> list[tuple[int, float]]:
        return [(i, float(d.probability)) for i, d in enumerate(self._spec.deals)]

    def _apply_action(self, action: int) -> None:
        if self.engine_state is None:
            deal = self._spec.deals[action]
            self.engine_state = new_game(self._spec.rules, deal.hands, deal.dead)
            n = self._spec.rules.num_players
            self.infosets = tuple(initial_tokens(self.engine_state, p) for p in range(n))
            return
        before = self.engine_state
        after = apply(before, self._spec.codec.decode(action))
        self.engine_state = after
        self.infosets = tuple(
            extend_info(info, before, after, p) for p, info in enumerate(self.infosets)
        )

    def _action_to_string(self, player: int, action: int) -> str:
        if player == pyspiel.PlayerId.CHANCE:
            deal = self._spec.deals[action]
            hands = "|".join(C.format_counts(h) for h in deal.hands)
            return f"Deal({hands} dead {C.format_counts(deal.dead)})"
        match self._spec.codec.decode(action):
            case Play(cards, claim):
                return f"Play({C.format_counts(cards)} as {C.rank_name(claim)})"
            case other:
                return type(other).__name__

    def is_terminal(self) -> bool:
        return self.engine_state is not None and self.engine_state.is_terminal

    def returns(self) -> list[float]:
        if self.engine_state is None:
            return [0.0] * self._spec.rules.num_players
        return list(self.engine_state.returns())

    def __str__(self) -> str:
        """Debug summary only; not a unique state key (omits pile, dead cards and history)."""
        if self.engine_state is None:
            return "<chance: deal>"
        s = self.engine_state
        hands = " | ".join(C.format_counts(h) for h in s.hands)
        return f"turn {s.turn} {s.phase.value} p{s.current_player} hands [{hands}]"


class MiniBluffObserver:
    """String-only observer. Perfect recall -> information state; otherwise the Markov view."""

    def __init__(self, perfect_recall: bool) -> None:
        self.perfect_recall = perfect_recall
        self.tensor = np.zeros(0, np.float32)
        self.dict: dict[str, np.ndarray] = {}

    def set_from(self, state: MiniBluffState, player: int) -> None:
        pass

    def string_from(self, state: MiniBluffState, player: int) -> str:
        if state.engine_state is None:
            return f"p{player}:undealt"
        if self.perfect_recall:
            return state.infosets[player]
        obs = observe(state.engine_state, player)
        pending = f" pending:{obs.pending}" if obs.pending else ""
        return (
            f"p{player} hand:{C.format_counts(obs.hand)} sizes:{obs.hand_sizes}"
            f" pile:{obs.pile_size} turn:{obs.turn} rank:{obs.required_rank}"
            f" round:{obs.round_rank}{pending}"
        )


pyspiel.register_game(_GAME_TYPE, MiniBluffGame)

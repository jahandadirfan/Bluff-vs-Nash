"""Game state and rules: the single implementation of Bluff that every other module calls.

A game is a sequence of immutable ``GameState`` values; ``apply(state, action)`` returns the next
one. Every decision is an explicit action, including challenge decisions and forced passes. No step
happens automatically, which keeps the engine a clean extensive-form game for OpenSpiel and
CFR.

Turn flow:
  PLAY       current player plays cards with a claim (or passes)
  CHALLENGE  opponents, in turn order from the claimer's left, each challenge or decline;
             the first challenge resolves the claim. With ``next_only`` only the next player
             decides.
  -> next PLAY, or TERMINAL when someone wins or the turn cap is reached (draw).
"""

from dataclasses import dataclass, replace
from enum import Enum

import numpy as np

from bluffnash.engine import cards as C
from bluffnash.engine.actions import (
    CHALLENGE,
    DECLINE,
    PASS,
    Action,
    Challenge,
    Decline,
    Pass,
    Play,
)
from bluffnash.engine.config import RulesConfig
from bluffnash.engine.events import (
    ChallengeEvent,
    DeclineEvent,
    PassEvent,
    PlayEvent,
    PublicEvent,
    RevealEvent,
    SetAsideEvent,
)


class IllegalActionError(ValueError):
    """An action that is not in ``legal_actions(state)``."""


class Phase(Enum):
    PLAY = "play"
    CHALLENGE = "challenge"
    TERMINAL = "terminal"


@dataclass(frozen=True, slots=True)
class PendingClaim:
    """The play currently open to challenge."""

    claimer: int
    play: Play


HandChange = tuple[int, C.Counts]
"""(number of public events when the change happened, hand after it)."""


@dataclass(frozen=True, slots=True)
class GameState:
    config: RulesConfig
    hands: tuple[C.Counts, ...]
    dead: C.Counts
    """Cards dealt to nobody; never enter play."""
    pile: C.Counts
    discard: C.Counts
    """same_rank mode: piles set aside face down after everyone passed."""
    phase: Phase
    current_player: int
    """Player to act: the player making a play (PLAY) or deciding whether to challenge."""
    turn: int
    """Completed turns (plays and passes). The game is drawn when this reaches ``max_turns``."""
    required_rank: int
    """sequence mode: the rank the next play must claim."""
    round_rank: int | None
    """same_rank mode: the current round's rank; None means the leader chooses."""
    round_last_player: int | None
    """same_rank mode: last player to play in the current round."""
    passes_in_row: int
    pending: PendingClaim | None
    winner: int | None
    history: tuple[PublicEvent, ...]
    hand_log: tuple[tuple[HandChange, ...], ...]
    """Per player, private: (public events so far, new hand) each time their hand changed, starting
    with the dealt hand at 0. What the player remembers about their own cards (perfect recall)."""

    def __deepcopy__(self, memo: dict[int, object]) -> "GameState":
        return self  # immutable: OpenSpiel's state.clone() deep-copies, sharing is safe and fast

    @property
    def is_terminal(self) -> bool:
        return self.phase is Phase.TERMINAL

    @property
    def hand_sizes(self) -> tuple[int, ...]:
        return tuple(C.total(h) for h in self.hands)

    def returns(self) -> tuple[float, ...]:
        """Zero-sum rewards: winner +1, others share -1. Zero for a draw or an unfinished game."""
        n = self.config.num_players
        if self.winner is None:
            return (0.0,) * n
        return tuple(1.0 if p == self.winner else -1.0 / (n - 1) for p in range(n))


# --- setup -------------------------------------------------------------------------------------


def deal(config: RulesConfig, rng: np.random.Generator) -> tuple[tuple[C.Counts, ...], C.Counts]:
    """Shuffle and deal. Returns (hands, dead cards)."""
    deck = np.repeat(np.arange(config.num_ranks), config.num_suits)
    rng.shuffle(deck)
    h = config.hand_size
    hands = tuple(
        C.from_ranks(deck[p * h : (p + 1) * h].tolist(), config.num_ranks)
        for p in range(config.num_players)
    )
    dead = C.from_ranks(deck[config.num_players * h :].tolist(), config.num_ranks)
    return hands, dead


def new_game(
    config: RulesConfig,
    hands: tuple[C.Counts, ...],
    dead: C.Counts,
    first_player: int = 0,
) -> GameState:
    """Start a game from an explicit deal (used for duplicate deals and tests)."""
    n, r = config.num_players, config.num_ranks
    if len(hands) != n or any(len(hand) != r for hand in (*hands, dead)):
        raise ValueError(f"deal must have {n} hands and a dead pile, each with {r} ranks")
    if any(C.total(hand) != config.hand_size for hand in hands):
        raise ValueError(f"every hand must hold {config.hand_size} cards")
    per_rank = C.add(dead, tuple(sum(col) for col in zip(*hands, strict=True)))
    if any(count != config.num_suits for count in per_rank):
        raise ValueError(f"each rank must appear exactly {config.num_suits} times, got {per_rank}")
    if not 0 <= first_player < n:
        raise ValueError(f"first_player must be in [0, {n})")
    return GameState(
        config=config,
        hands=tuple(hands),
        dead=dead,
        pile=C.zeros(r),
        discard=C.zeros(r),
        phase=Phase.PLAY,
        current_player=first_player,
        turn=0,
        required_rank=0,
        round_rank=None,
        round_last_player=None,
        passes_in_row=0,
        pending=None,
        winner=None,
        history=(),
        hand_log=tuple(((0, hand),) for hand in hands),
    )


def new_random_game(
    config: RulesConfig, rng: np.random.Generator, first_player: int = 0
) -> GameState:
    hands, dead = deal(config, rng)
    return new_game(config, hands, dead, first_player)


# --- legal actions -----------------------------------------------------------------------------


def _play_sizes(config: RulesConfig, cards_in_hand: int) -> range:
    if cards_in_hand >= config.min_play:
        return range(config.min_play, min(config.max_play, cards_in_hand) + 1)
    if config.allow_single_final:
        return range(cards_in_hand, cards_in_hand + 1)  # play the short hand out whole
    return range(0)


def _claimable_ranks(state: GameState) -> range | tuple[int, ...]:
    if state.config.claim_mode == "sequence":
        return (state.required_rank,)
    if state.round_rank is None:
        return range(state.config.num_ranks)  # round leader picks any rank
    return (state.round_rank,)


def legal_actions(state: GameState) -> list[Action]:
    """All legal actions for ``state.current_player``, in a fixed deterministic order."""
    if state.phase is Phase.TERMINAL:
        return []
    if state.phase is Phase.CHALLENGE:
        return [CHALLENGE, DECLINE]
    hand = state.hands[state.current_player]
    sizes = _play_sizes(state.config, C.total(hand))
    actions: list[Action] = [
        Play(cards, claim)
        for claim in _claimable_ranks(state)
        for size in sizes
        for cards in C.sub_multisets(hand, size)
    ]
    following = state.config.claim_mode == "same_rank" and state.round_rank is not None
    if following or not actions:
        actions.append(PASS)
    return actions


# --- transitions -------------------------------------------------------------------------------


def is_legal(state: GameState, action: Action) -> bool:
    """Same answer as ``action in legal_actions(state)``, without listing every action."""
    if state.phase is Phase.TERMINAL:
        return False
    if state.phase is Phase.CHALLENGE:
        return isinstance(action, Challenge | Decline)
    sizes = _play_sizes(state.config, C.total(state.hands[state.current_player]))
    if isinstance(action, Play):
        return (
            len(action.cards) == state.config.num_ranks
            and all(c >= 0 for c in action.cards)
            and action.claim in _claimable_ranks(state)
            and action.size in sizes
            and C.contains(state.hands[state.current_player], action.cards)
        )
    if isinstance(action, Pass):
        following = state.config.claim_mode == "same_rank" and state.round_rank is not None
        return following or len(sizes) == 0  # no sizes means no legal play exists
    return False


def apply(state: GameState, action: Action) -> GameState:
    """Return the state after ``action``. Raises ``IllegalActionError`` for an illegal action."""
    if not is_legal(state, action):
        raise IllegalActionError(f"{action} is not legal in phase {state.phase.value}")
    if state.phase is Phase.PLAY:
        new = _apply_play(state, action) if isinstance(action, Play) else _apply_pass(state)
    elif isinstance(action, Challenge):
        new = _resolve_challenge(state)
    else:
        assert isinstance(action, Decline)
        new = _apply_decline(state)
    return _log_hand_changes(state, new)


def _log_hand_changes(before: GameState, after: GameState) -> GameState:
    """Append to each player's private hand log if their hand changed in this step."""
    if after.hands == before.hands:
        return after
    seen = len(after.history)
    log = tuple(
        entries if new == old else (*entries, (seen, new))
        for entries, old, new in zip(after.hand_log, before.hands, after.hands, strict=True)
    )
    return replace(after, hand_log=log)


def _next(state: GameState, player: int) -> int:
    return (player + 1) % state.config.num_players


def _with_hand(hands: tuple[C.Counts, ...], player: int, hand: C.Counts) -> tuple[C.Counts, ...]:
    return (*hands[:player], hand, *hands[player + 1 :])


def _apply_play(state: GameState, play: Play) -> GameState:
    p = state.current_player
    new = replace(
        state,
        hands=_with_hand(state.hands, p, C.sub(state.hands[p], play.cards)),
        pile=C.add(state.pile, play.cards),
        phase=Phase.CHALLENGE,
        current_player=_next(state, p),
        pending=PendingClaim(p, play),
        history=(*state.history, PlayEvent(p, play.size, play.claim)),
    )
    if state.config.claim_mode == "sequence":
        return replace(new, required_rank=(play.claim + 1) % state.config.num_ranks)
    return replace(new, round_rank=play.claim, round_last_player=p, passes_in_row=0)


def _apply_pass(state: GameState) -> GameState:
    p = state.current_player
    new = replace(state, current_player=_next(state, p), history=(*state.history, PassEvent(p)))
    if state.config.claim_mode == "same_rank" and state.round_rank is not None:
        passes = state.passes_in_row + 1
        if passes < state.config.num_players - 1:
            new = replace(new, passes_in_row=passes)
        else:  # everyone else passed: pile leaves play, last player to play leads
            leader = state.round_last_player
            assert leader is not None
            new = replace(
                new,
                discard=C.add(state.discard, state.pile),
                pile=C.zeros(state.config.num_ranks),
                current_player=leader,
                round_rank=None,
                round_last_player=None,
                passes_in_row=0,
                history=(*new.history, SetAsideEvent(C.total(state.pile), leader)),
            )
    return _end_turn(new)


def _apply_decline(state: GameState) -> GameState:
    pending = state.pending
    assert pending is not None
    decider = state.current_player
    new = replace(state, history=(*state.history, DeclineEvent(decider)))
    if state.config.challenge_rights == "any":
        after = _next(state, decider)
        if after != pending.claimer:
            return replace(new, current_player=after)
    # Window closed with no challenge.
    if C.total(state.hands[pending.claimer]) == 0:
        return _end_turn(replace(new, winner=pending.claimer))
    return _end_turn(replace(new, current_player=_next(state, pending.claimer)))


def _resolve_challenge(state: GameState) -> GameState:
    pending = state.pending
    assert pending is not None
    challenger, claimer = state.current_player, pending.claimer
    lie = pending.play.is_lie
    taker = claimer if lie else challenger
    new = replace(
        state,
        hands=_with_hand(state.hands, taker, C.add(state.hands[taker], state.pile)),
        pile=C.zeros(state.config.num_ranks),
        history=(
            *state.history,
            ChallengeEvent(challenger),
            RevealEvent(claimer, challenger, pending.play.cards, lie, taker),
        ),
    )
    if not lie and C.total(state.hands[claimer]) == 0:
        return _end_turn(replace(new, winner=claimer))
    if state.config.claim_mode == "sequence":
        return _end_turn(replace(new, current_player=_next(state, claimer)))
    leader = challenger if lie else claimer  # same_rank: challenge winner leads a new round
    return _end_turn(
        replace(
            new, current_player=leader, round_rank=None, round_last_player=None, passes_in_row=0
        )
    )


def _end_turn(state: GameState) -> GameState:
    turn = state.turn + 1
    new = replace(state, turn=turn, pending=None, phase=Phase.PLAY)
    if new.winner is not None or turn >= state.config.max_turns:
        return replace(new, phase=Phase.TERMINAL)
    return new

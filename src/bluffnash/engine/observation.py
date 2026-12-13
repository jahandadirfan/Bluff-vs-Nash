"""What one player can see. The only thing players, prompts and the MCP server may read.

Built field by field from public state plus the viewer's own hand, so hidden information (other
hands, dead cards, face-down pile contents) cannot leak in by accident.
"""

from dataclasses import dataclass

from bluffnash.engine.cards import Counts, total
from bluffnash.engine.config import RulesConfig
from bluffnash.engine.events import PublicEvent
from bluffnash.engine.state import GameState, HandChange, Phase


@dataclass(frozen=True, slots=True)
class PublicClaim:
    """The pending claim as everyone sees it: who, how many cards, which rank. Not the cards."""

    claimer: int
    count: int
    claim: int


@dataclass(frozen=True, slots=True)
class Observation:
    player: int
    config: RulesConfig
    phase: Phase
    current_player: int
    hand: Counts
    hand_sizes: tuple[int, ...]
    pile_size: int
    turn: int
    required_rank: int | None
    """sequence mode only."""
    round_rank: int | None
    """same_rank mode only; None when the leader is choosing."""
    pending: PublicClaim | None
    history: tuple[PublicEvent, ...]
    hand_log: tuple[HandChange, ...]
    """This player's own hand after each change, keyed by public events so far (perfect recall)."""


def observe(state: GameState, player: int) -> Observation:
    if not 0 <= player < state.config.num_players:
        raise ValueError(f"player {player} out of range for {state.config.num_players} players")
    pending = state.pending
    sequence = state.config.claim_mode == "sequence"
    return Observation(
        player=player,
        config=state.config,
        phase=state.phase,
        current_player=state.current_player,
        hand=state.hands[player],
        hand_sizes=state.hand_sizes,
        pile_size=total(state.pile),
        turn=state.turn,
        required_rank=state.required_rank if sequence else None,
        round_rank=None if sequence else state.round_rank,
        pending=None
        if pending is None
        else PublicClaim(pending.claimer, pending.play.size, pending.play.claim),
        history=state.history,
        hand_log=state.hand_log[player],
    )

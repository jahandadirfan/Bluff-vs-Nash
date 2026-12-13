"""Structural invariants of a game state, checked by tests and the soak script."""

from bluffnash.engine import cards as C
from bluffnash.engine.state import GameState, Phase


class InvariantError(AssertionError):
    pass


def check_invariants(state: GameState) -> None:
    cfg = state.config
    piles = (*state.hands, state.dead, state.pile, state.discard)
    if any(v < 0 for counts in piles for v in counts):
        raise InvariantError("negative card count")
    per_rank = tuple(sum(col) for col in zip(*piles, strict=True))
    if per_rank != (cfg.num_suits,) * cfg.num_ranks:
        raise InvariantError(f"cards created or destroyed: per-rank totals {per_rank}")
    if C.total(state.dead) != cfg.dead_cards:
        raise InvariantError("dead cards changed")
    if not 0 <= state.turn <= cfg.max_turns:
        raise InvariantError(f"turn {state.turn} outside [0, {cfg.max_turns}]")
    if (state.pending is not None) != (state.phase is Phase.CHALLENGE):
        raise InvariantError("pending claim must exist exactly during the challenge phase")
    if state.pending is not None and state.current_player == state.pending.claimer:
        raise InvariantError("claimer cannot challenge their own claim")
    finished = state.winner is not None or state.turn >= cfg.max_turns
    if finished != state.is_terminal:
        raise InvariantError("terminal iff someone won or the turn cap was reached")
    if state.winner is not None and C.total(state.hands[state.winner]) != 0:
        raise InvariantError("winner still holds cards")
    empty_hand = any(C.total(h) == 0 for h in state.hands)
    if empty_hand and not state.is_terminal and state.phase is not Phase.CHALLENGE:
        raise InvariantError("a player with no cards outside a challenge window")
    if any(log[-1][1] != hand for log, hand in zip(state.hand_log, state.hands, strict=True)):
        raise InvariantError("hand log out of step with the hands")
    if cfg.claim_mode == "sequence" and state.round_rank is not None:
        raise InvariantError("round_rank used in sequence mode")

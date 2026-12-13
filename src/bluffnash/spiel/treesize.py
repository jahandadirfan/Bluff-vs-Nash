"""Game-tree size measurement (used by ``scripts/tree_size.py`` and tests).

``count_histories`` counts decision and terminal nodes exactly, with memoisation: two states
with the same future (same hands, pile, turn, claim, whose move) have identical subtrees, so
each distinct position is expanded once. ``count_infosets`` enumerates every history to count
perfect-recall information sets, so it is only feasible for small trees.
"""

from dataclasses import replace
from functools import cache

from bluffnash.engine import cards as C
from bluffnash.engine.config import RulesConfig
from bluffnash.engine.infoset import extend_info, initial_tokens
from bluffnash.engine.state import GameState, apply, legal_actions, new_game
from bluffnash.spiel.minibluff import enumerate_deals


def markov_key(state: GameState) -> GameState:
    """What determines the future of the game: the state without its history (public and private
    hand logs). Dead and set-aside
    cards never come back into play, so they are blanked too (more subtrees are shared)."""
    blank = C.zeros(state.config.num_ranks)
    fresh_log = tuple(((0, hand),) for hand in state.hands)  # the past only, reset to now
    return replace(state, history=(), hand_log=fresh_log, dead=blank, discard=blank)


def count_histories(config: RulesConfig) -> tuple[tuple[int, ...], int]:
    n = config.num_players

    @cache
    def subtree(key: GameState) -> tuple[tuple[int, ...], int]:
        if key.is_terminal:
            return (0,) * n, 1
        decisions = [0] * n
        decisions[key.current_player] = 1
        terminals = 0
        for action in legal_actions(key):
            sub_dec, sub_term = subtree(markov_key(apply(key, action)))
            decisions = [a + b for a, b in zip(decisions, sub_dec, strict=True)]
            terminals += sub_term
        return tuple(decisions), terminals

    totals, terminal_total = [0] * n, 0
    for deal in enumerate_deals(config):
        dec, term = subtree(markov_key(new_game(config, deal.hands, deal.dead)))
        totals = [a + b for a, b in zip(totals, dec, strict=True)]
        terminal_total += term
    return tuple(totals), terminal_total


def count_infosets(config: RulesConfig) -> tuple[tuple[int, ...], int]:
    n = config.num_players
    seen: list[set[str]] = [set() for _ in range(n)]
    pairs = 0
    for deal in enumerate_deals(config):
        root = new_game(config, deal.hands, deal.dead)
        stack = [(root, tuple(initial_tokens(root, p) for p in range(n)))]
        while stack:
            state, infos = stack.pop()
            if state.is_terminal:
                continue
            moves = legal_actions(state)
            p = state.current_player
            if infos[p] not in seen[p]:
                seen[p].add(infos[p])
                pairs += len(moves)
            for action in moves:
                child = apply(state, action)
                child_infos = tuple(
                    extend_info(info, state, child, q) for q, info in enumerate(infos)
                )
                stack.append((child, child_infos))
    return tuple(len(s) for s in seen), pairs

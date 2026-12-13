"""LLM prompts: no hidden information, exact own-play recall, options matching legal moves."""

from dataclasses import replace

import numpy as np
from hypothesis import assume, given, settings
from hypothesis import strategies as st

from bluffnash.engine import cards as C
from bluffnash.engine.actions import CHALLENGE, DECLINE, PASS, Play
from bluffnash.engine.config import MINI6, MINI8, get_config
from bluffnash.engine.observation import observe
from bluffnash.engine.state import GameState, apply, legal_actions, new_game, new_random_game
from bluffnash.llm.prompt import decision_prompt, history_lines, option_text, rules_prompt

CONFIGS = [MINI6, MINI8, get_config("mini8", claim_mode="same_rank", num_players=3, hand_size=2)]


def trajectory(config_index: int, seed: int) -> list[GameState]:
    rng = np.random.default_rng(seed)
    states = [new_random_game(CONFIGS[config_index], rng)]
    while not states[-1].is_terminal:
        legal = legal_actions(states[-1])
        states.append(apply(states[-1], legal[int(rng.integers(len(legal)))]))
    return states


@settings(max_examples=80, deadline=None)
@given(st.integers(0, len(CONFIGS) - 1), st.integers(0, 2**32 - 1), st.data())
def test_prompt_ignores_hidden_cards(index: int, seed: int, data: st.DataObject) -> None:
    """Swapping a card between an opponent's hand and the dead cards never changes the prompt."""
    states = [s for s in trajectory(index, seed) if not s.is_terminal]
    s = data.draw(st.sampled_from(states))
    cfg = s.config
    viewer = s.current_player
    opponent = data.draw(st.sampled_from([p for p in range(cfg.num_players) if p != viewer]))
    pairs = [
        (a, b)
        for a in range(cfg.num_ranks)
        if s.hands[opponent][a] > 0
        for b in range(cfg.num_ranks)
        if s.dead[b] > 0 and a != b
    ]
    assume(pairs)
    a, b = data.draw(st.sampled_from(pairs))
    one_a, one_b = C.from_ranks([a], cfg.num_ranks), C.from_ranks([b], cfg.num_ranks)
    hands = list(s.hands)
    hands[opponent] = C.add(C.sub(hands[opponent], one_a), one_b)
    logs = list(s.hand_log)
    logs[opponent] = (*logs[opponent][:-1], (logs[opponent][-1][0], hands[opponent]))
    alt = replace(
        s, hands=tuple(hands), dead=C.add(C.sub(s.dead, one_b), one_a), hand_log=tuple(logs)
    )
    legal = legal_actions(s)
    assert decision_prompt(observe(s, viewer), legal) == decision_prompt(
        observe(alt, viewer), legal
    )


@settings(max_examples=60, deadline=None)
@given(st.integers(0, len(CONFIGS) - 1), st.integers(0, 2**32 - 1))
def test_options_are_the_legal_moves_in_order(index: int, seed: int) -> None:
    for s in trajectory(index, seed)[:-1]:
        legal = legal_actions(s)
        prompt = decision_prompt(observe(s, s.current_player), legal)
        listed = [line for line in prompt.splitlines() if line[:1].isdigit()]
        assert listed == [f"{i}. {option_text(a)}" for i, a in enumerate(legal, start=1)]
        assert len(set(listed)) == len(listed), "two options rendered identically"


def test_history_recalls_own_lies_and_pickups() -> None:
    s = new_game(MINI6, ((1, 0, 1), (1, 1, 0)), (0, 1, 1))  # p0: A,3  p1: A,2
    s = apply(s, Play(cards=(0, 0, 1), claim=0))  # p0 plays the 3 claiming an A: a lie
    s = apply(s, CHALLENGE)  # p1 catches it; p0 picks the 3 back up
    lines = history_lines(observe(s, 0))
    assert "You played 1 card, claiming 1 x A (you actually played 3: a lie)." in lines
    assert "The cards were 3: the claim was a lie. You picked up the pile." in lines
    assert lines[-1] == "Your hand is now: A, 3."
    # the opponent sees the reveal but never p0's hand
    assert all("A, 3" not in line for line in history_lines(observe(s, 1)))


def test_rules_prompt_is_identical_for_every_decision() -> None:
    texts = {rules_prompt(s.config) for s in trajectory(0, 7)}
    assert len(texts) == 1
    assert "8 turns" in texts.pop()


def test_challenge_decision_and_pass_options_render() -> None:
    s = new_game(MINI6, ((1, 0, 1), (1, 1, 0)), (0, 1, 1))
    s = apply(s, Play(cards=(1, 0, 0), claim=0))
    prompt = decision_prompt(observe(s, 1), legal_actions(s))
    assert "Decision: Player 0 just claimed 1 x A. Do you challenge?" in prompt
    assert option_text(CHALLENGE).startswith("Challenge")
    assert option_text(DECLINE) == "Let the claim stand"
    assert option_text(PASS) == "Pass"


def test_rules_prompt_describes_same_rank_and_multiplayer_rules() -> None:
    cfg = get_config("mini8", claim_mode="same_rank", num_players=3, hand_size=2)
    text = rules_prompt(cfg)
    assert "claim the same rank or pass" in text
    assert "each other player, in turn order" in text
    nxt = rules_prompt(cfg.model_copy(update={"challenge_rights": "next_only"}))
    assert "only the next player" in nxt

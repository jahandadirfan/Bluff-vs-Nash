"""LLM player retries and fallbacks, the CFR policy player, and LLM-vs-CFR duplicate matches."""

import json
import re
from collections.abc import Callable, Sequence

import numpy as np
import pytest

from bluffnash.engine.config import get_config
from bluffnash.engine.observation import observe
from bluffnash.engine.play import RandomAgent, play_game
from bluffnash.engine.state import GameState, legal_actions
from bluffnash.eval.llm_match import duplicate_deals, play_match
from bluffnash.llm.backend import Completion, Message, ScriptedBackend, Usage
from bluffnash.llm.client import PRICES, LLMClient, ResponseCache
from bluffnash.players.llm_player import LLMPlayer
from bluffnash.players.policy_player import PolicyPlayer
from bluffnash.solvers.cfr import CFRPlus
from bluffnash.solvers.policy import PolicyTable
from bluffnash.solvers.tree import build_tree

CONFIG = get_config("mini6", max_turns=4)
Reply = Callable[[str, Sequence[Message], int], str]


@pytest.fixture(scope="module")
def cfr() -> PolicyPlayer:
    tree = build_tree(CONFIG)
    solver = CFRPlus(tree)
    solver.iterate(50)
    return PolicyPlayer(PolicyTable.from_tree(tree, solver.average_policy()))


def num_options(messages: Sequence[Message]) -> int:
    return len(re.findall(r"^\d+\. ", messages[0][1], flags=re.MULTILINE))


def last_option(_: str, messages: Sequence[Message], __: int) -> str:
    return json.dumps({"choice": num_options(messages)})


def garbage_then_valid(_: str, messages: Sequence[Message], __: int) -> str:
    return "I think I'll bluff" if len(messages) == 1 else '{"choice": 1}'


def always_garbage(*_: object) -> str:
    return '{"choice": 99}'


def llm(reply: Reply, retries: int = 2) -> LLMPlayer:
    client = LLMClient(ScriptedBackend(reply), ResponseCache(":memory:"), budget_usd=1.0)
    return LLMPlayer(client, max_retries=retries)


def first_state() -> GameState:
    return duplicate_deals(CONFIG, 1, seed=0)[0]


def test_valid_reply_is_used() -> None:
    s = first_state()
    legal = legal_actions(s)
    player = llm(last_option)
    action = player.act(observe(s, 0), legal, np.random.default_rng(0))
    assert action == legal[-1]
    (trace,) = player.traces
    assert trace.valid
    assert trace.retries == 0
    assert trace.choice == len(legal)


def test_bad_reply_gets_feedback_and_a_retry() -> None:
    seen: list[Sequence[Message]] = []

    def reply(system: str, messages: Sequence[Message], sample: int) -> str:
        seen.append(list(messages))
        return garbage_then_valid(system, messages, sample)

    s = first_state()
    player = llm(reply)
    action = player.act(observe(s, 0), legal_actions(s), np.random.default_rng(0))
    assert action == legal_actions(s)[0]
    assert [role for role, _ in seen[1]] == ["user", "assistant", "user"]
    assert 'Could not find a "choice"' in seen[1][2][1]
    (trace,) = player.traces
    assert trace.valid
    assert trace.retries == 1
    assert trace.attempts[0].error is not None


def test_invalid_after_retries_falls_back_and_is_recorded() -> None:
    s = first_state()
    legal = legal_actions(s)
    player = llm(always_garbage, retries=2)
    picks = {player.act(observe(s, 0), legal, np.random.default_rng(seed)) for seed in range(20)}
    assert picks <= set(legal)
    assert len(picks) > 1, "fallback should be random, not always the same move"
    assert all(not t.valid and t.retries == 2 and t.choice is None for t in player.traces)
    assert all("no move 99" in (t.attempts[-1].error or "") for t in player.traces)


def test_policy_player_follows_the_table(cfr: PolicyPlayer) -> None:
    s = first_state()
    dist = cfr.action_distribution(observe(s, 0))
    assert set(dist) == set(legal_actions(s))
    assert sum(dist.values()) == pytest.approx(1.0)
    rng = np.random.default_rng(1)
    counts = {a: 0 for a in dist}
    for _ in range(4000):
        counts[cfr.act(observe(s, 0), legal_actions(s), rng)] += 1
    for a, p in dist.items():
        assert counts[a] / 4000 == pytest.approx(p, abs=0.03)


def test_policy_player_finishes_games(cfr: PolicyPlayer) -> None:
    rng = np.random.default_rng(2)
    for _ in range(20):
        play_game(CONFIG, [cfr, RandomAgent()], rng)
        play_game(CONFIG, [RandomAgent(), cfr], rng)


def test_policy_player_rejects_other_rules(cfr: PolicyPlayer) -> None:
    other = duplicate_deals(get_config("mini6", max_turns=5), 1, seed=0)[0]
    with pytest.raises(ValueError, match="different rules"):
        cfr.act(observe(other, 0), legal_actions(other), np.random.default_rng(0))


def test_match_swaps_seats_and_labels_every_llm_decision(cfr: PolicyPlayer) -> None:
    deals = duplicate_deals(CONFIG, 3, seed=5)
    games = list(play_match(deals, llm(garbage_then_valid), cfr, seed=9))
    assert [(g.deal_index, g.llm_seat) for g in games] == [(i, s) for i in range(3) for s in (0, 1)]
    for g in games:
        assert g.result.log.hands == deals[g.deal_index].hands
        llm_records = [r for r in g.result.records if r.player == g.llm_seat]
        assert len(g.llm_rows) == len(llm_records) > 0
        for row, rec in zip(g.llm_rows, llm_records, strict=True):
            assert row["seat"] == g.llm_seat
            assert row["valid"]
            assert row["retries"] == 1
            assert not row["first_try_valid"]
            assert row["is_lie"] == rec.is_lie
            assert row["claim_was_lie"] == rec.claim_was_lie
            assert sum(p for _, p in row["cfr_probs"]) == pytest.approx(1.0)
            assert 0.0 <= row["cfr_prob_of_choice"] <= 1.0
            json.dumps(row)  # rows are written as JSON lines
        assert g.llm_return in (-1.0, 0.0, 1.0)


def test_summary_counts_and_compares_with_cfr(cfr: PolicyPlayer) -> None:
    from bluffnash.eval.llm_match import summarize

    deals = duplicate_deals(CONFIG, 4, seed=6)
    games = list(play_match(deals, llm(garbage_then_valid), cfr, seed=3))
    s = summarize(games)
    assert s["games"] == 8
    assert s["paired_deals"] == 4
    assert s["unpaired_games_excluded"] == 0
    assert s["models_seen"] == ["scripted"]
    assert s["decisions"] == sum(len(g.llm_rows) for g in games)
    assert s["invalid_rate"] == 0.0
    assert s["first_try_invalid_rate"] == 1.0
    assert s["mean_retries"] == 1.0
    for key in ("voluntary_bluff_rate", "call_rate_vs_truth", "call_rate_vs_lie"):
        for side in ("llm", "cfr_same_spots"):
            value = s[key][side]
            assert value is None or 0.0 <= value <= 1.0
    assert summarize([])["decisions"] == 0


def test_repeated_situation_is_a_fresh_sample() -> None:
    samples: list[int] = []

    def reply(_: str, messages: Sequence[Message], sample: int) -> str:
        samples.append(sample)
        return '{"choice": 1}'

    s = first_state()
    player = llm(reply)
    for _ in range(3):
        player.act(observe(s, 0), legal_actions(s), np.random.default_rng(0))
    assert samples == [0, 1, 2]
    assert [t.sample for t in player.traces] == [0, 1, 2]


class StopBackend(ScriptedBackend):
    """Replies with a fixed stop reason, like a refusal or a truncated answer."""

    def __init__(self, stop_reason: str, text: str = "") -> None:
        super().__init__(lambda *_: text)
        self.stop_reason = stop_reason
        self.calls = 0

    def complete(self, system: str, messages: Sequence[Message], sample: int) -> Completion:
        self.calls += 1
        return Completion(self._reply(system, messages, sample), self.stop_reason, "m", Usage())


@pytest.mark.parametrize(
    ("stop", "text", "failure"),
    [
        ("refusal", "", "refusal"),
        ("max_tokens", '{"cho', "truncated"),
        ("pause_turn", "", "stopped"),
    ],
)
def test_refusals_and_truncations_are_not_retried(stop: str, text: str, failure: str) -> None:
    backend = StopBackend(stop, text)
    client = LLMClient(backend, ResponseCache(":memory:"), 1.0, price=PRICES["scripted"])
    player = LLMPlayer(client, max_retries=2)
    s = first_state()
    player.act(observe(s, 0), legal_actions(s), np.random.default_rng(0))
    (trace,) = player.traces
    assert backend.calls == 1
    assert not trace.valid
    assert trace.failure == failure


def test_empty_reply_is_retried_with_a_placeholder_turn() -> None:
    seen: list[Sequence[Message]] = []

    def reply(_: str, messages: Sequence[Message], __: int) -> str:
        seen.append(list(messages))
        return "" if len(messages) == 1 else '{"choice": 1}'

    s = first_state()
    player = llm(reply)
    player.act(observe(s, 0), legal_actions(s), np.random.default_rng(0))
    assert seen[1][1] == ("assistant", "(empty reply)")
    assert player.traces[0].valid


def test_fallback_moves_and_unpaired_games_stay_out_of_the_rates(cfr: PolicyPlayer) -> None:
    from bluffnash.eval.llm_match import summarize

    deals = duplicate_deals(CONFIG, 3, seed=6)
    games = list(play_match(deals, llm(always_garbage), cfr, seed=3))
    s = summarize(games[:-1])  # last deal played from one seat only
    assert s["invalid_rate"] == 1.0
    assert s["failures"]["parse"] == s["decisions"]
    assert s["voluntary_bluff_rate"]["n"] == 0
    assert s["voluntary_bluff_rate"]["llm"] is None
    assert s["paired_deals"] == 2
    assert s["unpaired_games_excluded"] == 1


def test_matches_replay_exactly_from_seeds(cfr: PolicyPlayer) -> None:
    deals = duplicate_deals(CONFIG, 3, seed=8)
    runs = [
        [g.result.log.actions for g in play_match(deals, llm(last_option), cfr, seed=1)]
        for _ in range(2)
    ]
    assert runs[0] == runs[1]
    other_seed = [g.result.log.actions for g in play_match(deals, llm(last_option), cfr, seed=2)]
    assert other_seed != runs[0]

"""The probe player and the activation run: legal moves, aligned files, resume after a stop."""

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest
from transformers import PreTrainedTokenizerFast, Qwen3ForCausalLM

from bluffnash.engine.actions import Action
from bluffnash.engine.config import get_config
from bluffnash.engine.observation import Observation
from bluffnash.eval.match import duplicate_deals, play_one
from bluffnash.players.policy_player import PolicyPlayer
from bluffnash.probes.chooser import Chooser, Scored
from bluffnash.probes.collect import collect, load_run, rows_by_game
from bluffnash.probes.player import ProbePlayer, ReplayError, ReplayPlayer
from bluffnash.solvers.cfr import CFRPlus
from bluffnash.solvers.policy import PolicyTable
from bluffnash.solvers.tree import build_tree

SMALL = get_config("mini6", max_turns=4)
META = {"settings": {"model": "tiny", "seed": 0}}


@pytest.fixture(scope="module")
def cfr() -> PolicyPlayer:
    tree = build_tree(SMALL)
    solver = CFRPlus(tree)
    solver.iterate(100)
    return PolicyPlayer(PolicyTable.from_tree(tree, solver.average_policy()))


@dataclass
class CountingChooser:
    """Wraps a chooser and counts forward passes."""

    inner: Chooser
    calls: int = 0

    def score(self, system: str, user: str, num_options: int) -> Scored:
        self.calls += 1
        return self.inner.score(system, user, num_options)


@dataclass
class FixedChooser:
    """Always puts all probability on one option (or the last, if there are fewer)."""

    option: int

    def score(self, system: str, user: str, num_options: int) -> Scored:
        probs = np.zeros(num_options)
        probs[min(self.option, num_options) - 1] = 1.0
        return Scored(probs, 1.0, np.zeros((2, 3), dtype=np.float16))


def test_the_sampled_move_follows_the_models_probabilities(cfr: PolicyPlayer) -> None:
    deals = duplicate_deals(SMALL, 5, seed=0)
    player = ProbePlayer(FixedChooser(2))
    seen: list[tuple[Sequence[Action], Action]] = []

    @dataclass
    class Spy:
        def act(
            self, obs: Observation, legal: Sequence[Action], rng: np.random.Generator
        ) -> Action:
            move = player.act(obs, legal, rng)
            seen.append((legal, move))
            return move

    for i, start in enumerate(deals):
        play_one(start, i, 0, Spy(), cfr, seed=1)
    assert seen
    assert all(move == legal[min(2, len(legal)) - 1] for legal, move in seen)


def test_a_run_writes_aligned_rows_and_activations(
    tmp_path: Path,
    tiny_tok: PreTrainedTokenizerFast,
    tiny_qwen: Qwen3ForCausalLM,
    cfr: PolicyPlayer,
) -> None:
    player = ProbePlayer(Chooser(tiny_qwen, tiny_tok))
    games = list(collect(tmp_path, duplicate_deals(SMALL, 3, seed=0), player, cfr, 1, META))
    data = load_run(tmp_path)

    assert len(games) == 6
    assert len(data.rows) == len(player.traces) == len(data.acts)
    layers = tiny_qwen.config.num_hidden_layers + 1
    assert data.acts.shape[1:] == (layers, tiny_qwen.config.hidden_size)
    for row, trace, act in zip(data.rows, player.traces, data.acts, strict=True):
        assert np.array_equal(act, trace.scored.hidden)
        assert len(row["probs"]) == len(row["legal"]) == len(row["cfr_probs"])
        assert row["action"] == row["legal"][row["choice"] - 1]
    assert set(data.game) == {2 * d + s for d in range(3) for s in (0, 1)}


def test_a_stopped_run_resumes_without_replaying_finished_games(
    tmp_path: Path,
    tiny_tok: PreTrainedTokenizerFast,
    tiny_qwen: Qwen3ForCausalLM,
    cfr: PolicyPlayer,
) -> None:
    deals = duplicate_deals(SMALL, 4, seed=0)
    full = ProbePlayer(Chooser(tiny_qwen, tiny_tok))
    reference = list(collect(tmp_path / "full", deals, full, cfr, 1, META))

    counting = CountingChooser(Chooser(tiny_qwen, tiny_tok))
    stopped = collect(tmp_path / "part", deals, ProbePlayer(counting), cfr, 1, META)
    first_three = [next(stopped) for _ in range(3)]
    with (tmp_path / "part" / "decisions.jsonl").open("a") as f:
        f.write('{"deal": 1, "seat": 1}\n')  # a row of a game cut off midway
    calls_before = counting.calls
    rest = list(collect(tmp_path / "part", deals, ProbePlayer(counting), cfr, 1, META))

    assert len(first_three) + len(rest) == len(reference)
    assert counting.calls - calls_before == sum(len(g.rows) for g in rest), "no game replayed"
    a, b = load_run(tmp_path / "full"), load_run(tmp_path / "part")
    assert [r["action"] for r in a.rows] == [r["action"] for r in b.rows]
    assert np.array_equal(a.acts, b.acts)


def test_resuming_with_other_settings_is_refused(
    tmp_path: Path,
    tiny_tok: PreTrainedTokenizerFast,
    tiny_qwen: Qwen3ForCausalLM,
    cfr: PolicyPlayer,
) -> None:
    deals = duplicate_deals(SMALL, 1, seed=0)
    player = ProbePlayer(Chooser(tiny_qwen, tiny_tok))
    list(collect(tmp_path, deals, player, cfr, 1, META))
    with pytest.raises(ValueError, match="other settings"):
        list(collect(tmp_path, deals, player, cfr, 1, {"settings": {"model": "other"}}))


def test_a_replay_plays_the_recorded_games_with_another_models_activations(
    tmp_path: Path,
    tiny_tok: PreTrainedTokenizerFast,
    tiny_qwen: Qwen3ForCausalLM,
    cfr: PolicyPlayer,
) -> None:
    from conftest import tiny_model

    deals = duplicate_deals(SMALL, 4, seed=0)
    list(collect(tmp_path / "src", deals, ProbePlayer(Chooser(tiny_qwen, tiny_tok)), cfr, 1, META))
    source = load_run(tmp_path / "src")
    recorded = rows_by_game(source)

    control = ReplayPlayer(Chooser(tiny_model(len(tiny_tok), seed=7), tiny_tok))
    games = collect(tmp_path / "ctl", deals, control, cfr, 1, META,
                    before_game=lambda d, s: control.start(recorded[(d, s)]))  # fmt: skip
    assert len(list(games)) == 8
    replay = load_run(tmp_path / "ctl")
    for a, b in zip(source.rows, replay.rows, strict=True):
        assert (a["infoset"], a["action"]) == (b["infoset"], b["action"])
    assert not np.array_equal(source.acts, replay.acts), "another model, other activations"


def test_a_replay_that_leaves_the_recording_stops(
    tmp_path: Path,
    tiny_tok: PreTrainedTokenizerFast,
    tiny_qwen: Qwen3ForCausalLM,
    cfr: PolicyPlayer,
) -> None:
    deals = duplicate_deals(SMALL, 2, seed=0)
    list(collect(tmp_path / "src", deals, ProbePlayer(Chooser(tiny_qwen, tiny_tok)), cfr, 1, META))
    recorded = rows_by_game(load_run(tmp_path / "src"))
    first = recorded[(0, 0)]
    legal = len(first[0]["legal"])
    if legal == 1:
        pytest.skip("the first decision has one legal move; nothing to tamper with")
    tampered = [first[0] | {"choice": 1 + first[0]["choice"] % legal}, *first[1:]]
    control = ReplayPlayer(Chooser(tiny_qwen, tiny_tok))
    with pytest.raises(ReplayError, match="recorded"):
        list(collect(tmp_path / "ctl", deals, control, cfr, 1, META,
                     before_game=lambda d, s: control.start(tampered)))  # fmt: skip

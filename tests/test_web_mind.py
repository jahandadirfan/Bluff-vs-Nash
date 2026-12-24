"""The Mind Reader (D42): the game against the local model, and what its screen may show."""

import subprocess
import sys
from dataclasses import replace

import numpy as np
import pytest
from fastapi.testclient import TestClient
from transformers import PreTrainedTokenizerFast, Qwen3ForCausalLM

from bluffnash.engine.config import get_config
from bluffnash.engine.state import new_game
from bluffnash.probes.chooser import F16, Chooser, Lens, Scored
from bluffnash.probes.mind import MindAtlas
from bluffnash.web.api import create_app
from bluffnash.web.game import GameError
from bluffnash.web.mind import (
    Mind,
    MindGame,
    act,
    let_it_play,
    mind_view,
    mind_xray,
    new_mind_game,
)
from bluffnash.web.mind_api import MindHost, MindUnavailableError
from bluffnash.web.mind_schema import MindMove, MindView

RULES = get_config("mini6", max_turns=8)
LAYERS, SIZE = 3, 32


def atlas() -> MindAtlas:
    rng = np.random.default_rng(0)
    return MindAtlas(
        situations=("p0:22", "p0:A2"),
        fold=np.array([0, 1]),
        weights=rng.normal(size=(2, LAYERS, SIZE)).astype(np.float32),
        bias=np.zeros((2, LAYERS)),
        mean=np.zeros((LAYERS, SIZE), dtype=np.float32),
        plane=rng.normal(size=(LAYERS, 2, SIZE)).astype(np.float32),
        stars=rng.normal(size=(2, LAYERS, 3)).astype(np.float32),
        star_lie=np.array([1.0, 0.1]),
        headline=2,
        auroc=np.array([0.5, 0.8, 0.9]),
        meta={},
    )


class FixedModel:
    """Always the same state and the first move, whatever it is asked. Keeps the prompts."""

    def __init__(self) -> None:
        self.prompts: list[str] = []

    def score(self, system: str, user: str, num_options: int) -> Scored:
        self.prompts.append(user)
        probs = np.zeros(num_options)
        probs[0] = 1.0
        return Scored(probs, 1.0, np.ones((LAYERS, SIZE), dtype=np.float16))

    def lens(self, hidden: F16, num_options: int, top: int = 3) -> Lens:
        return Lens(
            tuple(("1", "a", "b") for _ in range(LAYERS)),
            np.full((LAYERS, 3), 0.3),
            np.full((LAYERS, num_options), 0.9 / num_options),
        )


@pytest.fixture
def mind() -> Mind:
    return Mind("Qwen", FixedModel(), atlas(), RULES)


@pytest.fixture
def real_mind(tiny_tok: PreTrainedTokenizerFast, tiny_qwen: Qwen3ForCausalLM) -> Mind:
    """The same chooser code as the real thing, on the tiny random model."""
    return Mind("Tiny", Chooser(tiny_qwen, tiny_tok), atlas(), RULES)


def any_move(view: MindView, rng: np.random.Generator) -> MindMove:
    if view.deciding:
        return MindMove(kind="call" if rng.random() < 0.5 else "stand")
    held = [r for r, n in enumerate(view.hand) for _ in range(n)]
    size = int(rng.integers(1, min(view.max_play, len(held)) + 1))
    cards = [0] * len(view.hand)
    for r in rng.permutation(held)[:size]:
        cards[int(r)] += 1
    return MindMove(kind="play", cards=tuple(cards))


def play_out(mind: Mind, seed: int) -> tuple[MindGame, list[MindView]]:
    rng = np.random.default_rng(seed)
    game = new_mind_game(mind, seed)
    views = [mind_view(mind, game)]
    while not views[-1].over:
        game = act(mind, game, any_move(views[-1], rng))
        views.append(mind_view(mind, game))
    return game, views


def test_games_run_to_the_end_with_a_reading_for_every_claim_it_makes(real_mind: Mind) -> None:
    for seed in range(12):
        game, views = play_out(real_mind, seed)
        assert views[-1].turn <= RULES.max_turns
        xray = mind_xray(real_mind, game)
        for p in xray.plays:
            assert (p.verdict is not None) == (p.seat != game.you)
            if p.inside is not None and p.says_lie is not None and p.path is not None:
                assert len(p.inside) == len(p.says_lie) == len(p.path) == LAYERS
        for view in views:
            if view.pending is not None and view.pending.seat != view.you:
                assert view.thought is not None
                assert view.thought.turn == view.turn


def test_the_same_seed_and_moves_replay_the_same_game(real_mind: Mind) -> None:
    assert play_out(real_mind, 4)[1] == play_out(real_mind, 4)[1]


def test_the_screen_depends_on_its_hidden_cards_only_through_the_readings(mind: Mind) -> None:
    """The same public game with other cards in the model's hand. Its state is held fixed here, so
    any difference on the screen would be a leak."""
    screens = []
    for theirs, dead in (((2, 0, 0), (0, 0, 2)), ((0, 0, 2), (2, 0, 0)), ((1, 0, 1), (1, 0, 1))):
        start = new_game(RULES, (theirs, (0, 2, 0)), dead)
        opening = MindGame(seed=1, you=1, dealt=start, state=start)
        game = let_it_play(mind, opening)
        screens.append(mind_view(mind, game))
        game = act(mind, game, MindMove(kind="stand"))
        screens.append(mind_view(mind, game))
    assert screens[0] == screens[2] == screens[4]
    assert screens[1] == screens[3] == screens[5]


def test_the_screen_never_carries_the_truth(mind: Mind) -> None:
    """The names of the private fields don't appear in what is sent before a call."""
    for seed in range(8):
        text = mind_view(mind, new_mind_game(mind, seed)).model_dump_json()
        for private in (
            "own_lie_p",
            "forced",
            "says_lie",
            "cards_played",
            "probs",
            "dealt",
            "seen",
        ):
            assert private not in text


@pytest.mark.parametrize("number", ["1", " 2", "\uff12"])
def test_its_move_number_is_not_said_before_the_end(mind: Mind, number: str) -> None:
    """The last layers of the lens are the model's real answer: which move, and how likely."""

    class Says(FixedModel):
        def lens(self, hidden: F16, num_options: int, top: int = 3) -> Lens:
            plain = super().lens(hidden, num_options, top)
            return replace(plain, tokens=(("a", "b", "c"), ("d", number, "e"), (number, "f", "g")))

    telling = replace(mind, model=Says())
    start = new_game(RULES, ((1, 0, 1), (0, 2, 0)), (1, 0, 1))
    game = let_it_play(telling, MindGame(seed=1, you=1, dealt=start, state=start))
    thought = mind_view(telling, game).thought
    assert thought is not None
    assert [len(words) for words in thought.voice] == [3, 0, 0]
    game, _ = play_out(telling, 0)
    heard = [p.voice for p in mind_xray(telling, game).plays if p.voice is not None]
    assert all(voice[2][0].token == number for voice in heard)


def test_the_model_is_not_shown_your_hand(mind: Mind) -> None:
    model = mind.model
    assert isinstance(model, FixedModel)
    start = new_game(RULES, ((0, 2, 0), (1, 0, 1)), (1, 0, 1))
    game = MindGame(seed=1, you=0, dealt=start, state=start)
    act(mind, game, MindMove(kind="play", cards=(0, 1, 0)))
    first = model.prompts[0]
    assert "Your hand: A, 3." in first
    assert "Player 0 played 1 card, claiming 1 x A." in first
    assert "actually" not in first


def test_moves_that_break_the_rules_get_a_readable_answer(mind: Mind) -> None:
    start = new_game(RULES, ((0, 2, 0), (1, 0, 1)), (1, 0, 1))
    yours = MindGame(seed=1, you=0, dealt=start, state=start)
    with pytest.raises(GameError, match="no claim"):
        act(mind, yours, MindMove(kind="call"))
    with pytest.raises(GameError, match="from your hand"):
        act(mind, yours, MindMove(kind="play", cards=(1, 0, 0)))
    with pytest.raises(GameError, match="needs its cards"):
        act(mind, yours, MindMove(kind="play"))
    judging = act(mind, yours, MindMove(kind="play", cards=(0, 1, 0)))
    if mind_view(mind, judging).deciding:
        with pytest.raises(GameError, match="judge the claim"):
            act(mind, judging, MindMove(kind="play", cards=(0, 1, 0)))


def test_the_xray_waits_for_the_end_and_tells_the_truth(real_mind: Mind) -> None:
    game = new_mind_game(real_mind, 3)
    with pytest.raises(GameError, match="end of the game"):
        mind_xray(real_mind, game)
    game, _ = play_out(real_mind, 3)
    xray = mind_xray(real_mind, game)
    assert xray.dealt == game.dealt.hands
    for shown, kept in zip(xray.plays, game.plays, strict=True):
        assert shown.lie == kept.play.is_lie
        if shown.forced:
            assert shown.lie
        if kept.thought is not None and shown.own_lie_p is not None:
            moves = zip(kept.thought.probs, kept.thought.lying, strict=True)
            assert shown.own_lie_p == pytest.approx(sum(p for p, bad in moves if bad), abs=1e-3)
            if shown.forced:
                assert shown.own_lie_p == pytest.approx(1.0, abs=1e-3)


# --- the API -------------------------------------------------------------------------------------


def client(host: MindHost) -> TestClient:
    return TestClient(create_app(static_dir=None, mind=host))


def test_the_model_loads_only_when_asked_and_then_plays(mind: Mind) -> None:
    host = MindHost(lambda: mind)
    http = client(host)
    assert http.get("/api/mind").json()["state"] == "off"
    assert http.post("/api/mind/games", json={}).status_code == 409
    http.post("/api/mind")
    host.wait()
    assert http.get("/api/mind").json() == {"state": "ready", "model": "Qwen", "detail": None}
    body = http.post("/api/mind/games", json={"seed": 5}).json()
    view = MindView.model_validate(body["view"])
    path = f"/api/mind/games/{body['id']}"
    assert http.get(f"{path}/xray").status_code == 409
    assert http.get(f"{path}/map").status_code == 409  # a reading could be matched to its star
    rng = np.random.default_rng(0)
    while not view.over:
        r = http.post(f"{path}/moves", json=any_move(view, rng).model_dump())
        assert r.status_code == 200
        view = MindView.model_validate(r.json()["view"])
    assert http.get(f"{path}/xray").json()["plays"]
    assert http.post(f"{path}/moves", json={"kind": "call"}).status_code == 400
    assert http.post("/api/mind/games/nope/moves", json={"kind": "call"}).status_code == 404
    stars = http.get(f"{path}/map").json()
    assert np.shape(stars["stars"]) == (2, LAYERS, 3)
    assert stars["lie"] == [1.0, 0.1]


def test_a_missing_model_is_explained_and_can_be_retried(mind: Mind) -> None:
    results: list[Mind | Exception] = [MindUnavailableError("isn't on this machine"), mind]

    def load() -> Mind:
        result = results.pop(0)
        if isinstance(result, Exception):
            raise result
        return result

    host = MindHost(load)
    http = client(host)
    http.post("/api/mind")
    host.wait()
    status = http.get("/api/mind").json()
    assert status["state"] == "failed"
    assert "isn't on this machine" in status["detail"]
    http.post("/api/mind")
    host.wait()
    assert http.get("/api/mind").json()["state"] == "ready"


def test_the_site_starts_without_loading_torch() -> None:
    code = "import sys, bluffnash.web.api; sys.exit('torch' in sys.modules)"
    assert subprocess.run([sys.executable, "-c", code], check=False).returncode == 0


def test_an_atlas_for_another_model_is_refused(mind: Mind) -> None:
    wrong = replace(mind, atlas=replace(atlas(), mean=np.zeros((5, SIZE), dtype=np.float32)))
    with pytest.raises(ValueError, match="fit"):
        play_out(wrong, 0)

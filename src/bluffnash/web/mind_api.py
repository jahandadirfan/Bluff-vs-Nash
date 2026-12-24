"""The Mind Reader's API (D42), mounted next to the main game's.

The model is 16 GB, so it is loaded only when someone opens the Mind Reader, in the background,
once. It is never downloaded from here: if it isn't on this machine, the status says how to get it.
"""

import secrets
import threading
from collections import OrderedDict
from collections.abc import Callable
from pathlib import Path

from fastapi import APIRouter, HTTPException

from bluffnash.engine.config import RulesConfig
from bluffnash.web.game import GameError
from bluffnash.web.mind import Mind, MindGame, act, mind_map, mind_view, mind_xray, new_mind_game
from bluffnash.web.mind_schema import (
    MindGameOut,
    MindMap,
    MindMove,
    MindStatus,
    MindXRay,
    NewMindGame,
)

ATLAS = Path(__file__).resolve().parents[3] / "results/probes/qwen3_8b_mini6_cap8/mind_atlas.npz"
MAX_GAMES = 50


class MindUnavailableError(RuntimeError):
    """The Mind Reader can't start here, with a message for the player."""


def load_mind(atlas_path: Path = ATLAS) -> Mind:
    """The recorded model and its atlas, from this machine only."""
    if not atlas_path.exists():
        raise MindUnavailableError(f"no atlas at {atlas_path}: run scripts/build_mind.py first")
    try:  # torch is only needed here, not for the rest of the site
        from bluffnash.probes.loading import best_device, load_chooser
        from bluffnash.probes.mind import MindAtlas
    except ImportError as err:
        raise MindUnavailableError("the probes packages are missing: run `uv sync`") from err
    atlas = MindAtlas.load(atlas_path)
    recorded = atlas.meta["recorded"]
    try:
        chooser = load_chooser(
            recorded["model"],
            recorded["revision"],
            recorded["dtype"],
            best_device(),
            local_only=True,
        )
    except OSError as err:
        raise MindUnavailableError(
            f"{recorded['model']} isn't on this machine (16 GB). To get it: "
            f"uv run hf download {recorded['model']} --revision {recorded['revision']}"
        ) from err
    name = str(recorded["model"]).split("/")[-1].split("-")[0].rstrip("0123456789")
    return Mind(name, chooser, atlas, RulesConfig.model_validate(recorded["rules"]))


class MindHost:
    """Loads the mind once, in the background, and lets one request use it at a time."""

    def __init__(self, load: Callable[[], Mind] = load_mind) -> None:
        self._load = load
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._status = MindStatus(state="off")
        self._mind: Mind | None = None
        self.turn = threading.Lock()
        """Held while the model runs: the GPU does one decision at a time."""

    @property
    def status(self) -> MindStatus:
        return self._status

    def start(self) -> MindStatus:
        with self._lock:
            if self._status.state in ("off", "failed"):
                self._status = MindStatus(state="loading")
                self._thread = threading.Thread(target=self._run, daemon=True)
                self._thread.start()
            return self._status

    def wait(self) -> None:
        if self._thread is not None:
            self._thread.join()

    def _run(self) -> None:
        try:
            mind = self._load()
        except Exception as err:  # a background thread: the status is the only place to report it
            self._status = MindStatus(state="failed", detail=str(err) or type(err).__name__)
            if not isinstance(err, MindUnavailableError):
                raise
            return
        self._mind = mind
        self._status = MindStatus(state="ready", model=mind.name)

    def mind(self) -> Mind:
        if self._mind is None:
            raise HTTPException(409, "the model isn't loaded yet")
        return self._mind


def mind_router(host: MindHost) -> APIRouter:
    router = APIRouter(prefix="/api/mind")
    games: OrderedDict[str, MindGame] = OrderedDict()

    def load(game_id: str) -> MindGame:
        if game_id not in games:
            raise HTTPException(404, "no such game (the server may have restarted)")
        return games[game_id]

    def store(game_id: str, game: MindGame) -> None:
        games[game_id] = game
        games.move_to_end(game_id)
        while len(games) > MAX_GAMES:
            games.popitem(last=False)

    @router.get("")
    def status() -> MindStatus:
        return host.status

    @router.post("")
    def wake() -> MindStatus:
        return host.start()

    @router.post("/games")
    def start(body: NewMindGame) -> MindGameOut:
        mind = host.mind()
        seed = body.seed if body.seed is not None else secrets.randbelow(2**31)
        with host.turn:
            game = new_mind_game(mind, seed)
        game_id = secrets.token_urlsafe(8)
        store(game_id, game)
        return MindGameOut(id=game_id, view=mind_view(mind, game))

    @router.post("/games/{game_id}/moves")
    def move(game_id: str, body: MindMove) -> MindGameOut:
        mind = host.mind()
        with host.turn:  # held from reading the game to storing it, so two clicks can't cross
            try:
                game = act(mind, load(game_id), body)
            except GameError as err:
                raise HTTPException(400, str(err)) from err
            store(game_id, game)
        return MindGameOut(id=game_id, view=mind_view(mind, game))

    @router.get("/games/{game_id}/xray")
    def show_xray(game_id: str) -> MindXRay:
        try:
            return mind_xray(host.mind(), load(game_id))
        except GameError as err:
            raise HTTPException(409, str(err)) from err

    @router.get("/games/{game_id}/map")
    def show_map(game_id: str) -> MindMap:
        try:
            return mind_map(host.mind(), load(game_id))
        except GameError as err:
            raise HTTPException(409, str(err)) from err

    return router

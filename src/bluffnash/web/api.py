"""The Glass Mind Bluff HTTP API (FastAPI) and, if built, the web page itself (D33).

Games live in memory, keyed by a random id: this is a single-player local app, not a service.
The oldest games are dropped past ``MAX_GAMES``.
"""

import secrets
from collections import OrderedDict
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from bluffnash.web.game import (
    GameError,
    GlassGame,
    act,
    new_glass_game,
    public_view,
    set_dial,
    to_action,
    xray,
)
from bluffnash.web.mind_api import MindHost, mind_router
from bluffnash.web.schema import DialIn, Move, NewGame, Step, View, XRay

MAX_GAMES = 50
WEB_DIST = Path(__file__).resolve().parents[3] / "web" / "dist"


class GameOut(BaseModel):
    id: str
    view: View
    steps: list[Step] = []


def create_app(static_dir: Path | None = WEB_DIST, mind: MindHost | None = None) -> FastAPI:
    app = FastAPI(title="Glass Mind Bluff")
    app.include_router(mind_router(mind or MindHost()))
    games: OrderedDict[str, GlassGame] = OrderedDict()

    def load(game_id: str) -> GlassGame:
        if game_id not in games:
            raise HTTPException(404, "no such game (the server may have restarted)")
        return games[game_id]

    def store(game_id: str, game: GlassGame) -> None:
        games[game_id] = game
        games.move_to_end(game_id)
        while len(games) > MAX_GAMES:
            games.popitem(last=False)

    @app.post("/api/games")
    def start(body: NewGame) -> GameOut:
        seed = body.seed if body.seed is not None else secrets.randbelow(2**31)
        try:
            game, steps = new_glass_game(body.players, seed, body.dial)
        except GameError as err:
            raise HTTPException(400, str(err)) from err
        game_id = secrets.token_urlsafe(8)
        store(game_id, game)
        return GameOut(id=game_id, view=public_view(game), steps=steps)

    @app.get("/api/games/{game_id}")
    def show(game_id: str) -> GameOut:
        return GameOut(id=game_id, view=public_view(load(game_id)))

    @app.post("/api/games/{game_id}/moves")
    def move(game_id: str, body: Move) -> GameOut:
        game = load(game_id)
        try:
            game, steps = act(game, to_action(body))
        except GameError as err:
            raise HTTPException(400, str(err)) from err
        store(game_id, game)
        return GameOut(id=game_id, view=public_view(game), steps=steps)

    @app.put("/api/games/{game_id}/dial")
    def dial(game_id: str, body: DialIn) -> GameOut:
        game = set_dial(load(game_id), body.dial)
        store(game_id, game)
        return GameOut(id=game_id, view=public_view(game))

    @app.get("/api/games/{game_id}/xray")
    def show_xray(game_id: str) -> XRay:
        try:
            return xray(load(game_id))
        except GameError as err:
            raise HTTPException(409, str(err)) from err

    if static_dir is not None and static_dir.is_dir():
        app.mount("/", StaticFiles(directory=static_dir, html=True), name="web")
    return app


app = create_app()

"""The Glass Mind Bluff HTTP API (D33)."""

from fastapi.testclient import TestClient

from bluffnash.web.api import create_app


def _client() -> TestClient:
    return TestClient(create_app(static_dir=None))


def test_start_a_game_and_read_it_back() -> None:
    client = _client()
    r = client.post("/api/games", json={"players": 4, "seed": 1, "dial": 0.5})
    assert r.status_code == 200
    body = r.json()
    game_id = body["id"]
    assert body["view"]["seats"][0]["name"] == "You"
    again = client.get(f"/api/games/{game_id}")
    assert again.status_code == 200
    assert again.json()["view"] == body["view"]


def test_make_the_advised_move() -> None:
    client = _client()
    body = client.post("/api/games", json={"players": 4, "seed": 2}).json()
    view = body["view"]
    move = view["advice"]["options"][0]["move"]
    r = client.post(f"/api/games/{body['id']}/moves", json=move)
    assert r.status_code == 200
    assert r.json()["steps"][0]["seat"] == 0


def test_bad_moves_get_a_readable_error() -> None:
    client = _client()
    body = client.post("/api/games", json={"players": 4, "seed": 3}).json()
    r = client.post(
        f"/api/games/{body['id']}/moves", json={"kind": "play", "cards": [4] * 13, "claim": 0}
    )
    assert r.status_code == 400
    assert "cards" in r.json()["detail"]
    assert client.post("/api/games/nope/moves", json={"kind": "pass"}).status_code == 404


def test_dial_and_xray_endpoints() -> None:
    client = _client()
    body = client.post("/api/games", json={"players": 3, "seed": 4, "dial": 0.0}).json()
    r = client.put(f"/api/games/{body['id']}/dial", json={"dial": 1.0})
    assert r.status_code == 200
    assert r.json()["view"]["dial"] == 1.0
    assert client.get(f"/api/games/{body['id']}/xray").status_code == 409


def test_players_are_validated() -> None:
    assert _client().post("/api/games", json={"players": 9}).status_code == 422

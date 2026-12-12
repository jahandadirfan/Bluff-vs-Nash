"""Smoke tests: the package imports and the core third-party stack works on this platform."""

import bluffnash


def test_package_version() -> None:
    assert bluffnash.__version__ == "0.1.0"


def test_openspiel_available() -> None:
    import pyspiel

    game = pyspiel.load_game("kuhn_poker")
    assert game.num_players() == 2

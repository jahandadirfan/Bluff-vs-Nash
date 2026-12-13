from pathlib import Path

import pytest

from bluffnash.llm.env import load_env_file


def test_loads_unset_names_and_keeps_existing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    env = tmp_path / ".env"
    env.write_text(
        "# comment\n\nBN_TEST_A=one\nexport BN_TEST_B = 'two'\nBN_TEST_C=\"x=y\"\nnot a line\n"
    )
    monkeypatch.setenv("BN_TEST_A", "shell")
    monkeypatch.delenv("BN_TEST_B", raising=False)
    monkeypatch.delenv("BN_TEST_C", raising=False)
    assert load_env_file(env) == ["BN_TEST_B", "BN_TEST_C"]
    import os

    assert os.environ["BN_TEST_A"] == "shell"
    assert os.environ["BN_TEST_B"] == "two"
    assert os.environ["BN_TEST_C"] == "x=y"
    monkeypatch.delenv("BN_TEST_B")
    monkeypatch.delenv("BN_TEST_C")


def test_missing_file_is_fine(tmp_path: Path) -> None:
    assert load_env_file(tmp_path / "nope") == []

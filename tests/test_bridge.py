"""Locating the engine checkout, and importing its converter when it is there."""

from __future__ import annotations

from pathlib import Path

import pytest

from replay_fp import bridge


def _engine(root: Path) -> Path:
    (root / "battle_simulator").mkdir(parents=True)
    return root


def test_the_checkout_next_to_this_repo_is_the_first_default() -> None:
    repo = Path(__file__).resolve().parents[1]
    assert bridge.DEFAULT_ENGINE_PATHS[0] == repo.parent / "tacticus-battle-simulator"


def test_the_first_default_holding_an_engine_wins(tmp_path, monkeypatch) -> None:
    monkeypatch.delenv(bridge.ENV_VAR, raising=False)
    second, third = _engine(tmp_path / "second"), _engine(tmp_path / "third")
    monkeypatch.setattr(
        bridge, "DEFAULT_ENGINE_PATHS", (tmp_path / "missing", second, third)
    )
    assert bridge.engine_path() == second


def test_the_environment_overrides_the_defaults(tmp_path, monkeypatch) -> None:
    default, chosen = _engine(tmp_path / "default"), _engine(tmp_path / "chosen")
    monkeypatch.setattr(bridge, "DEFAULT_ENGINE_PATHS", (default,))
    monkeypatch.setenv(bridge.ENV_VAR, str(chosen))
    assert bridge.engine_path() == chosen


def test_no_engine_is_reported_not_guessed(tmp_path, monkeypatch) -> None:
    monkeypatch.delenv(bridge.ENV_VAR, raising=False)
    monkeypatch.setattr(bridge, "DEFAULT_ENGINE_PATHS", (tmp_path / "missing",))
    assert not bridge.is_available()
    with pytest.raises(bridge.EngineNotFound, match=bridge.ENV_VAR):
        bridge.engine_path()


@pytest.mark.skipif(
    not bridge.is_available(), reason=f"needs the engine ({bridge.ENV_VAR})"
)
def test_convert_replay_imports_from_the_located_engine() -> None:
    """Needs only the checkout, so an engine move or rename fails here first."""
    convert_replay = bridge.load_convert_replay()
    source = Path(convert_replay.__code__.co_filename).resolve()
    assert source.is_relative_to(bridge.engine_path().resolve())

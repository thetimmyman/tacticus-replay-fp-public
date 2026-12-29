"""Link to the battle-sim engine — the "main brain" — without vendoring it.

The engine (`tacticus-battle-simulator`) owns replay decoding and the
OracleTrace projection. This repo owns playback. We deliberately do NOT copy
engine code here: a vendored copy drifts silently, and the decode path is the
single most trap-laden surface in the whole stack.

Resolution order for the engine checkout:

1. ``$TACTICUS_ENGINE_PATH``
2. a sibling checkout named ``tacticus-battle-simulator``

The engine declares itself network-free (no boto3 / Supabase / requests / DB),
which is what makes importing it from here safe and side-effect-free.
"""

from __future__ import annotations

import os
import sys
from functools import lru_cache
from pathlib import Path

ENV_VAR = "TACTICUS_ENGINE_PATH"

#: This repo's root — ``src/replay_fp/bridge.py`` -> ``tacticus-replay-fp``.
_REPO_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_ENGINE_PATHS = (
    _REPO_ROOT.parent / "tacticus-battle-simulator",
)


class EngineNotFound(RuntimeError):
    """The battle-sim engine checkout could not be located."""


def _is_engine(candidate: Path) -> bool:
    """True when ``candidate`` looks like an engine checkout root."""
    return (candidate / "battle_simulator").is_dir()


def engine_path() -> Path:
    """Return the engine checkout root, honouring the env override."""
    override = os.environ.get(ENV_VAR)
    if override:
        candidate = Path(override).expanduser()
        if not _is_engine(candidate):
            raise EngineNotFound(
                f"No battle-sim engine at {candidate} (from {ENV_VAR}). "
                f"Point {ENV_VAR} at the checkout containing 'battle_simulator/'."
            )
        return candidate

    for candidate in DEFAULT_ENGINE_PATHS:
        if _is_engine(candidate):
            return candidate

    searched = ", ".join(str(p) for p in DEFAULT_ENGINE_PATHS)
    raise EngineNotFound(
        f"No battle-sim engine found. Searched: {searched}. "
        f"Set {ENV_VAR} to the checkout containing 'battle_simulator/'."
    )


@lru_cache(maxsize=1)
def ensure_importable() -> Path:
    """Put the engine on ``sys.path`` exactly once. Returns the engine root."""
    root = engine_path()
    entry = str(root)
    if entry not in sys.path:
        sys.path.insert(0, entry)
    return root


def load_convert_replay():
    """Return the engine's authoritative ``convert_replay`` callable."""
    ensure_importable()
    from battle_simulator.io.replay_converter import convert_replay  # noqa: PLC0415

    return convert_replay


def is_available() -> bool:
    """True when the engine can be located — for skip-not-fail test guards."""
    try:
        engine_path()
    except EngineNotFound:
        return False
    return True


def raid_npcs_path() -> Path | None:
    """Path to the engine's guild-raid ``npcs.json``, or ``None`` off-engine.

    Resolved through the engine's own :class:`GameDataRepository` API
    (``battle_simulator.data_repository``) rather than a path hardcoded here,
    so this keeps working across whatever layout the engine's canonical
    release pipeline settles on next. As of the engine's ``main`` branch
    (trace contract 1.2.0) that resolves to
    ``docs/game-data/guild-raid/npcs.json`` inside the engine checkout.

    """
    try:
        ensure_importable()
    except EngineNotFound:
        return None
    # Import lazily: this module must stay importable even when the engine
    # checkout can't be found (``ensure_importable`` already raised above in
    # that case, so by this point the engine is on ``sys.path``).
    from battle_simulator.data_repository import GameDataRepository  # noqa: PLC0415

    candidate = GameDataRepository.bundled().game_path("guild-raid", "npcs.json")
    return candidate if candidate.is_file() else None

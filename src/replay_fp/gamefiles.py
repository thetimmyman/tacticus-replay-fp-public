"""Locate the extracted production game build.

Same shape as :mod:`bridge`: an env override, then a default path, and a clear
error rather than a silent empty result. The build is large, private, and
gitignored, so everything downstream must degrade to "not available" instead of
failing — a machine without the game files still runs the full test suite and
still plays a baked bundle.

Layout, as captured from a production Android install:

``hydrated/internal/gameconfig/*.json``
    The shipped client game config. Carries the avatar table :mod:`slugs` uses.
``hydrated/external/Bundles/units/<slug>/``
    One directory per unit, holding its Unity asset bundles. ``static_mid_*``
    is the mid-detail model; ``static_low_*`` is the fallback for units that
    ship no mid LOD.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

ENV_VAR = "TACTICUS_GAME_BUILD"

DEFAULT_BUILD_PATH = Path.home() / "game-build"

CONFIG_DIR = Path("hydrated/internal/gameconfig")
UNIT_BUNDLE_DIR = Path("hydrated/external/Bundles/units")

#: Preference order for a unit's model bundle. Mid detail first; a few units
#: (grots, ripper swarms) ship only the low LOD.
BUNDLE_PREFIXES = ("static_mid_", "static_low_")


class GameBuildNotFound(RuntimeError):
    """The extracted game build could not be located."""


def build_path() -> Path:
    override = os.environ.get(ENV_VAR)
    candidate = Path(override).expanduser() if override else DEFAULT_BUILD_PATH
    if not (candidate / UNIT_BUNDLE_DIR).is_dir():
        raise GameBuildNotFound(
            f"No game build at {candidate}. "
            f"Set {ENV_VAR} to a build containing '{UNIT_BUNDLE_DIR}'."
        )
    return candidate


@lru_cache(maxsize=1)
def config_path() -> Path:
    """The shipped client game config JSON."""
    directory = build_path() / CONFIG_DIR
    configs = sorted(directory.glob("*.json"))
    if not configs:
        raise GameBuildNotFound(f"No client game config JSON under {directory}")
    # Deterministic: one config ships per build, but never depend on that.
    return configs[0]


def unit_bundle_root() -> Path:
    return build_path() / UNIT_BUNDLE_DIR


def unit_bundle(slug: str) -> Path | None:
    """The best available model bundle file for one unit slug."""
    directory = unit_bundle_root() / slug
    if not directory.is_dir():
        return None
    for prefix in BUNDLE_PREFIXES:
        matches = sorted(p for p in directory.iterdir() if p.name.startswith(prefix))
        if matches:
            return matches[0]
    return None


def is_available() -> bool:
    """True when the build can be located — for skip-not-fail test guards."""
    try:
        build_path()
    except GameBuildNotFound:
        return False
    return True

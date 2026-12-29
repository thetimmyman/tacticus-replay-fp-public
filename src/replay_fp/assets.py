"""Data-driven binding from units to art.

Adding a new model must never mean editing code. A unit is bound to art by a
**manifest**, and resolution falls back until something matches — so an
unrecognised hero renders as a labelled placeholder instead of crashing or
silently vanishing.

Match precedence, most specific first:

1. ``unit_id``        — one exact combatant instance
2. ``static_unit_id`` — the catalog identity (``GuildBoss11Boss1TauRiptide``)
3. ``unit_type``      — ``boss`` / ``npc`` / ``summon`` / hero
4. ``team``           — ``player`` / ``boss``
5. the manifest placeholder

Ties break toward the binding declared earlier, so a manifest reads top-down.

The art itself is gitignored. :func:`missing_files` reports bindings whose model
is absent, which is the difference between "not bound yet" and "bound but the
file isn't on disk" — two problems that look identical at runtime.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

from .schema import Scene, UnitSpec
from .slugs import SUMMON_SUFFIX
from .tracks import UnitSnapshot

#: Specificity weight per match key. Higher wins.
_MATCH_WEIGHT = {
    "unit_id": 1000,
    "static_unit_id": 100,
    "unit_type": 10,
    "team": 1,
}


#: Synthetic id prefixes the converter emits when it cannot name an entity.
_UNRESOLVED_PREFIXES = ("unknown_entity", "spawned:")


def is_unresolved(unit: "UnitSpec | UnitSnapshot") -> bool:
    """True when the *converter* never identified this unit.

    ``unknown_entity_88`` and ``spawned:170`` are not art you have yet to make
    — they are combatants the replay decoder could not attribute. Mixing them
    into the art backlog buries the real work list and hides a data gap that
    deserves its own fix. Roughly 13% of units in the current corpus land here.
    """
    if unit.static_unit_id:
        return False
    return (unit.unit_id or "").startswith(_UNRESOLVED_PREFIXES)


def art_key(unit: "UnitSpec | UnitSnapshot") -> str:
    """The identity you model *once*.

    Instance ids carry variant suffixes — ``…AdmecBelisarius:spawned_184``,
    ``…ThousPinkHorror:22`` — so counting them as separate art turns a backlog
    of a few dozen models into a list of several hundred and makes it useless.
    One Pink Horror mesh serves every Pink Horror.

    **A summon is not its summoner.** The replay names one after whoever made
    it (``tyranBiovore:spawned_150``), so stopping at the base identity binds
    110 spore mines to the Biovore mesh and puts 110 Biovores on the board.
    They get their own art identity, which :mod:`slugs` resolves through the
    game's own summoner→summon table.
    """
    identity = unit.static_unit_id or unit.unit_id or ""
    base = identity.split(":", 1)[0]
    if base and getattr(unit, "unit_type", None) == "summon":
        return base + SUMMON_SUFFIX
    return base


@dataclass(frozen=True)
class AssetBinding:
    """Art for one unit. ``model`` is opaque to this repo — a renderer path."""

    model: str
    scale: float = 1.0
    #: Camera height in metres when riding this unit's point of view.
    eye_height: float = 1.7
    #: Vertical offset applied when seating the model on its hex.
    y_offset: float = 0.0
    animations: dict[str, str] = field(default_factory=dict)
    tint: str | None = None
    label: str | None = None
    #: True when this came from the fallback placeholder, not a real binding.
    is_placeholder: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "scale": self.scale,
            "eye_height": self.eye_height,
            "y_offset": self.y_offset,
            "animations": dict(self.animations),
            "tint": self.tint,
            "label": self.label,
            "is_placeholder": self.is_placeholder,
        }


@dataclass(frozen=True)
class _Rule:
    order: int
    match: dict[str, str]
    binding: AssetBinding

    @property
    def specificity(self) -> int:
        return sum(_MATCH_WEIGHT.get(key, 0) for key in self.match)

    def matches(self, facts: dict[str, str | None]) -> bool:
        return all(facts.get(key) == value for key, value in self.match.items())


class AssetManifest:
    """Resolves units to art. Pure — no filesystem access after loading."""

    def __init__(
        self,
        rules: Iterable[_Rule] = (),
        placeholder: AssetBinding | None = None,
    ) -> None:
        self._rules = sorted(rules, key=lambda r: (-r.specificity, r.order))
        self.placeholder = placeholder or AssetBinding(
            model="placeholder://capsule", label="UNBOUND", is_placeholder=True
        )

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "AssetManifest":
        placeholder_raw = payload.get("placeholder") or {}
        placeholder = AssetBinding(
            model=placeholder_raw.get("model", "placeholder://capsule"),
            scale=float(placeholder_raw.get("scale", 1.0)),
            eye_height=float(placeholder_raw.get("eye_height", 1.7)),
            y_offset=float(placeholder_raw.get("y_offset", 0.0)),
            label=placeholder_raw.get("label", "UNBOUND"),
            is_placeholder=True,
        )
        rules = []
        for order, raw in enumerate(payload.get("bindings") or []):
            match = {k: str(v) for k, v in (raw.get("match") or {}).items() if v is not None}
            if not match:
                continue
            rules.append(
                _Rule(
                    order=order,
                    match=match,
                    binding=AssetBinding(
                        model=raw["model"],
                        scale=float(raw.get("scale", 1.0)),
                        eye_height=float(raw.get("eye_height", 1.7)),
                        y_offset=float(raw.get("y_offset", 0.0)),
                        animations=dict(raw.get("animations") or {}),
                        tint=raw.get("tint"),
                        label=raw.get("label"),
                        # Grey-box stand-ins bind like anything else but must
                        # still report as art-not-yet-made.
                        is_placeholder=bool(raw.get("placeholder", False)),
                    ),
                )
            )
        return cls(rules, placeholder)

    @classmethod
    def load(cls, path: str | Path) -> "AssetManifest":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    @staticmethod
    def _facts(unit: UnitSpec | UnitSnapshot) -> dict[str, str | None]:
        return {
            "unit_id": unit.unit_id,
            "static_unit_id": unit.static_unit_id,
            "unit_type": unit.unit_type,
            "team": unit.team,
        }

    def resolve(self, unit: UnitSpec | UnitSnapshot) -> AssetBinding:
        facts = self._facts(unit)
        for rule in self._rules:
            if rule.matches(facts):
                return rule.binding
        return self.placeholder

    def unbound(self, scene: Scene) -> list[UnitSpec]:
        """Units that fell through to the placeholder — the art still to make."""
        return [u for u in scene.units if self.resolve(u).is_placeholder]

    def coverage(self, scene: Scene) -> float:
        if not scene.units:
            return 1.0
        bound = sum(1 for u in scene.units if not self.resolve(u).is_placeholder)
        return bound / len(scene.units)

    def missing_files(self, asset_root: str | Path) -> list[str]:
        """Bindings whose model file is not on disk. Ignores ``scheme://`` refs."""
        root = Path(asset_root)
        missing = []
        for rule in self._rules:
            model = rule.binding.model
            if "://" in model:
                continue
            if not (root / model).exists():
                missing.append(model)
        return sorted(set(missing))

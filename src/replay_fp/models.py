"""A baked library of unit models, and the step that produces it.

Extraction is slow, needs the private 68 GB game build, and needs UnityPy. None
of that should be true of *playback*. So the game files are read exactly once,
into a directory that carries everything downstream needs:

    models/index.json          slug -> geometry counts, sizes, textures
                               art key -> slug, and how it was resolved
    models/<slug>.mesh         flat float32/int32 buffer (see :mod:`unitmesh`)
    models/<slug>/*.png        base-colour textures

:class:`ModelLibrary` reads that directory and nothing else — no UnityPy, no
game build, no network. Baking on one machine and rendering on another is a
supported path, and the test suite exercises the read side with a fixture.

The index also records what did *not* resolve. A unit with no model is a real
state — a Voxcaster ships no matching asset — and the honest thing is to name
it so it appears in the backlog rather than silently rendering as a grey
capsule that looks like a bug.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Mapping, Sequence

from . import bridge, gamefiles, slugs, unitmesh

INDEX_NAME = "index.json"

#: Bump whenever the baked *content* changes shape or meaning — a new field, a
#: different coordinate space, corrected maths.
#:
#: The bake is incremental: a slug whose ``.mesh`` already exists is reused
#: untouched, which is what makes re-running it cheap. That is also how a
#: format change poisons a library. Correcting the skeleton placement left 59
#: units carrying skeletons from the previous maths, in a file that looked
#: complete and current — the models came out a hundred times too large and
#: every check passed, because the checks read the same stale index.
#:
#: Reuse now requires the version to match, so a change like that re-bakes
#: everything instead of silently mixing two generations of data.
LIBRARY_VERSION = 5

#: URI scheme the bundle uses to name a model from this library.
MODEL_SCHEME = "model://"


@dataclass(frozen=True)
class ModelEntry:
    """One extracted model, as the renderer needs to know it."""

    slug: str
    mesh_file: str
    height: float
    extent_height: float
    radius: float
    parts: tuple[Mapping, ...]
    warnings: tuple[str, ...] = ()
    #: The unit's one bone hierarchy — every skinned part indexes into it.
    skeleton: Sequence = ()
    #: Where this unit's sampled clips live, and how to index them.
    animation: Mapping = None

    @property
    def model_uri(self) -> str:
        return f"{MODEL_SCHEME}{self.slug}"


@dataclass
class BakeReport:
    """What one bake run produced — printed, and asserted on in tests."""

    baked: list[str] = field(default_factory=list)
    reused: list[str] = field(default_factory=list)
    unresolved: list[str] = field(default_factory=list)
    failed: list[tuple[str, str]] = field(default_factory=list)
    warnings: list[tuple[str, str]] = field(default_factory=list)
    #: Art identities that ended up bound to a model. Distinct from the model
    #: count — one Terminator mesh serves three guild-raid identities, so
    #: reporting meshes as coverage understates it.
    bound: list[str] = field(default_factory=list)

    @property
    def model_count(self) -> int:
        return len(self.baked) + len(self.reused)


class ModelLibrary:
    """Read side. Pure once loaded — safe to use with no game build present."""

    def __init__(self, root: Path, payload: Mapping) -> None:
        self.root = Path(root)
        self._payload = payload
        self._models = {
            slug: ModelEntry(
                slug=slug,
                mesh_file=str(entry["file"]),
                height=float(entry.get("height", 0.0)),
                extent_height=float(entry.get("extent_height", 0.0)),
                radius=float(entry.get("radius", 0.0)),
                parts=tuple(entry.get("parts") or ()),
                warnings=tuple(entry.get("warnings") or ()),
                skeleton=entry.get("skeleton") or (),
                animation=entry.get("animation"),
            )
            for slug, entry in (payload.get("models") or {}).items()
        }
        self._bindings = {
            key: str(value["slug"]) for key, value in (payload.get("bindings") or {}).items()
        }

    @classmethod
    def load(cls, root: str | Path) -> "ModelLibrary | None":
        index = Path(root) / INDEX_NAME
        if not index.is_file():
            return None
        return cls(Path(root), json.loads(index.read_text(encoding="utf-8")))

    def __len__(self) -> int:
        return len(self._models)

    @property
    def slugs(self) -> list[str]:
        return sorted(self._models)

    @property
    def unresolved(self) -> list[str]:
        return list(self._payload.get("unresolved") or [])

    def entry(self, slug: str) -> ModelEntry | None:
        return self._models.get(slug)

    def for_art_key(self, art_key: str) -> ModelEntry | None:
        """The model bound to a unit identity, if one was extracted."""
        slug = self._bindings.get(art_key)
        return self._models.get(slug) if slug else None

    def missing_files(self) -> list[str]:
        """Index entries whose mesh buffer is not on disk beside the index."""
        return sorted(
            entry.mesh_file
            for entry in self._models.values()
            if not (self.root / entry.mesh_file).is_file()
        )


# --------------------------------------------------------------------------
# bake
# --------------------------------------------------------------------------


def bake_models(
    art_keys: Iterable[str],
    out_dir: str | Path,
    *,
    force: bool = False,
    resolver: slugs.SlugResolver | None = None,
) -> BakeReport:
    """Extract every model the given unit identities need.

    Incremental by default: a slug whose ``.mesh`` already exists is left
    alone, because re-reading a bundle costs seconds and the corpus shares
    models heavily (one Terminator mesh serves three guild-raid identities).
    """
    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)
    report = BakeReport()

    if resolver is None:
        resolver = slugs.load_resolver(
            gamefiles.config_path(),
            gamefiles.unit_bundle_root(),
            raid_npcs_path=bridge.raid_npcs_path(),
        )

    keys = sorted({key for key in art_keys if key})
    resolutions = resolver.resolve_all(keys)
    report.unresolved = [key for key in keys if key not in resolutions]

    models: dict[str, dict] = {}
    existing = _load_existing(root)

    for slug in sorted({r.slug for r in resolutions.values()}):
        mesh_file = f"{slug}.mesh"
        if not force and slug in existing and (root / mesh_file).is_file():
            models[slug] = existing[slug]
            report.reused.append(slug)
            continue

        bundle_file = gamefiles.unit_bundle(slug)
        if bundle_file is None:
            report.failed.append((slug, "no model bundle on disk"))
            continue
        try:
            model = unitmesh.extract_unit(bundle_file, slug, texture_dir=root / slug)
        except Exception as exc:  # noqa: BLE001 — one bad unit must not lose the run
            report.failed.append((slug, f"{type(exc).__name__}: {exc}"))
            continue
        if model is None:
            report.failed.append((slug, "bundle holds no mesh"))
            continue
        if not model.is_plausible:
            # Rendering a 40 m Space Marine is worse than rendering none: it
            # looks like a physics bug rather than a broken scale assumption.
            report.failed.append((slug, f"implausible height {model.height:.2f}m"))
            continue

        (root / mesh_file).write_bytes(unitmesh.pack_parts(model.parts))
        entry = unitmesh.model_index_entry(model, mesh_file=mesh_file)
        entry["texture_dir"] = slug
        entry.update(_bake_animation(model, root, slug))
        models[slug] = entry
        report.baked.append(slug)
        for warning in model.warnings:
            report.warnings.append((slug, warning))

    bindings = {
        key: {"slug": r.slug, "source": r.source}
        for key, r in sorted(resolutions.items())
        if r.slug in models
    }
    report.bound = sorted(bindings)
    index = {
        "version": LIBRARY_VERSION,
        "source_build": _build_identity(),
        "models": dict(sorted(models.items())),
        "bindings": bindings,
        "unresolved": report.unresolved,
        "failed": [{"slug": slug, "reason": reason} for slug, reason in report.failed],
    }
    (root / INDEX_NAME).write_text(json.dumps(index, indent=1, sort_keys=True), encoding="utf-8")
    return report


def _bake_animation(model, root: Path, slug: str) -> dict:
    """Write the skeleton and sampled clips for one unit.

    **One skeleton per unit, one sample per clip.** Every skinned part indexes
    into the same bone list, so a clip is sampled once and drives all of them —
    which is not a size optimisation but the correctness requirement: parts
    posed through separate skeletons drift apart, and a sword leaves the hand
    that holds it. See :func:`unitmesh.extract_hierarchy`.
    """
    if model.skeleton is None or not any(part.skin is not None for part in model.parts):
        return {}

    clips: dict[str, dict] = {}
    blob = bytearray()
    for role, clip in model.clips:
        frames = unitmesh.sample_clip(clip, model.skeleton)
        if not frames:
            continue
        clips[role] = {
            "duration": round(clip.duration, 4),
            "fps": unitmesh.ANIMATION_FPS,
            "offset": len(blob),
            "frames": len(frames),
            "bones": len(model.skeleton),
        }
        blob += unitmesh.pack_animation(frames)

    out: dict = {"skeleton": unitmesh.pack_skeleton(model.skeleton)}
    if clips:
        anim_file = f"{slug}.anim"
        (root / anim_file).write_bytes(bytes(blob))
        out["animation"] = {"file": anim_file, "clips": clips}
    return out


def _load_existing(root: Path) -> dict[str, dict]:
    """Previously baked entries, but ONLY from this library version.

    A stale entry is worse than no entry: it looks complete, it is current in
    every listing, and nothing downstream can tell it apart from a fresh one.
    """
    index = root / INDEX_NAME
    if not index.is_file():
        return {}
    try:
        payload = json.loads(index.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}
    if int(payload.get("version", 0)) != LIBRARY_VERSION:
        return {}
    return dict(payload.get("models") or {})


def _build_identity() -> str | None:
    try:
        return gamefiles.build_path().name
    except gamefiles.GameBuildNotFound:
        return None


def art_keys_from_timelines(timelines: Sequence) -> list[str]:
    """Every art identity a set of timelines needs, converter-noise removed."""
    from .assets import art_key, is_unresolved  # noqa: PLC0415 — avoid a cycle

    keys = set()
    for timeline in timelines:
        for unit in timeline.scene.units:
            if not is_unresolved(unit):
                keys.add(art_key(unit))
    return sorted(k for k in keys if k)


def art_keys_from_raid_data() -> list[str]:
    """Every guild-raid NPC kind the engine knows, corpus or not.

    The corpus only names the kinds someone has already fought; a wave board
    from a raid nobody captured yet would open on grey boxes. The engine's
    raid extraction lists all of them, so the library is baked ahead of the
    replay that needs it. Kinds that ARE summons (``…PoxwalkerSummon``,
    ``…SmnDeathmark``) also appear in timelines under their ``#summon`` art
    identity, so both forms are baked. Empty when no engine checkout is
    around — a corpus-only machine loses nothing it had.
    """
    path = bridge.raid_npcs_path()
    if path is None:
        return []
    payload = slugs.load_config(path)
    kinds = sorted(str(kind) for kind in (payload.get("npcs") or {}))
    keys = list(kinds)
    keys += [
        kind + slugs.SUMMON_SUFFIX
        for kind in kinds
        if kind.endswith("Summon") or "Smn" in kind
    ]
    return keys

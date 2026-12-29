"""Bake a playback bundle for a renderer that cannot run Python.

Godot runs GDScript, so the renderer cannot call :meth:`PlaybackModel.sample`.
There were two ways to bridge that and only one of them is safe:

* Reimplement the derivation in GDScript — which duplicates exactly the
  trap-laden part (beat grouping, the position cursor, respawn relocations)
  in an untested language. Rejected.
* **Bake the derived tracks into a flat bundle** and leave the renderer doing
  binary search and lerp — about twenty lines of GDScript that are hard to get
  wrong and trivially eyeballed.

Per-frame baking was also rejected: 100s at 30fps across 36 units is ~100k
entries of JSON to express what five move segments already say exactly.

Art bindings are resolved here too, so the renderer never reimplements manifest
precedence.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

from . import director, hits
from .assets import AssetBinding, AssetManifest, art_key
from .boards import BoardGeometry, BoardLibrary, default_library
from .clock import Pacing
from .hexmap import DEFAULT_ELEVATION_STEP, DEFAULT_HEX_SIZE, Vec3, world_from_even_q
from .models import MODEL_SCHEME, ModelLibrary
from .schema import Hex, Timeline
from .tracks import PlaybackModel

BUNDLE_VERSION = 1

#: Supported resource budget for bounded bundle export.
#: Timelines within 100,000 keyframes complete under a 512 MiB address-space cap;
#: larger inputs fail closed with ``ReplayResourceLimitError`` rather than OOMing.
MAX_TIMELINE_EVENTS = 100_000
MAX_BUNDLE_BEATS = 100_000


class ReplayResourceLimitError(ValueError):
    """Raised when a replay exceeds the configured event or beat export budget."""


#: Model library location, relative to the bundle. The renderer resolves mesh
#: and texture paths against this, so both sides agree in one place.
MODELS_DIR_NAME = "models"

#: Where the eye sits on a unit, as a fraction of its standing height. Human
#: eyes are ~93% of the way up; using the full height puts the camera on top of
#: the helmet, which reads as floating.
EYE_HEIGHT_RATIO = 0.93


def _hex(value: Hex | None) -> dict[str, int] | None:
    return None if value is None else {"q": value.q, "r": value.r}


def build_bundle(
    timeline: Timeline,
    *,
    pacing: Pacing | None = None,
    manifest: AssetManifest | None = None,
    hex_size: float | None = None,
    elevation_step: float | None = None,
    boards: BoardLibrary | None = None,
    models: ModelLibrary | None = None,
    model: PlaybackModel | None = None,
    max_events: int | None = None,
    max_beats: int | None = None,
) -> dict[str, Any]:
    """Flatten a timeline into everything a renderer needs, and nothing else.

    Terrain comes from the extracted board geometry when it is available. A
    replay header knows a board's id and size but not its shape, so without the
    library the board is flat — correct, just featureless.
    """
    event_limit = MAX_TIMELINE_EVENTS if max_events is None else max_events
    if event_limit >= 0 and len(timeline.keyframes) > event_limit:
        raise ReplayResourceLimitError(
            f"Timeline has {len(timeline.keyframes)} keyframes, exceeding the supported export limit of {event_limit}."
        )

    if model is not None and (pacing is None or pacing == model.pacing):
        active_model = model
    else:
        active_model = PlaybackModel(timeline, pacing)

    beat_limit = MAX_BUNDLE_BEATS if max_beats is None else max_beats
    if beat_limit >= 0 and len(active_model.beats) > beat_limit:
        raise ReplayResourceLimitError(
            f"Playback model has {len(active_model.beats)} beats, exceeding the supported export limit of {beat_limit}."
        )

    scene = timeline.scene

    library = boards if boards is not None else default_library()
    geometry: BoardGeometry | None = library.get(scene.board_id)
    if hex_size is None:
        hex_size = geometry.hex_world_radius if geometry else DEFAULT_HEX_SIZE
    if elevation_step is None:
        elevation_step = geometry.elevation_step if geometry else DEFAULT_ELEVATION_STEP

    units: list[dict[str, Any]] = []
    for track in sorted(active_model.tracks.values(), key=lambda t: t.unit_id):
        binding = manifest.resolve(track) if manifest is not None else None
        binding = _upgrade_to_model(binding, track, models)
        units.append(
            {
                "id": track.unit_id,
                "team": track.team,
                "type": track.unit_type,
                "static_id": track.static_unit_id,
                "is_boss": track.is_boss,
                "max_hp": track.max_hp,
                "spawn_t": round(track.spawn_t, 4),
                "death_t": None if track.death_t is None else round(track.death_t, 4),
                "origin": _hex(track.origin),
                "footprint": [_hex(h) for h in track.footprint],
                "moves": [
                    {
                        "t0": round(segment.t_start, 4),
                        "t1": round(segment.t_end, 4),
                        "from": _hex(segment.frm),
                        "to": _hex(segment.to),
                        # "spawn" means POP, never interpolate.
                        "kind": segment.kind,
                    }
                    for segment in track.moves
                ],
                "hp": [[round(t, 4), hp] for t, hp in track.hp_points],
                # Unwrapped yaw: lerp raw and it always turns the short way.
                # Deliberately NOT normalised to [-180,180] — see facing.py.
                "facing": [[round(t, 4), round(yaw, 3)] for t, yaw in track.facing],
                "art": binding.to_dict() if binding is not None else None,
            }
        )

    return {
        "version": BUNDLE_VERSION,
        "source": timeline.source_replay,
        "duration": round(active_model.duration, 4),
        "hex": {"size": hex_size, "elevation_step": elevation_step, "layout": "even-q flat-top"},
        "board": _project_board(scene, geometry, library),
        # Only the models this replay actually uses. The library on disk holds
        # every unit ever baked; shipping the whole index would have the
        # renderer loading meshes for a fight it is not showing.
        "models": _project_models(units, models),
        "units": units,
        # Beats are a shot list: one readable moment each, with its lead actor,
        # what it hit, and the camera setup that frames both.
        "beats": _project_beats(active_model, hex_size, elevation_step, geometry),
    }


def _beat_targets(beat: Any) -> list[str]:
    """Who this beat acted on. Ability targets first, then whatever took damage.

    Deduplicated in first-seen order rather than sorted: an ability's declared
    target is the subject of the shot, and everything caught in the blast is
    supporting cast.

    The actor is excluded from its own target list. A ``move`` keyframe carries
    the mover as its ``target``, which is true and useless — framing an
    over-the-shoulder shot of a unit onto itself gives a zero-length aim vector
    and a camera pointed in whatever direction the degenerate case picked. Self
    -targeting abilities (a heal, a buff) land here too, and the right shot for
    those is one subject, not two.
    """
    actor = beat.lead.actor if beat.lead is not None else None
    out: list[str] = []

    def add(unit_id: str | None) -> None:
        if unit_id and unit_id != actor and unit_id not in out:
            out.append(unit_id)

    lead = beat.lead
    if lead is not None:
        for target in lead.data.get("targets") or []:
            add(str(target))
        add(lead.target)
    for event in beat.events:
        if event.kind == "damage":
            add(event.target)
    return out


def _project_beats(
    model: PlaybackModel,
    hex_size: float,
    elevation_step: float,
    geometry: BoardGeometry | None,
) -> list[dict[str, Any]]:
    """Beats plus a baked camera shot each, framed from where people stood."""
    board_centre, ground = _board_frame(model, geometry, hex_size, elevation_step)
    world_cache: dict[tuple[int, int], Vec3] = {}

    def cached_world(hex_: Hex) -> Vec3:
        key = (hex_.q, hex_.r)
        point = world_cache.get(key)
        if point is None:
            point = _world(hex_, hex_size, elevation_step, geometry)
            world_cache[key] = point
        return point

    def world_of(unit_id: str | None, t: float) -> Vec3 | None:
        track = model.tracks.get(unit_id or "")
        if track is None:
            return None
        sampled = track.position_at(t)
        if sampled is None:
            return None
        frm, to, alpha = sampled
        start = cached_world(frm)
        if frm == to or alpha == 0.0:
            return start
        end = cached_world(to)
        if alpha == 1.0:
            return end
        return Vec3(
            x=start.x + (end.x - start.x) * alpha,
            y=start.y + (end.y - start.y) * alpha,
            z=start.z + (end.z - start.z) * alpha,
        )

    out: list[dict[str, Any]] = []
    for beat in model.beats:
        actor_id = beat.lead.actor if beat.lead is not None else None
        targets = _beat_targets(beat)
        # Frame from the END of the beat: a move is interesting where it
        # arrives, and framing its start points the camera at empty ground.
        t = beat.t_end
        actor = world_of(actor_id, t)
        target_points = [p for p in (world_of(uid, t) for uid in targets) if p is not None]
        shot = director.frame(actor, target_points, fallback=board_centre, ground=ground)
        out.append(
            {
                "i": beat.index,
                "t0": round(beat.t_start, 4),
                "t1": round(beat.t_end, 4),
                "turn": beat.turn,
                "kind": beat.kind,
                "actor": actor_id,
                "targets": targets,
                "shot": shot.to_dict(),
                # Empty for the 30 of 78 beats that resolve nothing — a move, a
                # reposition — so the renderer needs no special case for them.
                "hits": [hit.to_dict() for hit in hits.beat_hits(beat)],
            }
        )
    return out


def _world(
    hex_: Hex, hex_size: float, elevation_step: float, geometry: BoardGeometry | None
) -> Vec3:
    elevation = geometry.elevation_at(hex_.q, hex_.r) if geometry is not None else 0
    return world_from_even_q(
        hex_.q, hex_.r, elevation=elevation, hex_size=hex_size, elevation_step=elevation_step
    )


def _board_frame(
    model: PlaybackModel,
    geometry: BoardGeometry | None,
    hex_size: float,
    elevation_step: float,
) -> tuple[Vec3, float]:
    """The board's middle, and the height the camera must clear."""
    scene = model.timeline.scene
    width = geometry.width if geometry is not None else scene.board_width
    height = geometry.height if geometry is not None else scene.board_height
    centre = world_from_even_q(
        max(width - 1, 0) // 2,
        max(height - 1, 0) // 2,
        hex_size=hex_size,
        elevation_step=elevation_step,
    )
    top = max(geometry.elevations, default=0) if geometry is not None else 0
    return centre, top * elevation_step


def _project_models(
    units: list[dict[str, Any]], models: ModelLibrary | None
) -> dict[str, Any]:
    """The mesh manifest for exactly the models this bundle references."""
    if models is None:
        return {"dir": None, "entries": {}}
    wanted = sorted(
        {
            (unit["art"] or {}).get("model", "")[len(MODEL_SCHEME) :]
            for unit in units
            if (unit["art"] or {}).get("model", "").startswith(MODEL_SCHEME)
        }
    )
    entries: dict[str, Any] = {}
    for slug in wanted:
        entry = models.entry(slug)
        if entry is None:
            continue
        entries[slug] = {
            "file": entry.mesh_file,
            "height": entry.height,
            "radius": entry.radius,
            "parts": [dict(part) for part in entry.parts],
            "texture_dir": slug,
            "skeleton": entry.skeleton,
            "animation": entry.animation,
        }
    return {"dir": MODELS_DIR_NAME, "entries": entries}


def _upgrade_to_model(
    binding: AssetBinding | None,
    track: Any,
    models: ModelLibrary | None,
) -> AssetBinding | None:
    """Swap a grey-box stand-in for the extracted model, when one exists.

    Only *placeholders* are upgraded. A hand-written manifest binding is
    somebody's deliberate decision — an oversized boss, a debug colour — and
    silently overriding it would make the manifest a liar. So the precedence
    is: explicit binding, then extracted model, then placeholder.

    Sizes come from the model itself rather than the manifest, because the mesh
    is already in metres and a scale factor on top of a correct size is just an
    opportunity to get it wrong.
    """
    if models is None or binding is None or not binding.is_placeholder:
        return binding
    entry = models.for_art_key(art_key(track))
    if entry is None:
        return binding
    return AssetBinding(
        model=entry.model_uri,
        scale=1.0,
        eye_height=round(entry.height * EYE_HEIGHT_RATIO, 3),
        y_offset=0.0,
        animations=dict(binding.animations),
        tint=None,  # real art carries its own colour; a tint would wash it out
        label=binding.label,
        is_placeholder=False,
    )


def _project_board(
    scene: Any, geometry: BoardGeometry | None, library: BoardLibrary | None = None
) -> dict[str, Any]:
    """Board section of the bundle, preferring extracted geometry."""
    if geometry is None:
        return {
            "id": scene.board_id,
            "width": scene.board_width,
            "height": scene.board_height,
            "elevations": [],
            "levels": [],
            "uvs": [],
            "uv_corners": [],
            "tile_ids": [],
            "surface_offsets": [],
            "texture": None,
            "terrain_source": "none",
            "dimension_mismatch": False,
        }
    # Extracted geometry is authoritative for shape; flag disagreement rather
    # than silently trusting one side.
    mismatch = (scene.board_width, scene.board_height) != (geometry.width, geometry.height)
    return {
        "id": geometry.board_id,
        "width": geometry.width,
        "height": geometry.height,
        "elevations": list(geometry.elevations),
        "levels": list(geometry.levels),
        "terrain_source": "board-data",
        "dimension_mismatch": mismatch,
        "replay_dimensions": [scene.board_width, scene.board_height] if mismatch else None,
        "tile_ids": list(geometry.tile_ids),
        # Per-cell vertical offset in world units. Trenches sink, blocks rise —
        # the game encodes those as tile TYPES at a shared elevation, so without
        # this a trench renders flush with the grass beside it.
        "surface_offsets": list(geometry.surface_offsets),
        "uvs": [list(uv) for uv in geometry.uvs],
        "uv_corners": [list(c) for c in geometry.uv_corners],
        "texture": _texture_ref(geometry, library),
        "image": geometry.image,
        "profile": geometry.profile,
    }


def _texture_ref(geometry: BoardGeometry, library: BoardLibrary | None) -> dict[str, Any] | None:
    """Artwork the renderer should load, by bare filename beside the bundle."""
    if not geometry.has_texture or library is None:
        return None
    source = library.resolve_image(geometry)
    if source is None:
        return None
    return {"file": source.name, "source": str(source)}


def copy_board_texture(bundle: dict[str, Any], out_dir: str | Path) -> Path | None:
    """Place the board artwork next to the bundle so the renderer can load it.

    Game art never enters git — the destination is gitignored, and this is a
    build step, not a checked-in asset.
    """
    texture = (bundle.get("board") or {}).get("texture")
    if not texture or not texture.get("source"):
        return None
    source = Path(texture["source"])
    if not source.is_file():
        return None
    target = Path(out_dir) / source.name
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists() or target.stat().st_size != source.stat().st_size:
        shutil.copy2(source, target)
    return target


def write_bundle(bundle: dict[str, Any], path: str | Path) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as fh:
        json.dump(bundle, fh, indent=1, sort_keys=True)
    return target


#: Where per-replay bundles live, relative to the renderer's data directory.
REPLAYS_DIR_NAME = "replays"
#: The catalog the in-game selector reads.
HALL_NAME = "hall.json"


def build_hall(
    entries: list[dict[str, Any]], catalog: Any, *, default: str | None = None
) -> dict[str, Any]:
    """The catalog plus the one thing it does not carry: which file to load.

    ``catalog.py`` scores attempts; it has no idea where a bundle was written,
    and should not — it is derived from timelines, not from a bake. Joining the
    two here keeps the selector a lookup rather than a second place that knows
    how bundles are named.
    """
    by_stem = {entry["stem"]: entry for entry in entries}
    payload = catalog.to_dict()
    for encounter in payload.get("encounters", []):
        for replay in encounter.get("replays", []):
            entry = by_stem.get(replay.get("stem"))
            if entry is not None:
                replay["bundle"] = entry["bundle"]
                replay["duration"] = entry["duration"]
                replay["units"] = entry["units"]
    payload["dir"] = REPLAYS_DIR_NAME
    # A replay whose bundle failed to bake must not appear as selectable.
    payload["encounters"] = [
        {**e, "replays": [r for r in e.get("replays", []) if r.get("bundle")]}
        for e in payload.get("encounters", [])
    ]
    payload["encounters"] = [e for e in payload["encounters"] if e["replays"]]
    payload["default"] = default or _best_stem(payload["encounters"])
    return payload


def _best_stem(encounters: list[dict[str, Any]]) -> str | None:
    """Open on the hardest-hitting attempt rather than whatever sorted first.

    The corpus is a record of raid attempts, so the run worth showing first is
    the best one — same order the in-game list uses, so the opening fight is
    also the top row instead of an arbitrary one somewhere in the middle.
    """
    playable = [r for e in encounters for r in e.get("replays", [])]
    if not playable:
        return None
    return max(playable, key=lambda r: (r.get("damage_dealt", 0), r.get("stem", "")))["stem"]

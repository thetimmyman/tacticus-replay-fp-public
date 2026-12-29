"""Tacticus replay -> first-person playback.

Layered so the renderer is the only replaceable part:

* :mod:`replay_fp.bridge`   — locates the battle-sim engine (impure, isolated)
* :mod:`replay_fp.timeline` — replay -> :class:`Timeline` (pure reduction)
* :mod:`replay_fp.clock`    — keyframes -> timed beats
* :mod:`replay_fp.tracks`   — beats -> sampleable per-unit state
* :mod:`replay_fp.hexmap`   — board coordinates -> world space
* :mod:`replay_fp.assets`   — units -> art, by manifest
* :mod:`replay_fp.ingest`   — corpus in, timelines out, incrementally
"""

from .assets import AssetBinding, AssetManifest, art_key, is_unresolved
from .boards import BoardGeometry, BoardLibrary, default_library
from .catalog import Catalog, Encounter, ReplayMetrics, TeamStanding, measure
from .clock import Beat, Pacing, build_beats, total_duration
from .export import (
    MAX_BUNDLE_BEATS,
    MAX_TIMELINE_EVENTS,
    ReplayResourceLimitError,
    build_bundle,
    write_bundle,
)
from .hexmap import Axial, Vec3, axial_from_even_q, world_from_even_q
from .ingest import IngestEntry, IngestReport, ingest_corpus
from .preview import PreviewStyle, frame_times, render_ascii, render_svg
from .schema import Hex, Keyframe, Scene, Timeline, UnitSpec
from .timeline import build_timeline, load_timeline, reduce_events, to_json
from .tracks import MoveSegment, PlaybackModel, Snapshot, UnitSnapshot, UnitTrack

__all__ = [
    "AssetBinding",
    "AssetManifest",
    "Axial",
    "Catalog",
    "Encounter",
    "PreviewStyle",
    "ReplayMetrics",
    "TeamStanding",
    "Beat",
    "BoardGeometry",
    "BoardLibrary",
    "Hex",
    "IngestEntry",
    "IngestReport",
    "Keyframe",
    "MAX_BUNDLE_BEATS",
    "MAX_TIMELINE_EVENTS",
    "MoveSegment",
    "Pacing",
    "PlaybackModel",
    "ReplayResourceLimitError",
    "Scene",
    "Snapshot",
    "Timeline",
    "UnitSnapshot",
    "UnitSpec",
    "UnitTrack",
    "Vec3",
    "art_key",
    "axial_from_even_q",
    "build_bundle",
    "build_beats",
    "default_library",
    "build_timeline",
    "ingest_corpus",
    "is_unresolved",
    "load_timeline",
    "measure",
    "frame_times",
    "render_ascii",
    "render_svg",
    "reduce_events",
    "to_json",
    "total_duration",
    "world_from_even_q",
    "write_bundle",
]

__version__ = "0.4.0"

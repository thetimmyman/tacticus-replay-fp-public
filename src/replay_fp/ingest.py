"""Batch ingestion of a replay corpus.

Requirements this satisfies:

* **New replays drop in.** Point it at a directory; it finds and reduces
  everything it doesn't already have.
* **Incremental.** Each source is content-hashed. Re-running a corpus with one
  new capture reduces exactly one capture.
* **Error-isolated.** One malformed replay records its failure and the batch
  continues. A corpus is untrusted input; a single bad file must not cost you
  the other forty.

Output is deterministic — no timestamps in the index — so a rebuild that
changes nothing produces a byte-identical file.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .assets import AssetManifest, art_key, is_unresolved
from .clock import Pacing
from .schema import Timeline
from .timeline import build_timeline, to_json
from .tracks import PlaybackModel

INDEX_NAME = "index.json"
REPLAY_GLOBS = ("REPLAY*.txt", "*.replay.txt")

#: Bump whenever a timeline's *content* changes for an unchanged replay — new
#: fields, corrected reduction, a new resolution step.
#:
#: The cache is keyed on the replay's hash, which answers "has the input
#: changed" and says nothing about whether the code that reads it has. Naming
#: the anonymous NPCs changed every timeline in the corpus and not one byte of
#: any replay, so every entry stayed "fresh" and the whole corpus kept its old
#: content — the identical trap `models.LIBRARY_VERSION` exists for, in the
#: identical shape, one layer up. Bumped to 3 when the engine converter
#: started naming boss-side NPCs positionally — the in-repo
#: stat-ratio heuristic it replaces was retired outright.
TIMELINE_VERSION = 3


@dataclass
class IngestEntry:
    """One replay's ingestion result."""

    stem: str
    source: str
    sha256: str
    ok: bool = True
    error: str | None = None
    board_id: str | None = None
    board_width: int = 0
    board_height: int = 0
    units: int = 0
    turns: int = 0
    keyframes: int = 0
    beats: int = 0
    duration: float = 0.0
    max_footprint: int = 0
    unbound_units: list[str] = field(default_factory=list)
    #: Units the replay converter could not name — a data gap, not an art gap.
    unresolved_units: int = 0
    timeline_path: str | None = None


@dataclass
class IngestReport:
    entries: list[IngestEntry] = field(default_factory=list)
    skipped: int = 0

    @property
    def ok(self) -> list[IngestEntry]:
        return [e for e in self.entries if e.ok]

    @property
    def failed(self) -> list[IngestEntry]:
        return [e for e in self.entries if not e.ok]

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": TIMELINE_VERSION,
            "replays": {e.stem: asdict(e) for e in sorted(self.entries, key=lambda x: x.stem)},
        }


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def find_replays(source_dir: str | Path) -> list[Path]:
    root = Path(source_dir)
    if not root.is_dir():
        return []
    found: set[Path] = set()
    for pattern in REPLAY_GLOBS:
        found.update(p for p in root.glob(pattern) if p.is_file())
    return sorted(found)


def _load_index(out_dir: Path) -> dict[str, dict[str, Any]]:
    index_path = out_dir / INDEX_NAME
    if not index_path.is_file():
        return {}
    try:
        payload = json.loads(index_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return {}
    if int(payload.get("version", 0)) != TIMELINE_VERSION:
        return {}  # produced by different code; its contents are not this format
    return payload.get("replays", {})


def summarise(
    timeline: Timeline,
    *,
    pacing: Pacing | None = None,
    manifest: AssetManifest | None = None,
) -> dict[str, Any]:
    """Derive the index facts for one timeline, including asset coverage."""
    model = PlaybackModel(timeline, pacing)
    scene = timeline.scene
    unbound = manifest.unbound(scene) if manifest is not None else []
    return {
        "board_id": scene.board_id,
        "board_width": scene.board_width,
        "board_height": scene.board_height,
        "units": len(scene.units),
        "turns": timeline.turns,
        "keyframes": len(timeline.keyframes),
        "beats": len(model.beats),
        "duration": round(model.duration, 3),
        "max_footprint": max((len(u.footprint) for u in scene.units), default=0),
        # Grouped by art identity, not by instance — this is a work list.
        # Converter-unresolved units are counted separately, not listed as art.
        "unbound_units": sorted({art_key(u) for u in unbound if not is_unresolved(u)}),
        "unresolved_units": sum(1 for u in scene.units if is_unresolved(u)),
    }


def ingest_corpus(
    source_dir: str | Path,
    out_dir: str | Path,
    *,
    force: bool = False,
    pacing: Pacing | None = None,
    manifest: AssetManifest | None = None,
    builder: Any = None,
) -> IngestReport:
    """Reduce every replay in ``source_dir`` into ``out_dir``. Incremental.

    ``builder`` overrides the replay->Timeline function (defaults to the engine
    bridge). Injecting it keeps this orchestration testable with no engine.
    """
    builder = builder or build_timeline
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    previous = {} if force else _load_index(out_path)
    report = IngestReport()

    for replay in find_replays(source_dir):
        digest = sha256_of(replay)
        cached = previous.get(replay.stem)
        timeline_file = out_path / f"{replay.stem}.timeline.json"

        if (
            cached
            and cached.get("sha256") == digest
            and cached.get("ok")
            and timeline_file.is_file()
        ):
            report.entries.append(IngestEntry(**cached))
            report.skipped += 1
            continue

        entry = IngestEntry(stem=replay.stem, source=str(replay), sha256=digest)
        try:
            timeline = builder(replay)
            timeline_file.write_text(to_json(timeline), encoding="utf-8")
            entry.timeline_path = str(timeline_file)
            for key, value in summarise(timeline, pacing=pacing, manifest=manifest).items():
                setattr(entry, key, value)
        except Exception as exc:  # noqa: BLE001 — a corpus is untrusted input
            entry.ok = False
            entry.error = f"{type(exc).__name__}: {exc}"
        report.entries.append(entry)

    (out_path / INDEX_NAME).write_text(
        json.dumps(report.to_dict(), indent=2, sort_keys=True), encoding="utf-8"
    )
    return report

"""Corpus ingestion: incremental, error-isolated, deterministic."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

from replay_fp.assets import AssetManifest
from replay_fp.ingest import (
    INDEX_NAME,
    TIMELINE_VERSION,
    find_replays,
    ingest_corpus,
    sha256_of,
)
from replay_fp.schema import Timeline


def _corpus(tmp_path: Path, names=("REPLAY01.txt", "REPLAY02.txt")) -> Path:
    source = tmp_path / "corpus"
    source.mkdir()
    for index, name in enumerate(names):
        (source / name).write_text(f"payload-{index}", encoding="utf-8")
    return source


def _builder(timeline: Timeline):
    """A stand-in for the engine bridge — keeps these tests pure."""
    calls: list[Path] = []

    def build(path: Path) -> Timeline:
        calls.append(Path(path))
        return replace(timeline, source_replay=Path(path).name)

    build.calls = calls  # type: ignore[attr-defined]
    return build


def test_finds_both_replay_naming_conventions(tmp_path: Path) -> None:
    source = _corpus(tmp_path, ("REPLAY01.txt", "battle.replay.txt", "notes.md"))
    assert {p.name for p in find_replays(source)} == {"REPLAY01.txt", "battle.replay.txt"}


def test_missing_corpus_is_empty_not_an_error(tmp_path: Path) -> None:
    assert find_replays(tmp_path / "nope") == []


def test_ingest_writes_a_timeline_per_replay(tmp_path: Path, timeline: Timeline) -> None:
    source, out = _corpus(tmp_path), tmp_path / "out"
    report = ingest_corpus(source, out, builder=_builder(timeline))
    assert len(report.ok) == 2
    assert (out / "REPLAY01.timeline.json").is_file()
    assert (out / INDEX_NAME).is_file()


def test_index_carries_the_facts_you_need_to_triage(tmp_path: Path, timeline: Timeline) -> None:
    report = ingest_corpus(_corpus(tmp_path), tmp_path / "out", builder=_builder(timeline))
    entry = report.ok[0]
    assert entry.board_id == "GB_Test_01"
    assert entry.units == 3
    assert entry.turns == 2
    assert entry.beats > 0
    assert entry.duration > 0
    assert entry.max_footprint == 4


def test_reingest_skips_unchanged_replays(tmp_path: Path, timeline: Timeline) -> None:
    source, out = _corpus(tmp_path), tmp_path / "out"
    ingest_corpus(source, out, builder=_builder(timeline))

    second = _builder(timeline)
    report = ingest_corpus(source, out, builder=second)
    assert report.skipped == 2
    assert second.calls == [], "unchanged replays were rebuilt"


def test_only_the_new_replay_is_processed(tmp_path: Path, timeline: Timeline) -> None:
    source, out = _corpus(tmp_path), tmp_path / "out"
    ingest_corpus(source, out, builder=_builder(timeline))

    (source / "REPLAY03.txt").write_text("payload-new", encoding="utf-8")
    second = _builder(timeline)
    report = ingest_corpus(source, out, builder=second)
    assert [p.name for p in second.calls] == ["REPLAY03.txt"]
    assert report.skipped == 2


def test_edited_replay_is_reprocessed(tmp_path: Path, timeline: Timeline) -> None:
    source, out = _corpus(tmp_path), tmp_path / "out"
    ingest_corpus(source, out, builder=_builder(timeline))

    (source / "REPLAY01.txt").write_text("mutated", encoding="utf-8")
    second = _builder(timeline)
    ingest_corpus(source, out, builder=second)
    assert [p.name for p in second.calls] == ["REPLAY01.txt"]


def test_force_rebuilds_everything(tmp_path: Path, timeline: Timeline) -> None:
    source, out = _corpus(tmp_path), tmp_path / "out"
    ingest_corpus(source, out, builder=_builder(timeline))
    second = _builder(timeline)
    report = ingest_corpus(source, out, force=True, builder=second)
    assert len(second.calls) == 2
    assert report.skipped == 0


def test_one_bad_replay_does_not_kill_the_batch(tmp_path: Path, timeline: Timeline) -> None:
    source, out = _corpus(tmp_path), tmp_path / "out"

    def flaky(path: Path) -> Timeline:
        if Path(path).name == "REPLAY01.txt":
            raise ValueError("corrupt frame table")
        return timeline

    report = ingest_corpus(source, out, builder=flaky)
    assert len(report.failed) == 1
    assert len(report.ok) == 1
    assert "corrupt frame table" in report.failed[0].error


def test_failed_replay_retries_next_run(tmp_path: Path, timeline: Timeline) -> None:
    """A failure must not be cached as if it were a result."""
    source, out = _corpus(tmp_path), tmp_path / "out"
    ingest_corpus(source, out, builder=lambda p: (_ for _ in ()).throw(ValueError("boom")))

    second = _builder(timeline)
    report = ingest_corpus(source, out, builder=second)
    assert len(second.calls) == 2
    assert len(report.ok) == 2


def test_index_is_byte_stable_across_noop_rebuilds(tmp_path: Path, timeline: Timeline) -> None:
    source, out = _corpus(tmp_path), tmp_path / "out"
    ingest_corpus(source, out, builder=_builder(timeline))
    first = (out / INDEX_NAME).read_bytes()
    ingest_corpus(source, out, builder=_builder(timeline))
    assert (out / INDEX_NAME).read_bytes() == first


def test_index_reports_unbound_art(tmp_path: Path, timeline: Timeline) -> None:
    bound = AssetManifest.from_dict(
        {"bindings": [{"match": {"unit_id": "hero"}, "model": "heroes/crisis.glb"}]}
    )
    report = ingest_corpus(
        _corpus(tmp_path), tmp_path / "out", builder=_builder(timeline), manifest=bound
    )
    unbound = report.ok[0].unbound_units
    assert "GuildBoss11Boss1TauRiptide" in unbound
    assert not any("TauCrisis" == u for u in unbound)


def test_sha256_detects_content_change(tmp_path: Path) -> None:
    path = tmp_path / "a.txt"
    path.write_text("one", encoding="utf-8")
    first = sha256_of(path)
    path.write_text("two", encoding="utf-8")
    assert sha256_of(path) != first


def test_index_is_readable_json(tmp_path: Path, timeline: Timeline) -> None:
    out = tmp_path / "out"
    ingest_corpus(_corpus(tmp_path), out, builder=_builder(timeline))
    payload = json.loads((out / INDEX_NAME).read_text(encoding="utf-8"))
    assert payload["version"] == TIMELINE_VERSION
    assert set(payload["replays"]) == {"REPLAY01", "REPLAY02"}


def test_an_index_from_another_version_is_not_reused(tmp_path: Path, timeline: Timeline) -> None:
    """The cache is keyed on the REPLAY's hash, which says nothing about the
    code that reads it. Naming the anonymous NPCs changed every timeline in the
    corpus and not one byte of any replay — so without this every entry stayed
    "fresh" and kept its old content.
    """
    source, out = _corpus(tmp_path), tmp_path / "out"
    ingest_corpus(source, out, builder=_builder(timeline))
    assert ingest_corpus(source, out, builder=_builder(timeline)).skipped == 2

    index = out / INDEX_NAME
    payload = json.loads(index.read_text(encoding="utf-8"))
    payload["version"] = TIMELINE_VERSION + 1
    index.write_text(json.dumps(payload), encoding="utf-8")
    assert ingest_corpus(source, out, builder=_builder(timeline)).skipped == 0

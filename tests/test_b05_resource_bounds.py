"""B05 resource budget and 512 MiB 100k-event export verification."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from replay_fp import (
    MAX_BUNDLE_BEATS,
    MAX_TIMELINE_EVENTS,
    ReplayResourceLimitError,
    Timeline,
    build_bundle,
    to_json,
    write_bundle,
)
from replay_fp.cli import main as cli_main
from replay_fp.clock import Pacing
from replay_fp.schema import Keyframe
from replay_fp.tracks import PlaybackModel


def test_resource_budget_constants_are_explicit() -> None:
    assert MAX_TIMELINE_EVENTS == 100_000
    assert MAX_BUNDLE_BEATS == 100_000


def test_build_bundle_refuses_timeline_exceeding_max_events(timeline: Timeline) -> None:
    with pytest.raises(ReplayResourceLimitError, match=r"9 keyframes.*limit of 5"):
        build_bundle(timeline, max_events=5)


def test_build_bundle_refuses_default_100k_overflow() -> None:
    huge = Timeline(
        source_replay="OVERFLOW.txt",
        keyframes=[Keyframe(seq=i, turn=1, kind="turn_start") for i in range(MAX_TIMELINE_EVENTS + 1)],
    )
    with pytest.raises(ReplayResourceLimitError, match=r"100001 keyframes.*100000"):
        build_bundle(huge)


def test_cli_export_fails_gracefully_without_partial_output_when_over_budget(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    import replay_fp.export as export_mod

    monkeypatch.setattr(export_mod, "MAX_TIMELINE_EVENTS", 4)
    tl = Timeline(
        source_replay="SMALL_CAP.txt",
        keyframes=[Keyframe(seq=i, turn=1, kind="turn_start") for i in range(6)],
    )
    tl_path = tmp_path / "over.timeline.json"
    out_path = tmp_path / "bundle.json"
    tl_path.write_text(to_json(tl), encoding="utf-8")

    rc = cli_main(["export", str(tl_path), "-o", str(out_path)])
    captured = capsys.readouterr()
    assert rc == 2
    assert "6 keyframes" in captured.err
    assert not out_path.exists()


def test_build_bundle_reuses_existing_playback_model_identically(
    timeline: Timeline, tmp_path: Path
) -> None:
    pacing = Pacing(turn_gap=1.0, move=1.0, ability=1.0)
    direct = build_bundle(timeline, pacing=pacing)
    model = PlaybackModel(timeline, pacing=pacing)
    reused = build_bundle(timeline, pacing=pacing, model=model)
    assert reused == direct

    p1 = write_bundle(direct, tmp_path / "direct.json")
    p2 = write_bundle(reused, tmp_path / "reused.json")
    assert p1.read_bytes() == p2.read_bytes()


def test_100k_synthetic_pipeline_completes_under_512mib_address_space(tmp_path: Path) -> None:
    """Verify the 512 MiB RLIMIT_AS child boundary on 100,000 synthetic events."""
    events_path = tmp_path / "synthetic_100k.jsonl"
    bundle_path = tmp_path / "bundle_100k.json"

    with events_path.open("w", encoding="utf-8") as fh:
        fh.write(
            json.dumps(
                {
                    "seq": 0,
                    "turn": 1,
                    "type": "turn_start",
                    "board_id": "GB_Test_01",
                    "board_width": 7,
                    "board_height": 10,
                }
            )
            + "\n"
        )
        turn = 1
        for seq in range(1, 100_000):
            if seq % 20 == 0:
                turn += 1
                row = {"seq": seq, "turn": turn, "type": "turn_start"}
            elif seq % 3 == 1:
                row = {
                    "seq": seq,
                    "turn": turn,
                    "type": "action_executed",
                    "source_id": "hero",
                    "payload": {
                        "action_type": "move",
                        "position": {"q": seq % 4, "r": (seq // 4) % 8},
                    },
                }
            elif seq % 3 == 2:
                row = {
                    "seq": seq,
                    "turn": turn,
                    "type": "action_executed",
                    "source_id": "hero",
                    "payload": {
                        "action_type": "ability",
                        "ability_id": "strike",
                        "targets": ["boss"],
                    },
                }
            else:
                row = {
                    "seq": seq,
                    "turn": turn,
                    "type": "damage_applied",
                    "source_id": "hero",
                    "target_id": "boss",
                    "payload": {
                        "damage": 5,
                        "final_damage": 5,
                        "is_crit": seq % 9 == 0,
                        "damage_breakdown": {"remaining_hp": max(10_000_000 - seq * 5, 1)},
                    },
                }
            fh.write(json.dumps(row) + "\n")

    script = """
import json, resource, sys, time
cap = 512 * 1024 * 1024
resource.setrlimit(resource.RLIMIT_AS, (cap, cap))
resource.setrlimit(resource.RLIMIT_CPU, (30, 30))

from pathlib import Path
from replay_fp.boards import BoardLibrary
from replay_fp.export import build_bundle, write_bundle
from replay_fp.schema import Timeline
from replay_fp.timeline import reduce_events, to_json
from replay_fp.tracks import PlaybackModel

events_path = Path(sys.argv[1])
bundle_path = Path(sys.argv[2])
entity_map = {
    "hero": {
        "unit_id": "hero",
        "team": "player",
        "unit_type": "hero",
        "initial_hp": 1_000_000,
        "max_hp": 1_000_000,
        "position": {"q": 0, "r": 0},
    },
    "boss": {
        "unit_id": "boss",
        "team": "boss",
        "unit_type": "boss",
        "is_boss": True,
        "initial_hp": 10_000_000,
        "max_hp": 10_000_000,
        "position": {"q": 4, "r": 2},
        "occupied_tiles": [
            {"q": 4, "r": 2},
            {"q": 5, "r": 2},
            {"q": 4, "r": 3},
            {"q": 5, "r": 3},
        ],
    },
}

t0 = time.perf_counter()
with events_path.open("r", encoding="utf-8") as fh:
    events = [json.loads(line) for line in fh]
t_parse = time.perf_counter() - t0

t1 = time.perf_counter()
tl = reduce_events(events, entity_map)
t_reduce = time.perf_counter() - t1

t2 = time.perf_counter()
raw = to_json(tl)
tl_roundtrip = Timeline.from_dict(json.loads(raw))
del raw
t_roundtrip = time.perf_counter() - t2

t3 = time.perf_counter()
model = PlaybackModel(tl_roundtrip)
t_model = time.perf_counter() - t3

_ = model.sample(0.0)
sample_latencies_ms = []
duration = max(model.duration, 1.0)
for idx in range(1000):
    ts = (idx / 999.0) * duration
    s0 = time.perf_counter()
    snap = model.sample(ts)
    sample_latencies_ms.append((time.perf_counter() - s0) * 1000.0)
    assert snap.units

t4 = time.perf_counter()
bundle = build_bundle(tl_roundtrip, boards=BoardLibrary({}))
write_bundle(bundle, bundle_path)
t_export = time.perf_counter() - t4

vm_peak_kb = 0
vm_hwm_kb = 0
proc_status = Path("/proc/self/status")
if proc_status.is_file():
    for line in proc_status.read_text(encoding="utf-8").splitlines():
        if line.startswith("VmPeak:"):
            vm_peak_kb = int(line.split()[1])
        elif line.startswith("VmHWM:"):
            vm_hwm_kb = int(line.split()[1])

sample_latencies_ms.sort()
print(json.dumps({
    "events": len(events),
    "keyframes": len(tl_roundtrip.keyframes),
    "beats": len(bundle["beats"]),
    "parse_s": round(t_parse, 4),
    "reduce_s": round(t_reduce, 4),
    "roundtrip_s": round(t_roundtrip, 4),
    "model_s": round(t_model, 4),
    "export_s": round(t_export, 4),
    "sample_p50_ms": round(sample_latencies_ms[500], 4),
    "sample_p95_ms": round(sample_latencies_ms[950], 4),
    "sample_max_ms": round(sample_latencies_ms[-1], 4),
    "vm_peak_kb": vm_peak_kb,
    "vm_hwm_kb": vm_hwm_kb,
    "bundle_bytes": bundle_path.stat().st_size,
}))
"""
    proc = subprocess.run(
        [sys.executable, "-c", script, str(events_path), str(bundle_path)],
        capture_output=True,
        text=True,
        timeout=45,
        check=False,
    )
    assert proc.returncode == 0, f"512 MiB subprocess failed:\\nSTDOUT: {proc.stdout}\\nSTDERR: {proc.stderr}"
    metrics = json.loads(proc.stdout.strip())
    assert metrics["events"] == 100_000
    assert metrics["keyframes"] == 100_000
    assert metrics["beats"] > 0
    assert metrics["bundle_bytes"] > 1_000_000
    if metrics["vm_peak_kb"] > 0:
        assert metrics["vm_peak_kb"] < 512 * 1024

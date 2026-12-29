"""``replay-fp`` — build, ingest and inspect playback timelines."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .assets import AssetManifest, art_key, is_unresolved
from .catalog import Catalog
from .clock import Pacing
from .export import (
    HALL_NAME,
    MODELS_DIR_NAME,
    REPLAYS_DIR_NAME,
    ReplayResourceLimitError,
    build_bundle,
    build_hall,
    copy_board_texture,
    write_bundle,
)
from .ingest import ingest_corpus
from .models import (
    ModelLibrary,
    art_keys_from_raid_data,
    art_keys_from_timelines,
    bake_models,
)
from .preview import frame_times, render_ascii, render_svg
from .timeline import build_timeline, load_timeline, to_json
from .tracks import PlaybackModel

DEFAULT_MANIFEST = Path(__file__).resolve().parents[2] / "bindings/manifest.json"


def _err(message: str = "") -> None:
    print(message, file=sys.stderr)


def _load_manifest(path: Path | None) -> AssetManifest | None:
    candidate = path or DEFAULT_MANIFEST
    if not candidate.is_file():
        return None
    return AssetManifest.load(candidate)


def _describe(model: PlaybackModel, manifest: AssetManifest | None) -> None:
    scene = model.timeline.scene
    _err(f"board       : {scene.board_id} ({scene.board_width}x{scene.board_height})")
    _err(f"units       : {len(scene.units)}")
    _err(f"turns       : {model.timeline.turns}")
    _err(f"keyframes   : {len(model.timeline.keyframes)}")
    _err(f"beats       : {len(model.beats)}")
    _err(f"duration    : {model.duration:.2f}s")
    biggest = max((len(u.footprint) for u in scene.units), default=0)
    _err(f"max footprint: {biggest} hex")
    if manifest is not None:
        unbound = manifest.unbound(scene)
        # Same grouping as the ingest report: art identities, not instances.
        needed = sorted({art_key(u) for u in unbound if not is_unresolved(u)})
        unresolved = sum(1 for u in scene.units if is_unresolved(u))
        _err(f"art coverage: {manifest.coverage(scene):.0%} ({len(needed)} models needed)")
        if unresolved:
            _err(f"unresolved  : {unresolved} units the converter could not name")
        for spec in needed:
            _err(f"  needs art  : {spec}")


def _cmd_build(args: argparse.Namespace) -> int:
    timeline = build_timeline(args.replay)
    model = PlaybackModel(timeline, Pacing())
    _err(f"replay      : {timeline.source_replay}")
    _describe(model, _load_manifest(args.manifest))
    out = args.out or Path("out") / f"{args.replay.stem}.timeline.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(to_json(timeline), encoding="utf-8")
    _err(f"\nwrote {out}")
    return 0


def _cmd_ingest(args: argparse.Namespace) -> int:
    report = ingest_corpus(
        args.source,
        args.out,
        force=args.force,
        manifest=_load_manifest(args.manifest),
    )
    _err(f"ingested {len(report.ok)} ok, {len(report.failed)} failed, {report.skipped} unchanged\n")
    for entry in sorted(report.ok, key=lambda e: e.stem):
        _err(
            f"  {entry.stem:<12} {str(entry.board_id):<26} "
            f"units={entry.units:<3} turns={entry.turns:<3} "
            f"beats={entry.beats:<4} {entry.duration:>7.1f}s  fp={entry.max_footprint}"
        )
    for entry in report.failed:
        _err(f"  {entry.stem:<12} FAILED  {entry.error}")
    needed = sorted({unit for e in report.ok for unit in e.unbound_units})
    if needed:
        _err(f"\nart backlog ({len(needed)} unbound):")
        for unit in needed:
            _err(f"  {unit}")
    return 1 if report.failed else 0


def _cmd_inspect(args: argparse.Namespace) -> int:
    timeline = load_timeline(args.timeline)
    model = PlaybackModel(timeline, Pacing())
    _err(f"timeline    : {args.timeline}")
    _describe(model, _load_manifest(args.manifest))
    if args.at is not None:
        snapshot = model.sample(args.at)
        _err(f"\nstate at t={snapshot.t:.2f}s (turn {snapshot.turn}, beat {snapshot.beat_index}):")
        for unit in snapshot.alive():
            where = (
                f"{unit.frm.q},{unit.frm.r}"
                if unit.alpha == 0.0
                else f"{unit.frm.q},{unit.frm.r}->{unit.to.q},{unit.to.r} @{unit.alpha:.2f}"
            )
            _err(f"  {unit.unit_id:<38} {where:<22} hp={unit.hp}/{unit.max_hp}")
    return 0


def _load_all_timelines(out_dir: Path) -> list:
    return [load_timeline(p) for p in sorted(out_dir.glob("*.timeline.json"))]


def _cmd_hall(args: argparse.Namespace) -> int:
    timelines = _load_all_timelines(args.out)
    if not timelines:
        _err(f"no timelines in {args.out} — run `replay-fp ingest` first")
        return 2
    catalog = Catalog.from_timelines(timelines)

    for family, encounters in sorted(catalog.families().items()):
        _err(f"\n{family}")
        for encounter in encounters:
            best = encounter.best
            cleared = " CLEARED" if best and best.cleared else ""
            _err(
                f"  {encounter.board_id:<26} {encounter.attempts:>2} attempt(s)  "
                f"best {best.damage_dealt:>10,}{cleared}"
            )

    _err(f"\ntop teams (by best single attempt):")
    for rank, standing in enumerate(catalog.top_teams(limit=args.limit), start=1):
        _err(
            f"  {rank:>2}. {standing.best_damage:>10,}  "
            f"avg {standing.average_damage:>10,.0f}  "
            f"x{standing.attempts}  {', '.join(standing.team)}"
        )

    out = args.hall or args.out / "hall.json"
    out.write_text(json.dumps(catalog.to_dict(), indent=2, sort_keys=True), encoding="utf-8")
    _err(f"\nwrote {out}")
    return 0


def _cmd_preview(args: argparse.Namespace) -> int:
    model = PlaybackModel(load_timeline(args.timeline), Pacing())
    manifest = _load_manifest(args.manifest)

    if args.ascii:
        print(render_ascii(model, args.at if args.at is not None else 0.0))
        return 0

    if args.frames:
        out_dir = args.out or Path("out/frames")
        out_dir.mkdir(parents=True, exist_ok=True)
        for index, t in enumerate(frame_times(model, args.frames)):
            target = out_dir / f"{args.timeline.stem}.{index:04d}.svg"
            target.write_text(render_svg(model, t, manifest=manifest), encoding="utf-8")
        _err(f"wrote {args.frames} frames to {out_dir}")
        return 0

    t = args.at if args.at is not None else 0.0
    svg = render_svg(model, t, manifest=manifest)
    out = args.out or Path("out") / f"{args.timeline.stem}.t{t:.0f}.svg"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(svg, encoding="utf-8")
    _err(f"wrote {out}  (t={t:.2f}s of {model.duration:.2f}s)")
    return 0


def _cmd_models(args: argparse.Namespace) -> int:
    """Extract unit models from the game build into a reusable library."""
    timelines = _load_all_timelines(args.timelines)
    if not timelines:
        _err(f"no timelines in {args.timelines} — run `replay-fp ingest` first")
        return 2
    # Corpus identities plus every raid NPC kind the engine knows, so a raid
    # nobody has captured yet still opens on real models.
    raid_keys = art_keys_from_raid_data()
    keys = sorted({*art_keys_from_timelines(timelines), *raid_keys})
    report = bake_models(keys, args.out, force=args.force)

    _err(f"art identities : {len(keys)} ({len(raid_keys)} from engine raid data)")
    _err(f"models baked   : {len(report.baked)} (+{len(report.reused)} reused)")
    _err(f"coverage       : {len(report.bound)}/{len(keys)} identities bound "
         f"to {report.model_count} meshes")
    for slug, reason in report.failed:
        _err(f"  FAILED {slug}: {reason}")
    for slug, warning in report.warnings:
        _err(f"  warn {slug}: {warning}")
    if report.unresolved:
        _err(f"\nno model in the game build ({len(report.unresolved)}):")
        for key in report.unresolved:
            _err(f"  {key}")
    _err(f"\nwrote {Path(args.out) / 'index.json'}")
    return 1 if report.failed else 0


def _cmd_export_all(args: argparse.Namespace) -> int:
    """Bake every replay plus the catalog, so fights are switchable in-game."""
    timelines = _load_all_timelines(args.timelines)
    if not timelines:
        _err(f"no timelines in {args.timelines} — run `replay-fp ingest` first")
        return 2

    data_dir = args.out
    replays_dir = data_dir / REPLAYS_DIR_NAME
    replays_dir.mkdir(parents=True, exist_ok=True)
    manifest = _load_manifest(args.manifest)
    models = ModelLibrary.load(args.models or data_dir / MODELS_DIR_NAME)
    if models is None:
        _err("no model library — run `replay-fp models` first, units will be grey boxes")

    entries: list[dict] = []
    textures: set[str] = set()
    for timeline in timelines:
        stem = Path(timeline.source_replay).stem or "replay"
        try:
            bundle = build_bundle(timeline, manifest=manifest, models=models, hex_size=args.hex_size)
        except ReplayResourceLimitError as exc:
            _err(f"error: {stem}: {exc}")
            return 2
        write_bundle(bundle, replays_dir / f"{stem}.json")
        # Artwork sits beside the bundles and is shared: two attempts on one
        # board must not copy the same texture twice.
        texture = copy_board_texture(bundle, replays_dir)
        if texture is not None:
            textures.add(texture.name)
        entries.append(
            {
                "stem": stem,
                "bundle": f"{stem}.json",
                "duration": bundle["duration"],
                "units": len(bundle["units"]),
                "models": len(bundle["models"]["entries"]),
                "board": bundle["board"]["id"],
            }
        )

    catalog = Catalog.from_timelines(timelines)
    hall = build_hall(entries, catalog, default=args.default)
    (data_dir / HALL_NAME).write_text(json.dumps(hall, indent=1, sort_keys=True), encoding="utf-8")

    total_models = max((e["models"] for e in entries), default=0)
    _err(f"replays   : {len(entries)}")
    _err(f"encounters: {len(hall['encounters'])} across {len(hall.get('families') or {})} bosses")
    _err(f"artwork   : {len(textures)} board textures")
    _err(f"models    : up to {total_models} meshes in one fight")
    _err(f"default   : {hall['default']}")
    for entry in sorted(entries, key=lambda e: -e["duration"])[:5]:
        _err(
            f"  {entry['stem']:<12} {str(entry['board']):<22} "
            f"{entry['units']:>3} units  {entry['duration']:>7.1f}s"
        )
    _err(f"\nwrote {data_dir / HALL_NAME} and {len(entries)} bundles")
    return 0


def _cmd_export(args: argparse.Namespace) -> int:
    """Bake a renderer bundle — the Godot project's whole world."""
    timeline = load_timeline(args.timeline)
    out = args.out or Path("godot/data/bundle.json")
    models = ModelLibrary.load(args.models or out.parent / MODELS_DIR_NAME)
    try:
        bundle = build_bundle(
            timeline,
            manifest=_load_manifest(args.manifest),
            hex_size=args.hex_size,
            models=models,
        )
    except ReplayResourceLimitError as exc:
        _err(f"error: {exc}")
        return 2
    write_bundle(bundle, out)
    texture = copy_board_texture(bundle, out.parent)
    _err(f"board    : {bundle['board']['id']} ({bundle['board']['width']}x{bundle['board']['height']})")
    _err(f"units    : {len(bundle['units'])}")
    _err(f"beats    : {len(bundle['beats'])}")
    _err(f"duration : {bundle['duration']:.2f}s")
    board = bundle["board"]
    if board["terrain_source"] == "board-data":
        _err(f"terrain  : {len(board['elevations'])} cells, levels {board['levels']}")
    else:
        _err("terrain  : NONE — board geometry unavailable, board will be flat")
    if board.get("dimension_mismatch"):
        _err(f"WARNING  : replay says {board['replay_dimensions']}, geometry wins")
    if texture is not None:
        _err(f"artwork  : {texture.name} ({texture.stat().st_size // 1024} KiB)")
    elif board["terrain_source"] == "board-data":
        _err("artwork  : none found — board will render untextured")
    _err(f"hex size : {bundle['hex']['size']}m, elevation step "
         f"{bundle['hex']['elevation_step']}m ({bundle['hex']['layout']})")
    entries = bundle["models"]["entries"]
    placeholders = sum(1 for u in bundle["units"] if (u["art"] or {}).get("is_placeholder"))
    if entries:
        tallest = max(entries.items(), key=lambda kv: kv[1]["height"])
        _err(f"models   : {len(entries)} meshes, tallest {tallest[0]} at {tallest[1]['height']:.1f}m")
    else:
        _err("models   : NONE — run `replay-fp models` first, units will be grey boxes")
    _err(f"unbound  : {placeholders}/{len(bundle['units'])} units still on placeholders")
    _err(f"\nwrote {out}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="replay-fp",
        description="Reduce Tacticus replays to engine-agnostic playback timelines.",
    )
    parser.add_argument("-m", "--manifest", type=Path, default=None, help="asset manifest")
    sub = parser.add_subparsers(dest="command", required=True)

    build = sub.add_parser("build", help="reduce one replay")
    build.add_argument("replay", type=Path)
    build.add_argument("-o", "--out", type=Path, default=None)
    build.set_defaults(func=_cmd_build)

    ingest = sub.add_parser("ingest", help="reduce a whole corpus, incrementally")
    ingest.add_argument("source", type=Path, help="directory of replay captures")
    ingest.add_argument("-o", "--out", type=Path, default=Path("out"))
    ingest.add_argument("--force", action="store_true", help="rebuild even if unchanged")
    ingest.set_defaults(func=_cmd_ingest)

    inspect = sub.add_parser("inspect", help="describe or sample a built timeline")
    inspect.add_argument("timeline", type=Path)
    inspect.add_argument("--at", type=float, default=None, help="sample playback at T seconds")
    inspect.set_defaults(func=_cmd_inspect)

    hall = sub.add_parser("hall", help="encounters, top replays and top teams")
    hall.add_argument("out", type=Path, nargs="?", default=Path("out"))
    hall.add_argument("--hall", type=Path, default=None, help="hall.json destination")
    hall.add_argument("--limit", type=int, default=10)
    hall.set_defaults(func=_cmd_hall)

    preview = sub.add_parser("preview", help="render a headless SVG/ASCII frame")
    preview.add_argument("timeline", type=Path)
    preview.add_argument("--at", type=float, default=None, help="time in seconds")
    preview.add_argument("--ascii", action="store_true", help="print to the terminal")
    preview.add_argument("--frames", type=int, default=None, help="dump N evenly spaced frames")
    preview.add_argument("-o", "--out", type=Path, default=None)
    preview.set_defaults(func=_cmd_preview)

    models = sub.add_parser("models", help="extract unit models from the game build")
    models.add_argument("timelines", type=Path, nargs="?", default=Path("out"))
    models.add_argument("-o", "--out", type=Path, default=Path("godot/data/models"))
    models.add_argument("--force", action="store_true", help="re-extract even if baked")
    models.set_defaults(func=_cmd_models)

    export_all = sub.add_parser(
        "export-all", help="bake every replay + the catalog, switchable in-game"
    )
    export_all.add_argument("timelines", type=Path, nargs="?", default=Path("out"))
    export_all.add_argument("-o", "--out", type=Path, default=Path("godot/data"))
    export_all.add_argument("--models", type=Path, default=None, help="model library dir")
    export_all.add_argument("--default", type=str, default=None, help="replay to open on")
    export_all.add_argument("--hex-size", type=float, default=2.0)
    export_all.set_defaults(func=_cmd_export_all)

    export = sub.add_parser("export", help="bake a renderer bundle for Godot")
    export.add_argument("timeline", type=Path)
    export.add_argument("-o", "--out", type=Path, default=None)
    export.add_argument("--models", type=Path, default=None, help="model library dir")
    export.add_argument(
        "--hex-size", type=float, default=2.0,
        help="hex centre-to-corner in metres (2.0 puts a hero on a ~3.5m tile)",
    )
    export.set_defaults(func=_cmd_export)

    args = parser.parse_args(argv)
    if args.command == "export" and not args.timeline.is_file():
        parser.error(f"no such timeline: {args.timeline}")
    if args.command == "preview" and not args.timeline.is_file():
        parser.error(f"no such timeline: {args.timeline}")
    if args.command == "build" and not args.replay.is_file():
        parser.error(f"no such replay: {args.replay}")
    if args.command == "inspect" and not args.timeline.is_file():
        parser.error(f"no such timeline: {args.timeline}")
    return args.func(args)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())

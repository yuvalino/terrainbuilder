"""``terrainbuilder``: build what a ``terrainbuilder.toml`` describes.

    terrainbuilder build                  everything
    terrainbuilder build wrp              only the world file
    terrainbuilder build satellite layermask
    terrainbuilder info                   the values the build will use
"""
from __future__ import annotations

import argparse
import sys
import time

from . import DEFAULT_FILE, TARGETS, Project, ProjectError, __version__


def _progress(quiet: bool, what: str):
    if quiet:
        return None
    state = {"at": 0.0}

    def show(done, total):
        now = time.monotonic()
        if done == total or now - state["at"] > 0.5:
            state["at"] = now
            print(f"\r  {what} {done}/{total}", end="\n" if done == total else "", file=sys.stderr, flush=True)
    return show


def _info(p: Project) -> None:
    print(f"map frame   {p.name}")
    print(f"output      {p.output}")
    print(f"terrain     {p.grid_size} x {p.grid_size} samples, {p.cell_size:g} m cells, "
          f"{p.terrain_size:g} m, origin {p.easting:g} / {p.northing:g}")
    try:
        s = p.layer_settings()
        d = p.sampler()
    except (ProjectError, OSError) as e:
        print(f"tiles       {e}")
    else:
        if d is not None:
            print(f"tiles       {d.tiles_per_row} x {d.tiles_per_row} of {p.tile_size} px, {d.overlap} px overlap, "
                  f"{d.effective_coverage:g} m each")
        print(f"tile grid   {s.sat_grid_cell_size} terrain cells per tile, material cell of "
              f"{s.texture_layer_cells} terrain cell(s), up to {s.max_materials} surfaces per tile")
        print(f"layers      {s.out_dir}  (named {s.layers_prefix})")
    print(f"world file  {p.wrp_path}  ({p.wrp_format})")
    for layer in p.object_layers:
        print(f"objects     {layer.name}: {layer.file}" + ("  (hidden)" if layer.hidden else ""))
    print(f"cache       {p.cache_dir}")


def _report_wrp(out: dict) -> None:
    print(f"wrp         {out['path']}: {out['objects']} objects, {out['size']} bytes")
    missing = out.get("missing") or {}
    if missing:
        total = sum(missing.values())
        print(f"left out {total} objects of {len(missing)} names that no template library has:", file=sys.stderr)
        for name, n in sorted(missing.items(), key=lambda kv: -kv[1])[:20]:
            print(f"  {name}  ({n})", file=sys.stderr)


def _build(p: Project, args) -> None:
    targets = args.targets or list(TARGETS)
    for t in targets:
        if t not in TARGETS:
            raise ProjectError(f"unknown target {t!r}: choose from {', '.join(TARGETS)}")
    cache = not args.no_cache
    # one target at a time, so each gets its own progress line and report
    for target in [t for t in TARGETS if t in targets]:
        out = p.build([target], cache=cache, clean=args.clean, workers=args.workers,
                      progress=_progress(args.quiet, target))[target]
        if target == "wrp":
            _report_wrp(out)
        else:
            note = "unchanged, skipped" if out["cached"] else "written"
            extra = f", {out['materials']} materials" if "materials" in out else ""
            print(f"{target:11s} {out['files']} files{extra} ({note})")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="terrainbuilder", description="Build what a terrainbuilder.toml describes.")
    ap.add_argument("--version", action="version", version=__version__)
    sub = ap.add_subparsers(dest="command", required=True)

    def common(sp):
        sp.add_argument("-p", "--project", default=DEFAULT_FILE, metavar="PATH",
                        help=f"the project file or its folder (default: {DEFAULT_FILE} in the current folder)")

    sp = sub.add_parser("info", help="show the values the build will use")
    common(sp)
    sp = sub.add_parser("build", help="make the targets (all of them by default)")
    sp.add_argument("targets", nargs="*", metavar="target",
                    help="what to make: " + ", ".join(TARGETS) + " (default: all)")
    common(sp)
    sp.add_argument("--no-cache", action="store_true",
                    help="make the satellite and layermask steps again even when nothing changed")
    sp.add_argument("--clean", action="store_true", help="delete the tiles' old files first")
    sp.add_argument("--workers", type=int, default=None, metavar="N", help="number of threads")
    sp.add_argument("-q", "--quiet", action="store_true", help="no progress counter")
    args = ap.parse_args(argv)
    try:
        p = Project.load(args.project)
        if args.command == "info":
            _info(p)
        else:
            _build(p, args)
    except (ProjectError, OSError, ValueError, NotImplementedError) as e:
        print(f"terrainbuilder: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

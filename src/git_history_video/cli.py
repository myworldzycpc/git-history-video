"""Command line interface: collect -> build -> render (or previews)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from . import __version__
from .api import make_renderer
from .collect import collect_repositories, load_collection, write_collection
from .dataset import build_dataset, load_dataset, write_dataset


def _csv(value: Any) -> list[str]:
    if not value:
        return []
    if isinstance(value, (list, tuple)):
        out: list[str] = []
        for item in value:
            out.extend(_csv(item))
        return out
    return [x.strip() for x in str(value).split(",") if x.strip()]


def _parse_opt(text: str) -> tuple[str, Any]:
    if "=" not in text:
        raise argparse.ArgumentTypeError("--opt expects KEY=VALUE")
    key, raw = text.split("=", 1)
    key = key.strip()
    try:
        value: Any = json.loads(raw)
    except json.JSONDecodeError:
        value = raw.strip()
    return key, value


def cmd_collect(args: argparse.Namespace) -> int:
    collection = collect_repositories(
        args.repos,
        branches=_csv(args.branch),
        revision_range=args.range,
        cache_dir=args.cache_dir or (Path(args.out) / "_clones"),
        refresh_remote=args.refresh,
    )
    target = write_collection(collection, args.out)
    print(f"Collection: {target}")
    print(json.dumps({
        "sources": len(collection["sources"]),
        "commit_objects": len(collection["commits"]),
        "source_counts": {s["name"]: s["commit_count"] for s in collection["sources"]},
    }, ensure_ascii=False, indent=2))
    return 0


def cmd_build(args: argparse.Namespace) -> int:
    source = Path(args.source) if args.source else Path(args.data) / "collection.json"
    collection = load_collection(source)
    dataset = build_dataset(
        collection,
        points_only=_csv(args.points_only),
        authors=_csv(args.author),
        exclude_authors=_csv(args.exclude_author),
        since=args.since,
        until=args.until,
        dedupe_fields=_csv(args.dedupe),
        dedupe_scope=args.dedupe_scope,
        timezone_hours=args.timezone_hours,
    )
    out = Path(args.out) if args.out else Path(args.data) / "dataset.json"
    target = write_dataset(dataset, out)
    print(f"Dataset: {target}")
    print(json.dumps(dataset["stats"], ensure_ascii=False, indent=2))
    print("repositories:")
    for r in dataset["repos"]:
        print(f"  {r['id']} {r['name']:<32} {r['commit_count']:5d} commits  {'[points only]' if r['points_only'] else ''}")
    print("authors:", ", ".join(f"{a['name']} ({a['count']})" for a in dataset["authors"][:15]))
    return 0


def cmd_render(args: argparse.Namespace) -> int:
    data = Path(args.data)
    if data.is_dir():
        data = data / "dataset.json"
    dataset = load_dataset(data)
    overrides: dict[str, Any] = {}
    # Only pass explicitly provided options; model-specific defaults are
    # chosen by make_timeline_config (max window 5d delayed / 30d predictive).
    friendly = {
        "intro": args.intro,
        "tail": args.tail,
        "lookahead_events": args.lookahead,
        "moving_average_gaps": args.moving_average_gaps,
        "gap_winsor_minutes": args.gap_winsor_minutes,
        "zoom_in_tau_seconds": args.zoom_in_tau,
        "zoom_out_tau_seconds": args.zoom_out_tau,
        "min_window_days": args.min_window_days,
        "max_window_days": args.max_window_days,
        "predictive_density_gamma": args.density_gamma,
        "local_band_minutes": args.local_band_minutes,
        "predictive_local_count_lo": args.local_count_lo,
        "predictive_local_count_hi": args.local_count_hi,
        "predictive_zoom_in_sigma_seconds": args.predictive_zoom_in_sigma,
        "predictive_zoom_out_tau_seconds": args.predictive_zoom_out_tau,
        "previous_visible_margin": args.previous_visible_margin,
        "previous_visibility_horizon_hours": args.previous_visibility_horizon_hours,
    }
    for key, value in friendly.items():
        if value is not None:
            overrides[key] = value
    for text in args.opt or []:
        key, value = _parse_opt(text)
        overrides[key] = value
    renderer = make_renderer(
        dataset,
        zoom=args.zoom,
        duration=args.duration,
        title=args.title,
        subtitle=args.subtitle,
        timezone_hours=args.timezone_hours,
        max_visible_labels=args.max_visible_labels if args.max_visible_labels >= 0 else None,
        legend_title=args.legend_title,
        log_template=args.log_template,
        **overrides,
    )
    if args.stills:
        times = [float(x) for x in args.stills.split(",") if x.strip()]
        out_dir = Path(args.stills_dir) if args.stills_dir else Path(args.out).with_suffix("").parent / "stills"
        paths = renderer.render_stills(times, out_dir)
        print(f"Stills: {len(paths)} PNG -> {out_dir}")
        return 0
    start_frame = int(round(args.start * 60))
    end_frame = renderer.n_frames if args.end is None else min(renderer.n_frames, int(round(args.end * 60)))
    if start_frame < 0 or end_frame <= start_frame:
        raise SystemExit(f"invalid clip: --start {args.start}, --end {args.end}; duration={args.duration}s")
    output = Path(args.out)
    renderer.render_video(output, start_frame=start_frame, end_frame=end_frame)
    print(f"Clip: {start_frame / 60:.2f}s..{end_frame / 60:.2f}s of {renderer.n_frames / 60:.2f}s timeline -> {output}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="git-history-video",
        description="Turn Git repositories into a cinematic commit-history film. Steps can be run separately and data can be reused.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("collect", help="read commits from local paths and/or remote Git URLs")
    p.add_argument("repos", nargs="+", help="local repository path or Git URL (repeat freely)")
    p.add_argument("--out", "-o", default="ghv-data", help="data directory for collection.json (default: ghv-data)")
    p.add_argument("--branch", action="append", help="branch name/glob to include; may repeat or comma-separate. Default: all refs")
    p.add_argument("--range", help="Git revision range (e.g. v1..v2) instead of walking refs")
    p.add_argument("--cache-dir", help="directory for remote bare mirrors (default: <out>/_clones)")
    p.add_argument("--refresh", action="store_true", help="fetch updates for an existing remote mirror")
    p.set_defaults(func=cmd_collect)

    p = sub.add_parser("build", help="filter/normalise a saved collection into dataset.json")
    p.add_argument("data", nargs="?", default="ghv-data", help="data directory (or use --source collection.json)")
    p.add_argument("--source", help="collection.json path; default: <data>/collection.json")
    p.add_argument("--out", "-o", help="output dataset.json; default: <data>/dataset.json")
    p.add_argument("--author", action="append", help="include regex on 'Name <email>' (may repeat)")
    p.add_argument("--exclude-author", action="append", help="exclude regex on 'Name <email>' (may repeat)")
    p.add_argument("--since", help="inclusive lower bound (ISO date/time or epoch; date-only uses timezone)")
    p.add_argument("--until", help="inclusive upper bound (date-only includes whole day)")
    p.add_argument("--points-only", help="comma-separated repository names (or source ids) rendered as dots only")
    p.add_argument("--dedupe", help="comma-separated fields: message,subject,time,author,author_name,author_email")
    p.add_argument("--dedupe-scope", choices=["global", "repo"], default="global")
    p.add_argument("--timezone-hours", type=float, default=8.0, help="timezone for naive date-only filters (default 8)")
    p.set_defaults(func=cmd_build)

    p = sub.add_parser("render", help="render a full film, a clip (--start/--end) or PNG stills (--stills)")
    p.add_argument("data", help="dataset.json or a data directory containing it")
    p.add_argument("--out", "-o", default="git-history-video.mp4", help="output MP4 (or stills parent name)")
    p.add_argument("--start", type=float, default=0.0, help="clip start in video seconds (state is simulated from 0)")
    p.add_argument("--end", type=float, help="clip end in video seconds; default: whole timeline")
    p.add_argument("--duration", type=float, default=360.0, help="full timeline length in seconds (default 360)")
    p.add_argument("--zoom", choices=["delayed", "predictive"], default="delayed", help="adaptive zoom model")
    p.add_argument("--title", default="Git 提交长河")
    p.add_argument("--subtitle", help="header subtitle; default auto year range")
    p.add_argument("--timezone-hours", type=float, default=8.0, help="display timezone offset (default UTC+8)")
    p.add_argument("--max-visible-labels", type=int, default=20, help="safety cap for extreme bursts; <0 disables")
    p.add_argument("--legend-title", default="当前提交者")
    p.add_argument("--log-template", default="{author} 在 {repo} 提交了「{subject}」",
                   help="format string; placeholders {author}{repo}{subject}{author_email}")
    p.add_argument("--stills", help="comma-separated absolute video times in seconds; render PNGs instead of video")
    p.add_argument("--stills-dir", help="output folder for --stills")
    # Friendly timeline controls
    p.add_argument("--intro", type=float)
    p.add_argument("--tail", type=float)
    p.add_argument("--lookahead", type=int, help="K target events (both models)")
    p.add_argument("--moving-average-gaps", type=int, help="delayed: N recent gaps in the moving average")
    p.add_argument("--gap-winsor-minutes", type=float, help="delayed: cap each gap contribution (minutes)")
    p.add_argument("--zoom-in-tau", type=float, help="delayed: zoom-in time constant in seconds")
    p.add_argument("--zoom-out-tau", type=float, help="delayed: zoom-out time constant in seconds")
    p.add_argument("--min-window-days", type=float)
    p.add_argument("--max-window-days", type=float)
    p.add_argument("--density-gamma", type=float, help="predictive: density boost exponent")
    p.add_argument("--local-band-minutes", type=float, help="predictive: +/- band for micro-burst count")
    p.add_argument("--local-count-lo", type=float)
    p.add_argument("--local-count-hi", type=float)
    p.add_argument("--predictive-zoom-in-sigma", type=float)
    p.add_argument("--predictive-zoom-out-tau", type=float)
    p.add_argument("--previous-visible-margin", type=float, help="delayed: visibility guard margin")
    p.add_argument("--previous-visibility-horizon-hours", type=float, help="delayed: guard horizon in hours")
    p.add_argument("--opt", action="append", metavar="KEY=VALUE",
                   help="override any TimelineConfig field, value parsed as JSON; repeatable")
    p.set_defaults(func=cmd_render)
    return parser


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8")
        except Exception:
            pass
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except (ValueError, RuntimeError, OSError) as exc:
        parser.error(str(exc))
        return 2  # pragma:none


if __name__ == "__main__":
    raise SystemExit(main())

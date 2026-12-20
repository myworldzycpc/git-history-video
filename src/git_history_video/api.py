"""Small high-level helpers for Python users of the library."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

from .dataset import load_dataset
from .render import FPS, H, W, FilmRenderer
from .timeline import TimelineConfig


def make_timeline_config(zoom: str = "delayed", duration: float = 360.0, **overrides: Any) -> TimelineConfig:
    """Create a validated TimelineConfig with model-appropriate defaults.

    Extra keyword arguments are any :class:`TimelineConfig` field, e.g.
    ``moving_average_gaps=6`` or ``density_gamma`` aliases below.  For the
    delayed model max_window_days defaults to 5; for predictive it defaults
    to 30.
    """
    if zoom not in ("delayed", "predictive"):
        raise ValueError("zoom must be 'delayed' or 'predictive'")
    values: dict[str, Any] = dict(width=W, height=H, fps=FPS, duration=float(duration), zoom_model=zoom)
    # Friendly aliases for a couple of commonly tuned values.
    if "lookahead_events" in overrides:
        k = overrides.pop("lookahead_events")
        values.setdefault("visible_events_target", k)
        values.setdefault("past_ahead_events", k)
    if "gap_winsor_minutes" in overrides:
        values["gap_winsor_days"] = float(overrides.pop("gap_winsor_minutes")) / 1440.0
    if "previous_visibility_horizon_hours" in overrides:
        values["previous_visibility_horizon_days"] = float(overrides.pop("previous_visibility_horizon_hours")) / 24.0
    if "local_band_minutes" in overrides:
        values["predictive_local_band_days"] = float(overrides.pop("local_band_minutes")) / 1440.0
    if "density_gamma" in overrides:
        values["predictive_density_gamma"] = float(overrides.pop("density_gamma"))
    if "local_count_lo" in overrides:
        values["predictive_local_count_lo"] = float(overrides.pop("local_count_lo"))
    if "local_count_hi" in overrides:
        values["predictive_local_count_hi"] = float(overrides.pop("local_count_hi"))
    if "max_window_days" not in overrides:
        values["max_window_days"] = 5.0 if zoom == "delayed" else 30.0
    values.update(overrides)
    allowed = set(TimelineConfig.__dataclass_fields__)
    bad = sorted(set(values) - allowed)
    if bad:
        raise TypeError(f"unknown TimelineConfig option(s): {', '.join(bad)}")
    if (values["width"], values["height"], values["fps"]) != (W, H, FPS):
        raise ValueError("the film renderer currently supports 1920x1080 at 60 fps; duration and zoom are tunable")
    cfg = TimelineConfig(**values)
    if cfg.duration <= cfg.intro + cfg.tail + 0.1:
        raise ValueError("duration must be greater than intro + tail (+ at least 0.1s of active timeline)")
    return cfg


def make_renderer(
    dataset: Mapping[str, Any] | str | Path,
    *,
    zoom: str = "delayed",
    duration: float = 360.0,
    title: str = "Git 提交长河",
    subtitle: str | None = None,
    timezone_hours: float = 8.0,
    max_visible_labels: int | None = 20,
    legend_title: str = "当前提交者",
    log_template: str = "{author} 在 {repo} 提交了「{subject}」",
    timeline_config: TimelineConfig | None = None,
    **timeline_overrides: Any,
) -> FilmRenderer:
    obj = load_dataset(dataset) if isinstance(dataset, (str, Path)) else dict(dataset)
    cfg = timeline_config or make_timeline_config(zoom, duration, **timeline_overrides)
    return FilmRenderer(
        obj,
        timeline_config=cfg,
        title=title,
        subtitle=subtitle,
        timezone_hours=timezone_hours,
        max_visible_labels=max_visible_labels,
        legend_title=legend_title,
        log_template=log_template,
    )


def render_video(
    dataset: Mapping[str, Any] | str | Path,
    output: str | Path,
    *,
    start: float = 0.0,
    end: float | None = None,
    zoom: str = "delayed",
    duration: float = 360.0,
    title: str = "Git 提交长河",
    subtitle: str | None = None,
    timezone_hours: float = 8.0,
    max_visible_labels: int | None = 20,
    timeline_config: TimelineConfig | None = None,
    **timeline_overrides: Any,
) -> FilmRenderer:
    """Render a full film or a frame-exact [start,end) video clip (seconds)."""
    renderer = make_renderer(
        dataset, zoom=zoom, duration=duration, title=title, subtitle=subtitle,
        timezone_hours=timezone_hours, max_visible_labels=max_visible_labels,
        timeline_config=timeline_config, **timeline_overrides,
    )
    start_frame = int(round(float(start) * FPS))
    end_frame = renderer.n_frames if end is None else int(round(float(end) * FPS))
    if start_frame < 0 or end_frame <= start_frame or end_frame > renderer.n_frames:
        raise ValueError(
            f"invalid clip: start={start}s end={end}s; timeline is {renderer.n_frames / FPS:.3f}s"
        )
    renderer.render_video(Path(output), start_frame=start_frame, end_frame=end_frame)
    return renderer


def render_stills(
    dataset: Mapping[str, Any] | str | Path,
    times: Sequence[float],
    out_dir: str | Path,
    *,
    zoom: str = "delayed",
    duration: float = 360.0,
    title: str = "Git 提交长河",
    subtitle: str | None = None,
    timezone_hours: float = 8.0,
    max_visible_labels: int | None = 20,
    timeline_config: TimelineConfig | None = None,
    **timeline_overrides: Any,
) -> list[Path]:
    """Render single-frame PNG previews at absolute video times (seconds)."""
    if not times:
        raise ValueError("times must not be empty")
    renderer = make_renderer(
        dataset, zoom=zoom, duration=duration, title=title, subtitle=subtitle,
        timezone_hours=timezone_hours, max_visible_labels=max_visible_labels,
        timeline_config=timeline_config, **timeline_overrides,
    )
    return renderer.render_stills([float(t) for t in times], Path(out_dir))

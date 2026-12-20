#!/usr/bin/env python3
"""Render the 1920x1080 / 60 fps Git commit history film.

Only `data/dataset.json` and the derived timeline are needed to render; all
network / Git access happened in the extraction scripts.
"""

from __future__ import annotations

import argparse
import bisect
import datetime as dt
import json
import math
import os
import shutil
import subprocess
import sys
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from . import theme
from .timeline import TimelineConfig, TimelineModel


ROOT = Path(__file__).resolve().parents[1]
FPS = 60
W, H = 1920, 1080
AXIS_LEFT = 352
PLAYHEAD_X = 1408
WINDOW = 1056

DOT_R = 5.0
VAULT_R = 2.35
LABEL_OFFSET = 16.0
LABEL_MAX_W = 244.0
LANE_STEP = 27.0
LANE_GAP = 4.0
TRACK_MIN_H = 34.0
TRACK_GAP = 8.0
VAULT_TRACK_H = 24.0
LANE0_OFFSET = 17.0
VAULT_Y_OFFSET = 12.5
TRACKS_TOP = 178.0

LOGO_FONT = "msyh.ttc"
BOLD_FONT = "msyhbd.ttc"
MONO_FONT = "consola.ttf"
MONO_BOLD = "consolab.ttf"
DATE_FONT = "bahnschrift.ttf"

# Legend
LEGEND_LEFT = 1686
LEGEND_RIGHT = 1858
LEGEND_TEXT_X = 1712
LEGEND_ROW_H = 27.0
LEGEND_BOTTOM_CENTER = 1016.0

# Logs (bottom-left; transparent, no panel rectangle)
LOG_X = 64
LOG_BASE = 1031.0
LOG_LINE_H = 27.0
LOG_ROWS = 6
LOG_TOP_BASE = LOG_BASE - (LOG_ROWS - 1) * LOG_LINE_H
LOG_MAX_W = 1110.0
LOG_FONT_SIZE = 18

# Header
TITLE_X = 86
TITLE_TOP = 24
DATE_RIGHT = 1856
DATE_TOP = 42

TZ = dt.timezone(dt.timedelta(hours=8))
LOOKAHEAD_EVENTS = int(os.environ.get("GIT_HISTORY_LOOKAHEAD", "16"))


def clamp(x: float, a: float = 0.0, b: float = 1.0) -> float:
    return a if x < a else b if x > b else x


def smoothstep(x: float) -> float:
    x = clamp(x)
    return x * x * (3.0 - 2.0 * x)


def ease_out_cubic(x: float) -> float:
    x = clamp(x)
    return 1.0 - (1.0 - x) ** 3


def ease_out_back(x: float, s: float = 1.55) -> float:
    x = clamp(x)
    return 1.0 + (s + 1.0) * (x - 1.0) ** 3 + s * (x - 1.0) ** 2


def rgba(rgb: tuple[int, int, int], alpha: float) -> tuple[int, int, int, int]:
    return rgb[0], rgb[1], rgb[2], int(round(clamp(alpha) * 255.0))


def lighten(rgb: tuple[int, int, int], amount: float) -> tuple[int, int, int]:
    return tuple(int(round(c + (255 - c) * amount)) for c in rgb)  # type: ignore[return-value]


def darken(rgb: tuple[int, int, int], amount: float) -> tuple[int, int, int]:
    return tuple(int(round(c * (1.0 - amount))) for c in rgb)  # type: ignore[return-value]


def make_dot_sprite(rgb: tuple[int, int, int], radius: float) -> Image.Image:
    """Luminous anti-aliased dot with a restrained halo."""
    size = int(math.ceil(radius * 2.0 + 22.0))
    if size % 2:
        size += 1
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    cx = cy = (size - 1) / 2.0
    d = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    core = np.clip(radius + 0.5 - d, 0.0, 1.0)
    # Halo fades completely before the sprite boundary.
    sigma = radius * 1.25
    halo = 0.34 * np.exp(-0.5 * (d / sigma) ** 2)
    edge = np.clip((size / 2.0 - 2.0 - d) / 4.0, 0.0, 1.0)
    halo *= edge
    hot = 0.38 * np.exp(-0.5 * (d / max(0.55 * radius, 0.8)) ** 2)
    base = np.array(rgb, dtype=np.float32)
    core_rgb = base[None, None, :] * (1.0 - hot[..., None]) + 255.0 * hot[..., None]
    halo_rgb = np.clip(base[None, None, :] * 1.08 + 8.0, 0, 255)
    a_core = core[..., None]
    a_halo = (halo * (1.0 - core))[..., None]
    alpha = a_core[..., 0] + halo * (1.0 - core)
    # Already-blended straight RGB avoids dark fringes on paste.
    premult = core_rgb * a_core + halo_rgb * a_halo
    straight = np.where(alpha[..., None] > 1e-5, premult / np.maximum(alpha[..., None], 1e-5), base[None, None, :])
    out = np.empty((size, size, 4), dtype=np.uint8)
    out[..., :3] = np.clip(np.rint(straight), 0, 255).astype(np.uint8)
    out[..., 3] = np.clip(np.rint(alpha * 255.0), 0, 255).astype(np.uint8)
    return Image.fromarray(out, "RGBA")


def make_background() -> Image.Image:
    """Midnight blueprint: flat ink with a barely-there dot lattice."""
    arr = np.empty((H, W, 3), dtype=np.uint8)
    arr[:] = theme.INK
    # A slightly lighter masthead band; both are flat colours (banding-safe).
    arr[:129, :, :] = (13, 22, 38)
    # Intentional dotted paper texture rather than a fragile 8-bit gradient.
    dots = np.array([22, 35, 53], dtype=np.uint8)
    for y in range(160, 1064, 36):
        for x in range(40, 1900, 36):
            arr[y : y + 1, x : x + 1, :] = dots
    # Sparse larger crosses at every fourth intersection for gentle structure.
    cross = np.array([29, 45, 65], dtype=np.uint8)
    for y in range(160, 1064, 144):
        for x in range(40, 1900, 144):
            arr[y, max(0, x - 1) : min(W, x + 2), :] = cross
            arr[max(0, y - 1) : min(H, y + 2), x, :] = cross
    return Image.fromarray(arr, "RGB")


@dataclass
class TrackState:
    rid: str
    slot_h: float = 0.0
    target_slot: float = 0.0
    opacity: float = 0.0
    reveal: float = 0.0
    lane_count: int = 1
    target_lanes: int = 1
    active: bool = True
    y_top: float = TRACKS_TOP


@dataclass
class LogEntry:
    order: int
    idx: int
    born: float
    y: float = 0.0


class FilmRenderer:
    """Render a canonical dataset.  Only the dataset and timeline are needed.

    Parameters
    ----------
    timeline_config:
        Full :class:`TimelineConfig` (duration, zoom model and every tunable).
        When omitted, a 360-second 1920x1080/60 timeline is created.
    title, subtitle:
        Header text.  The subtitle defaults to an all-branches year range.
    timezone_hours:
        Offset used for the date ruler, rolling date and header month labels.
    max_visible_labels:
        Layout safety valve for extremely dense same-time bursts (newest N
        labelled arrivals are kept).  Set to 0/None to disable.
    """

    def __init__(
        self,
        dataset: dict[str, Any],
        out_size: tuple[int, int] = (W, H),
        *,
        timeline_config: TimelineConfig | None = None,
        title: str = "Git 提交长河",
        subtitle: str | None = None,
        timezone_hours: float = 8.0,
        max_visible_labels: int | None = 20,
        legend_title: str = "当前提交者",
        log_template: str = "{author} 在 {repo} 提交了「{subject}」",
    ):
        self.dataset = dataset
        self.width, self.height = out_size
        self.cfg = timeline_config or TimelineConfig(
            width=self.width, height=self.height, duration=360.0, fps=FPS,
            axis_left=AXIS_LEFT, playhead_x=PLAYHEAD_X, window_px=WINDOW,
            visible_events_target=LOOKAHEAD_EVENTS, past_ahead_events=LOOKAHEAD_EVENTS,
            tracks_top=int(TRACKS_TOP), tracks_bottom=956, tick_top=169, tick_bottom=1003,
        )
        if (self.cfg.width, self.cfg.height, self.cfg.fps) != (W, H, FPS):
            raise ValueError(f"this renderer supports {W}x{H}@{FPS} fps timelines only")
        self.timezone_hours = float(timezone_hours)
        self.timezone = dt.timezone(dt.timedelta(hours=self.timezone_hours))
        self.title = title
        self.max_visible_labels = max_visible_labels
        self.legend_title = legend_title
        self.log_template = log_template
        self.timeline = TimelineModel(dataset, self.cfg)
        self.n_frames = self.timeline.n_frames
        if subtitle is None:
            start_year = dt.datetime.fromtimestamp(self.timeline.t_first, self.timezone).year
            end_year = dt.datetime.fromtimestamp(self.timeline.t_last, self.timezone).year
            subtitle = f"COMMIT CHRONICLE   /   ALL BRANCHES   /   {start_year} — {end_year}"
        self.subtitle = subtitle
        self.authors = dataset["authors"]
        self.author_by_id = {a["id"]: a for a in self.authors}
        self.author_rank = {a["id"]: i for i, a in enumerate(self.authors)}
        self.palette = theme.build_palette(self.authors)
        self.repos = dataset["repos"]
        self.repo_by_id = {r["id"]: r for r in self.repos}
        self.vault_ids = [r["id"] for r in self.repos if r.get("points_only")]
        self.vault_id_set = set(self.vault_ids)
        self.commits = dataset["commits"]
        self.n_commits = len(self.commits)

        self.labelled = list(self.timeline.labelled)
        self.lab_times = self.timeline.labelled_times.astype(np.float64)
        self.lab_spawn = self.timeline.spawn_global.astype(np.float64)
        self.vault_by_rid: dict[str, list[dict[str, Any]]] = {}
        self.vault_times_by_rid: dict[str, np.ndarray] = {}
        self.vault_spawn_by_rid: dict[str, np.ndarray] = {}
        for rid in self.vault_ids:
            rows = sorted([c for c in self.commits if c["repo_id"] == rid], key=lambda c: (c["committer_time"], c["hash"]))
            self.vault_by_rid[rid] = rows
            times = np.array([c["committer_time"] for c in rows], dtype=np.float64)
            self.vault_times_by_rid[rid] = times
            self.vault_spawn_by_rid[rid] = self._invert_spawn(times) if len(times) else np.empty(0)
        self.all_times = np.sort(np.array([c["committer_time"] for c in self.commits], dtype=np.float64))

        # Fonts
        self.label_font = theme.font(LOGO_FONT, 18)
        self.log_font = theme.font(LOGO_FONT, LOG_FONT_SIZE)
        self.repo_font = theme.font(LOGO_FONT, 19)
        self.repo_fonts = {
            r["id"]: theme.fit_font_size(r["name"], LOGO_FONT, 19, 14, AXIS_LEFT - 22 - 64)
            for r in self.repos
        }
        self.legend_name_font = theme.font(LOGO_FONT, 16)
        self.legend_header_font = theme.font(LOGO_FONT, 14)
        self.small_mono = theme.font(MONO_FONT, 13)
        self.small_mono14 = theme.font(MONO_FONT, 14)
        self.title_font = theme.font(BOLD_FONT, 44)
        self.subtitle_font = theme.font("segoeui.ttf", 15)
        self.date_font = theme.font(DATE_FONT, 54)
        self.speed_font = theme.font(MONO_FONT, 13)

        # Text fitting for commit labels.
        self.label_text: list[str] = []
        self.label_width = np.zeros(len(self.labelled), dtype=np.float32)
        for i, c in enumerate(self.labelled):
            txt = theme.fit_text(c["subject"], self.label_font, LABEL_MAX_W)
            self.label_text.append(txt)
            self.label_width[i] = self.label_font.getlength(txt)

        # Log text layout; My Vault is intentionally omitted from the log.
        self.log_runs: list[list[tuple[str, tuple[int, int, int]]]] = []
        self.log_run_offsets: list[list[float]] = []
        self.log_author_w: list[float] = []
        for c in self.labelled:
            ar = self.author_by_id[c["author_id"]]
            aid = c["author_id"]
            rname = self.repo_by_id[c["repo_id"]]["name"]
            author_rgb = self.palette[aid]
            # Generic sentence template.  Names/subject are laid out as coloured
            # runs; custom templates may use {author}, {repo}, {subject}, and
            # {author_email}.  Unknown braces are left to str.format errors so a
            # bad template fails loudly instead of silently dropping text.
            template = self.log_template
            marker = "\x00"
            preview = template.format(author=marker, repo=marker, subject=marker, author_email=marker)
            # Measure the fixed template text (all placeholder copies have the
            # same width here because we draw placeholder tokens with a fixed
            # visible style below).  This keeps the original multi-colour look
            # for the default Chinese template.
            lead = template.split("{subject}")[0].format(author=ar["name"], repo=rname, author_email=c.get("author_email", ""))
            closing = template.split("{subject}")[1].format(author=ar["name"], repo=rname, author_email=c.get("author_email", "")) if "{subject}" in template else ""
            lead_w = self.log_font.getlength(lead)
            closing_w = self.log_font.getlength(closing)
            remain = LOG_MAX_W - lead_w - closing_w
            msg = theme.fit_text(c["subject"], self.log_font, max(24.0, remain))
            # Re-trim if rounding made it 1-2 px too wide.
            while self.log_font.getlength(msg) > max(24.0, remain) and len(msg) > 1:
                msg = msg[:-2] + "…" if len(msg) > 2 else "…"
            if template == "{author} 在 {repo} 提交了「{subject}」":
                runs = [
                    (f"{ar['name']} ", author_rgb), ("在 ", theme.MUTED),
                    (rname, theme.PAPER_SOFT), (" 提交了", theme.MUTED),
                    ("「" + msg + "」", theme.PAPER),
                ]
            else:
                # Generic template: render as a single fitted line, with the
                # author colour on the leading token when the template starts
                # with {author}; this keeps the API useful for other languages.
                line = template.format(author=ar["name"], repo=rname, subject=msg, author_email=c.get("author_email", ""))
                line = theme.fit_text(line, self.log_font, LOG_MAX_W)
                runs = [(line, theme.PAPER)]
            offs = []
            x = 0.0
            for text, col in runs:
                offs.append(x)
                x += self.log_font.getlength(text)
            self.log_runs.append(runs)
            self.log_run_offsets.append(offs)
            self.log_author_w.append(offs[1])

        # Legend name fitting.
        self.legend_fonts = {}
        for a in self.authors:
            self.legend_fonts[a["id"]] = theme.fit_font_size(
                a["name"], LOGO_FONT, 16, 12, LEGEND_RIGHT - LEGEND_TEXT_X
            )

        # Sprites: normal dot, point-only dot by author and scaled variants on demand.
        self.dot_sprites = {a["id"]: make_dot_sprite(self.palette[a["id"]], DOT_R) for a in self.authors}
        self.vault_sprites = {a["id"]: make_dot_sprite(self.palette[a["id"]], VAULT_R) for a in self.authors}
        self.scaled_cache: dict[tuple[str, str, int], Image.Image] = {}
        self.bg = make_background()

        # Animation state
        self.intro_frames = int(round(self.cfg.intro * FPS))
        self.vis_lane = np.full(len(self.labelled), np.nan, dtype=np.float64)
        self.lane_assigned = np.full(len(self.labelled), -1, dtype=np.int32)
        self.tracks_order: list[TrackState] = []
        self.tracks_by_rid: dict[str, TrackState] = {}

        self.log_entries: list[LogEntry] = []
        self.log_N = 0
        self.log_scroll = 0.0
        self.log_ptr = 0
        self.log_tau = 0.095
        self.log_bottom = LOG_BASE
        self.log_rows = LOG_ROWS

        self.legend_items: list[dict[str, Any]] = []
        self.legend_by_aid: dict[str, dict[str, Any]] = {}
        self.legend_header_y = LEGEND_BOTTOM_CENTER - 40.0
        self.legend_active = 0.0

        self.date_str = self._date_string(self.timeline.tau[0])
        self.date_prev = self.date_str
        self.date_anim_t0 = -10.0
        self.date_anim_dur = 0.24
        self.date_animate = False
        self.last_date_target_v = -10.0
        self.current_v = 0.0
        self.current_frame = 0
        self.last_spawned = 0
        self.current_lab_info: list[tuple[int, float, int]] = []
        self.current_vault_info: dict[str, list[tuple[int, float]]] = {}
        self.lane_alpha = 1.0 - math.exp(-(1.0 / FPS) / 0.11)
        # Grow quickly so a newly inserted top track opens its row (and shows
        # its first dot on the playhead) within a few frames; collapse gently.
        self.slot_k_in = 1.0 - math.exp(-(1.0 / FPS) / 0.050)
        self.slot_k_out = 1.0 - math.exp(-(1.0 / FPS) / 0.095)
        self.opacity_k = 1.0 - math.exp(-(1.0 / FPS) / 0.10)
        self.reveal_k = 1.0 - math.exp(-(1.0 / FPS) / 0.12)
        self.log_y_k = 1.0 - math.exp(-(1.0 / FPS) / self.log_tau)
        self.legend_in_k = 1.0 - math.exp(-(1.0 / FPS) / 0.09)
        self.legend_out_k = 1.0 - math.exp(-(1.0 / FPS) / 0.055)
        self.legend_y_k = 1.0 - math.exp(-(1.0 / FPS) / 0.115)

    def _date_string(self, ts: float) -> str:
        return dt.datetime.fromtimestamp(ts + self.timezone_hours * 3600, dt.timezone.utc).strftime("%Y.%m.%d")

    def _invert_spawn(self, real_times: np.ndarray) -> np.ndarray:
        """First-crossing time (in video seconds) of each real timestamp."""
        tau = self.timeline.tau
        times = self.timeline.times
        last = self.timeline.last_active_frame
        idx = np.searchsorted(tau[: last + 1], real_times, side="left")
        out = np.empty(len(real_times), dtype=np.float64)
        for j, (t, k) in enumerate(zip(real_times, idx)):
            k = int(min(max(k, 1), last))
            if tau[k] <= tau[k - 1]:
                frac = 1.0
            else:
                frac = clamp((t - tau[k - 1]) / (tau[k] - tau[k - 1]))
            out[j] = times[k - 1] + frac / FPS
        return out

    def scaled_sprite(self, aid: str, kind: str, scale: float) -> Image.Image:
        q = int(round(clamp(scale, 0.12, 1.4) * 28.0))
        key = (aid, kind, q)
        spr = self.scaled_cache.get(key)
        if spr is None:
            base = self.vault_sprites[aid] if kind == "vault" else self.dot_sprites[aid]
            s = q / 28.0
            sz = max(2, int(round(base.width * s)))
            spr = base.resize((sz, sz), Image.Resampling.LANCZOS)
            self.scaled_cache[key] = spr
        return spr

    @staticmethod
    def faded_sprite(spr: Image.Image, alpha: float) -> Image.Image:
        if alpha >= 0.985:
            return spr
        spr = spr.copy()
        spr.putalpha(spr.getchannel("A").point(lambda val, aa=alpha: int(val * aa)))
        return spr

    # ------------------------------------------------------------------ state
    def step_state(self, n: int) -> None:
        v = float(self.timeline.times[n])
        tau = float(self.timeline.tau[n])
        pday = float(self.timeline.px_per_day[n])
        self.current_v = v
        self.current_frame = n

        # --- visible events ------------------------------------------------
        self.current_lab_info = []
        self.current_vault_info = {}
        active_tracks: set[str] = set()
        active_authors: set[str] = set()
        groups: dict[str, list[tuple[float, int]]] = defaultdict(list)
        if n >= self.intro_frames:
            wsec = (WINDOW + 24.0) / pday * 86400.0
            lo = bisect.bisect_left(self.lab_times, tau - wsec)
            hi = bisect.bisect_right(self.lab_times, tau + 1e-5)
            for i in range(lo, hi):
                if self.lab_spawn[i] > v + 1e-5:
                    continue
                x = PLAYHEAD_X - (tau - self.lab_times[i]) / 86400.0 * pday
                if x >= AXIS_LEFT + DOT_R:
                    self.current_lab_info.append((i, float(x), 0))
                    groups[self.labelled[i]["repo_id"]].append((float(x), i))
                    active_authors.add(self.labelled[i]["author_id"])
            # Layout safety valve: during a few extremely dense same-time
            # bursts the delayed average zoom can legitimately retain more
            # than 20 old visible points while protecting the previous one.
            # Never let the lane stack exceed the screen: keep the newest 20
            # arrivals.  Normal sections (and the accepted first-10s preview,
            # whose peak is 20) are completely unaffected.
            label_cap = self.max_visible_labels
            if label_cap is not None and label_cap > 0 and len(self.current_lab_info) > label_cap:
                self.current_lab_info = self.current_lab_info[-label_cap:]
                groups = defaultdict(list)
                active_authors = set()
                for i, x, _ in self.current_lab_info:
                    groups[self.labelled[i]["repo_id"]].append((x, i))
                    active_authors.add(self.labelled[i]["author_id"])
            for rid in self.vault_ids:
                rows = self.vault_by_rid[rid]
                times = self.vault_times_by_rid[rid]
                if not len(times):
                    continue
                vlo = bisect.bisect_left(times, tau - wsec)
                vhi = bisect.bisect_right(times, tau + 1e-5)
                hits: list[tuple[int, float]] = []
                for j in range(vlo, vhi):
                    if self.vault_spawn_by_rid[rid][j] > v + 1e-5:
                        continue
                    x = PLAYHEAD_X - (tau - times[j]) / 86400.0 * pday
                    if x >= AXIS_LEFT + VAULT_R:
                        hits.append((j, float(x)))
                        active_authors.add(rows[j]["author_id"])
                if hits:
                    self.current_vault_info[rid] = hits
                    active_tracks.add(rid)
            for rid in groups:
                active_tracks.add(rid)

        # --- greedy lane allocation + smoothed per-event lanes --------------
        target_lanes: dict[str, int] = {}
        assigned_now: dict[int, int] = {}
        for rid, items in groups.items():
            items.sort(key=lambda t: (t[0], t[1]))
            ends: list[float | None] = []
            for x, i in items:
                left_occ = x - DOT_R - 2.5
                right_occ = x + LABEL_OFFSET + float(self.label_width[i])
                preferred = int(self.lane_assigned[i])
                lane = -1
                # Keep an event in its existing lane whenever possible.  Only
                # a collision (after a zoom change) bumps the younger event to
                # another row.  This keeps the initial "next line" placement
                # stable as older points leave the window.
                if preferred >= 0 and (
                    preferred >= len(ends)
                    or ends[preferred] is None
                    or left_occ >= float(ends[preferred]) + LANE_GAP
                ):
                    lane = preferred
                else:
                    for li, end in enumerate(ends):
                        if end is None or left_occ >= end + LANE_GAP:
                            lane = li
                            break
                    if lane < 0:
                        lane = len(ends)
                while len(ends) <= lane:
                    ends.append(None)
                ends[lane] = right_occ
                self.lane_assigned[i] = lane
                assigned_now[i] = lane
                # Snap lane changes: a forced bump (when zooming out closes a
                # gap) must never make two messages overlap mid-transition.
                self.vis_lane[i] = float(lane)
            max_assigned = max(int(self.lane_assigned[i]) for _, i in items)
            target_lanes[rid] = max_assigned + 1
        for rid in self.current_vault_info:
            target_lanes[rid] = 1

        # --- track lifecycle (new tracks always enter at the very top) ------
        for rid in sorted(active_tracks):
            st = self.tracks_by_rid.get(rid)
            if st is not None and st.active:
                continue
            if st is not None:
                if st in self.tracks_order:
                    self.tracks_order.remove(st)
                self.tracks_by_rid.pop(rid, None)
            lanes = target_lanes.get(rid, 1)
            h = VAULT_TRACK_H if rid in self.vault_id_set else TRACK_MIN_H + LANE_STEP * (lanes - 1)
            st = TrackState(
                rid=rid,
                slot_h=0.0,
                target_slot=h + TRACK_GAP,
                opacity=0.0,
                reveal=0.0,
                lane_count=lanes,
                target_lanes=lanes,
                active=True,
                y_top=TRACKS_TOP,
            )
            self.tracks_order.insert(0, st)
            self.tracks_by_rid[rid] = st
        for st in list(self.tracks_order):
            if st.active and st.rid not in active_tracks:
                st.active = False
        for st in list(self.tracks_order):
            st.target_lanes = target_lanes.get(st.rid, st.lane_count) if st.active else st.lane_count
            if st.active:
                st.lane_count = st.target_lanes
                h = VAULT_TRACK_H if st.rid in self.vault_id_set else TRACK_MIN_H + LANE_STEP * (st.target_lanes - 1)
                st.target_slot = h + TRACK_GAP
            else:
                st.target_slot = 0.0
            st.slot_h += (st.target_slot - st.slot_h) * (self.slot_k_in if st.active else self.slot_k_out)
            st.opacity += ((1.0 if st.active else 0.0) - st.opacity) * self.opacity_k
            st.reveal += ((1.0 if st.active else 0.0) - st.reveal) * self.reveal_k
        # Assign y and sweep collapsed exit states.
        y = TRACKS_TOP
        for st in self.tracks_order:
            st.y_top = y
            y += st.slot_h
        self.tracks_order = [
            st for st in self.tracks_order
            if st.active or st.slot_h > 0.22 or st.opacity > 0.012
        ]
        self.tracks_by_rid = {st.rid: st for st in self.tracks_order}

        # store assigned lanes for this frame
        self.current_lab_info = [(i, x, assigned_now.get(i, 0)) for i, x, _ in self.current_lab_info]
        self.current_active_tracks = active_tracks

        # --- log queue -------------------------------------------------------
        new_entries: list[int] = []
        while self.log_ptr < len(self.labelled) and self.lab_spawn[self.log_ptr] <= v + 1e-6:
            new_entries.append(self.log_ptr)
            self.log_ptr += 1
        if new_entries:
            for idx in new_entries:
                self.log_entries.append(LogEntry(order=self.log_N, idx=idx, born=v))
                self.log_N += 1
        # A single smoothed scroll head keeps every row one continuous tape:
        # each new arrival nudges the head, all rows rise together, the oldest
        # fades above the top edge, and newer rows glide up from below.
        self.log_scroll += (self.log_N - self.log_scroll) * self.log_y_k
        for ent in self.log_entries:
            ent.y = self.log_bottom - (self.log_scroll - 1.0 - ent.order) * LOG_LINE_H
        self.log_entries = [ent for ent in self.log_entries if ent.y > LOG_TOP_BASE - 32.0]

        # --- legend items ----------------------------------------------------
        for it in self.legend_items:
            it["active"] = it["aid"] in active_authors
        new_legend_count = 0
        for aid in sorted(active_authors, key=lambda a: self.author_rank[a]):
            it = self.legend_by_aid.get(aid)
            if it is None:
                it = {
                    "aid": aid,
                    "active": True,
                    "presence": 0.0,
                    "y": LEGEND_BOTTOM_CENTER,
                    "target_y": LEGEND_BOTTOM_CENTER,
                    "new": True,
                }
                self.legend_items.append(it)
                self.legend_by_aid[aid] = it
                new_legend_count += 1
            else:
                it["active"] = True
        n_items = len(self.legend_items)
        n_active = sum(1 for it in self.legend_items if it["active"])
        # The block is a bottom-anchored queue ordered by when each colour first
        # appeared.  Exiting items keep occupying their slot until they have
        # faded, so newcomers can never overlap a moving row.
        for pos, it in enumerate(self.legend_items):
            target_y = LEGEND_BOTTOM_CENTER - (n_items - 1 - pos) * LEGEND_ROW_H
            it["target_y"] = target_y
            if it.get("new"):
                # A batch of m inserts moves every existing row up m slots;
                # starting new rows m slots below keeps the row spacing exact.
                it["y"] = target_y + max(1, new_legend_count) * LEGEND_ROW_H
                it["new"] = False
        for it in self.legend_items:
            if it["active"]:
                it["presence"] = float(it["presence"]) + (1.0 - float(it["presence"])) * self.legend_in_k
            else:
                it["presence"] = float(it["presence"]) + (0.0 - float(it["presence"])) * self.legend_out_k
            it["y"] = float(it["y"]) + (float(it["target_y"]) - float(it["y"])) * self.legend_y_k
        # Hard no-overlap projection: if fading/reactivating rows have different
        # lag, lift the upper row rather than ever letting two names collide.
        for i in range(len(self.legend_items) - 2, -1, -1):
            limit = float(self.legend_items[i + 1]["y"]) - LEGEND_ROW_H
            if float(self.legend_items[i]["y"]) > limit:
                self.legend_items[i]["y"] = limit
        # Drop only entries that have finished fading; their slots then close.
        kept = []
        for it in self.legend_items:
            if not it["active"] and float(it["presence"]) < 0.022:
                self.legend_by_aid.pop(it["aid"], None)
            else:
                kept.append(it)
        self.legend_items = kept
        # Header follows the top of the block.
        self.legend_active += ((1.0 if n_active else 0.0) - self.legend_active) * self.legend_in_k
        if self.legend_items:
            # Follow the *actual* top ink, not the settling target; otherwise
            # the header can briefly collide with a row that was lifted by the
            # anti-overlap projection.
            top_actual = min(float(it["y"]) for it in self.legend_items)
            header_target = top_actual - 31.0
            self.legend_header_y += (header_target - self.legend_header_y) * self.legend_y_k
            self.legend_header_y = min(self.legend_header_y, top_actual - 28.0)

        # --- date bank animation --------------------------------------------
        target_date = self._date_string(tau)
        if target_date != self.date_str:
            if v - self.last_date_target_v > 0.10:
                self.date_prev = self.date_str
                self.date_anim_t0 = v
                self.date_animate = True
            else:
                self.date_prev = target_date
                self.date_animate = False
            self.date_str = target_date
            self.last_date_target_v = v

        # spawned count for the overall progress bar
        if n < self.intro_frames:
            self.last_spawned = 0
        else:
            self.last_spawned = int(np.searchsorted(self.all_times, tau + 1e-5, "right"))

    # ------------------------------------------------------------------ draw
    def _choose_tick(self, pday: float) -> tuple[float, str]:
        px_sec = pday / 86400.0
        steps = [
            0.25, 0.5, 1, 2, 3, 5, 10, 15, 20, 30, 60, 120, 180, 300, 600, 900,
            1200, 1800, 3600, 7200, 10800, 21600, 43200, 86400, 2 * 86400, 3 * 86400,
            5 * 86400, 7 * 86400, 10 * 86400, 14 * 86400, 21 * 86400, 28 * 86400,
            45 * 86400, 60 * 86400, 90 * 86400, 120 * 86400, 180 * 86400, 365 * 86400,
        ]
        for step in steps:
            if step * px_sec >= 98.0:
                break
        else:
            step = steps[-1]
        if step < 60:
            fmt = "time_sec"
        elif step < 86400:
            fmt = "time_min"
        elif step < 28 * 86400:
            fmt = "day"
        else:
            fmt = "long"
        return step, fmt

    def _ticks(self, tau: float, pday: float) -> list[tuple[float, str]]:
        step, kind = self._choose_tick(pday)
        px_sec = pday / 86400.0
        res: list[tuple[float, str]] = []
        tzsec = self.timezone_hours * 3600.0
        local_now = tau + tzsec
        if step < 86400:
            kmin = int(math.ceil((tau - 86400 * (WINDOW / pday) - tzsec + 1e-6) / step))
            kmax = int(math.floor(local_now / step))
            for k in range(kmin, kmax + 1):
                tick_local = k * step
                tick_tau = tick_local - tzsec
                x = PLAYHEAD_X - (tau - tick_tau) * px_sec
                if x < AXIS_LEFT + 18 or x > PLAYHEAD_X + 1:
                    continue
                dt_local = dt.datetime.fromtimestamp(tick_local, dt.timezone.utc)
                if kind == "time_sec":
                    label = dt_local.strftime("%H:%M:%S")
                    if step < 1:
                        # Sub-second ticks must keep their fraction, otherwise
                        # several ticks in the same second would share a label.
                        digits = 1 if step >= 0.5 else 2
                        fraction = f"{dt_local.microsecond / 1_000_000:.{digits}f}"[1:]
                        label += fraction
                elif step == 60:
                    label = dt_local.strftime("%H:%M")
                elif kind == "time_min":
                    label = dt_local.strftime("%m.%d %H:%M") if step >= 1800 else dt_local.strftime("%H:%M")
                res.append((x, label))
        else:
            step_days = int(round(step / 86400))
            local_days_now = local_now / 86400.0
            dmin = int(math.ceil((tau - 86400 * (WINDOW / pday) + tzsec - 1e-6) / 86400.0))
            dmax = int(math.floor(local_days_now))
            # local day numbers relative to the epoch
            k = int(math.ceil(dmin / step_days))
            while k * step_days <= dmax:
                daynum = k * step_days
                tick_tau = daynum * 86400.0 - tzsec
                x = PLAYHEAD_X - (tau - tick_tau) * px_sec
                if AXIS_LEFT + 18 <= x <= PLAYHEAD_X + 1:
                    d_obj = dt.datetime.fromtimestamp(daynum * 86400, dt.timezone.utc)
                    if kind == "long":
                        label = d_obj.strftime("%Y.%m.%d")
                    else:
                        label = d_obj.strftime("%m.%d")
                    res.append((x, label))
                k += 1
        return res

    def _draw_ticks(self, draw: ImageDraw.ImageDraw, tau: float, pday: float) -> None:
        for x, label in self._ticks(tau, pday):
            alpha = smoothstep((x - AXIS_LEFT - 8) / 42.0) * smoothstep((PLAYHEAD_X - x + 2) / 24.0)
            if alpha <= 0.01:
                continue
            draw.line([(x, self.cfg.tick_top + 4), (x, self.cfg.tick_bottom)], fill=(125, 154, 185, int(24 * alpha)), width=1)
            # small cap tick at the top of each ruler
            draw.line([(x, self.cfg.tick_top + 4), (x, self.cfg.tick_top + 11)], fill=(169, 194, 218, int(105 * alpha)), width=1)
            draw.text((x, 142), label, font=self.small_mono, fill=(157, 179, 202, int(178 * alpha)), anchor="ma")

    def _draw_playhead(self, draw: ImageDraw.ImageDraw, tau: float) -> None:
        x = PLAYHEAD_X
        top = self.cfg.tick_top - 3
        bottom = self.cfg.tick_bottom + 3
        # layered glow, then a bright core line
        draw.line([(x, top), (x, bottom)], fill=(255, 216, 147, 10), width=18)
        draw.line([(x, top), (x, bottom)], fill=(255, 216, 147, 20), width=8)
        draw.line([(x, top), (x, bottom)], fill=(255, 226, 174, 36), width=4)
        draw.line([(x, top + 1), (x, bottom - 1)], fill=(255, 231, 187, 230), width=2)
        # diamond pin at the top and a soft foot tick
        cy = self.cfg.tick_top + 1
        r = 5.0
        draw.polygon([(x, cy - r - 1), (x + r, cy + 1), (x, cy + r + 3), (x - r, cy + 1)], fill=(255, 224, 172, 255))
        draw.ellipse((x - 2, cy + 1 - 2, x + 2, cy + 1 + 2), fill=(13, 22, 38, 255))
        # tiny side ticks at the foot make the line read as a measuring rule.
        draw.line([(x - 6, bottom), (x + 6, bottom)], fill=(255, 226, 174, 180), width=1)

    def _draw_tracks_base(self, draw: ImageDraw.ImageDraw) -> None:
        for st in self.tracks_order:
            if st.opacity <= 0.004 or st.slot_h <= 0.1:
                continue
            rv = clamp(st.reveal)
            x_end = PLAYHEAD_X + 1
            x_start = AXIS_LEFT
            # Rail line grows from the playhead leftward on insertion.
            if rv < 0.999:
                x_start = PLAYHEAD_X - (PLAYHEAD_X - AXIS_LEFT) * ease_out_cubic(rv)
            base_offset = VAULT_Y_OFFSET if st.rid in self.vault_id_set else LANE0_OFFSET
            for lane in range(max(1, st.lane_count)):
                op = self._state_alpha(st, lane)
                if op <= 0.004:
                    continue
                y = st.y_top + base_offset + lane * LANE_STEP
                if y > self.cfg.tick_bottom + 2:
                    continue
                a = int((50 if lane == 0 else 25) * op)
                if st.rid in self.vault_id_set:
                    # Vault rail is a slim dotted baseline; points carry the colour.
                    a = int(42 * op)
                draw.line([(x_start, y), (x_end, y)], fill=(131, 160, 188, a), width=1)

    def _draw_track_names(self, draw: ImageDraw.ImageDraw) -> None:
        for st in self.tracks_order:
            op = self._state_alpha(st, 0)
            if op <= 0.004 or st.slot_h <= 0.1:
                continue
            rv = clamp(st.reveal)
            name = self.repo_by_id[st.rid]["name"]
            y = st.y_top + (VAULT_Y_OFFSET if st.rid in self.vault_id_set else LANE0_OFFSET)
            x = AXIS_LEFT - 22 - (1.0 - rv) * 8.0
            is_vault = st.rid in self.vault_id_set
            colour = (217, 229, 242, int((236 if is_vault else 216) * op))
            draw.text((x, y - 0.5), name, font=self.repo_fonts[st.rid], fill=colour, anchor="rm")

    def _state_alpha(self, st: TrackState, lane: int = 0) -> float:
        """Fade lane k in only once the growing slot has room for its row.

        Label ink occupies about 24 px vertically; a lane is admitted 24 px
        below the previous row's footprint and fully opaque 12 px later.
        The vault lane uses a slightly earlier ramp because its whole track is
        only 24 px tall.
        """
        if st.rid in self.vault_id_set:
            start = 20.0 + LANE_STEP * lane
        else:
            start = 24.0 + LANE_STEP * lane
        return clamp(st.opacity) * smoothstep(clamp((st.slot_h - start) / 12.0))

    def _label_alpha(self, x: float, age: float) -> float:
        a = ease_out_cubic(clamp(age / 0.16))
        # gentle fade as the point approaches the left edge of the window
        edge = clamp((x - (AXIS_LEFT + DOT_R)) / 38.0)
        a *= smoothstep(edge)
        return a

    def _draw_event_labels(self, draw: ImageDraw.ImageDraw) -> None:
        v = self.current_v
        for i, x, lane in self.current_lab_info:
            st = self.tracks_by_rid.get(self.labelled[i]["repo_id"])
            if st is None:
                continue
            state_alpha = self._state_alpha(st, int(round(float(self.vis_lane[i]))))
            if state_alpha <= 0.004:
                continue
            age = v - float(self.lab_spawn[i])
            alpha = self._label_alpha(x, age) * state_alpha
            if alpha <= 0.015:
                continue
            # fade is done with colour alpha; dark stroke keeps text legible over ticks/rails
            run_ease = ease_out_cubic(clamp(age / 0.18))
            lx = x + LABEL_OFFSET + (1.0 - run_ease) * 6.0
            ly = st.y_top + LANE0_OFFSET + float(self.vis_lane[i]) * LANE_STEP
            draw.text(
                (lx, ly - 0.5),
                self.label_text[i],
                font=self.label_font,
                fill=(222, 232, 244, int(232 * alpha)),
                anchor="lm",
                stroke_width=3,
                stroke_fill=(11, 18, 32, int(235 * alpha)),
            )

    def _draw_event_dots(self, draw: ImageDraw.ImageDraw, frame: Image.Image) -> None:
        v = self.current_v
        # Vault dots first (behind the richer labelled points).
        for rid, hits in self.current_vault_info.items():
            st_v = self.tracks_by_rid.get(rid)
            if st_v is None or self._state_alpha(st_v, 0) <= 0.004:
                continue
            sa_v = self._state_alpha(st_v, 0)
            y_v = st_v.y_top + VAULT_Y_OFFSET
            rows = self.vault_by_rid[rid]
            spawns = self.vault_spawn_by_rid[rid]
            for j, x in hits:
                age = v - float(spawns[j])
                spr = self.scaled_sprite(rows[j]["author_id"], "vault", 1.0)
                if 0.0 <= age < 0.24:
                    p = age / 0.24
                    sc = 0.35 + 0.80 * ease_out_back(p, 1.2)
                    if sc < 1.28:
                        spr = self.scaled_sprite(rows[j]["author_id"], "vault", sc)
                spr = self.faded_sprite(spr, sa_v)
                frame.paste(spr, (int(round(x - spr.width / 2.0)), int(round(y_v - spr.height / 2.0))), spr)
        for i, x, lane in self.current_lab_info:
            c = self.labelled[i]
            st = self.tracks_by_rid.get(c["repo_id"])
            if st is None:
                continue
            sa = self._state_alpha(st, int(round(float(self.vis_lane[i]))))
            if sa <= 0.004:
                continue
            age = v - float(self.lab_spawn[i])
            if age < -0.001:
                continue
            y = st.y_top + LANE0_OFFSET + float(self.vis_lane[i]) * LANE_STEP
            aid = c["author_id"]
            spr = self.dot_sprites[aid]
            if age < 0.30:
                p = clamp(age / 0.30)
                if p < 1.0:
                    # quick pop, small elastic overshoot, then rest at normal size
                    sc = 0.22 + 0.78 * ease_out_back(p, 1.7)
                    sc = clamp(sc, 0.12, 1.28)
                    spr = self.scaled_sprite(aid, "normal", sc)
            spr = self.faded_sprite(spr, sa)
            frame.paste(spr, (int(round(x - spr.width / 2.0)), int(round(y - spr.height / 2.0))), spr)

    def _draw_legend(self, draw: ImageDraw.ImageDraw, frame: Image.Image) -> None:
        alpha_block = clamp(self.legend_active)
        if alpha_block <= 0.01:
            return
        # Header
        hy = self.legend_header_y
        hcol = (124, 146, 169, int(210 * alpha_block))
        draw.text((LEGEND_LEFT, hy), self.legend_title, font=self.legend_header_font, fill=hcol, anchor="lm")
        # thin accent line to the right of header
        hw = self.legend_header_font.getlength(self.legend_title)
        draw.line([(LEGEND_LEFT + hw + 10, hy), (LEGEND_RIGHT, hy)], fill=(77, 98, 121, int(125 * alpha_block)), width=1)
        for st in self.legend_items:
            aid = st["aid"]
            pr = clamp(st["presence"])
            if pr <= 0.01:
                continue
            y = float(st["y"])
            a = pr
            rgb = self.palette[aid]
            spr = self.scaled_sprite(aid, "normal", 0.82)
            # fading RGBA sprite for exiting entries
            spr = self.faded_sprite(spr, a)
            frame.paste(spr, (int(round(LEGEND_LEFT + 6 - spr.width / 2.0)), int(round(y - spr.height / 2.0))), spr)
            name = self.author_by_id[aid]["name"]
            draw.text((LEGEND_TEXT_X, y - 0.5), name, font=self.legend_fonts[aid], fill=(222, 232, 243, int(238 * a)), anchor="lm")

    def _draw_logs(self, draw: ImageDraw.ImageDraw) -> None:
        v = self.current_v
        for ent in self.log_entries:
            if ent.y > 1073 or ent.y < LOG_TOP_BASE - 24:
                continue
            age_alpha = ease_out_cubic(clamp((v - ent.born) / 0.14))
            top_alpha = clamp((ent.y - (LOG_TOP_BASE - 19.0)) / 19.0)
            alpha = age_alpha * clamp(top_alpha)
            if alpha <= 0.012:
                continue
            runs = self.log_runs[ent.idx]
            offs = self.log_run_offsets[ent.idx]
            x0 = LOG_X
            y0 = ent.y
            # translucent ink halo behind text only (no rectangle / no panel)
            for (text, col), off in zip(runs, offs):
                draw.text(
                    (x0 + off + 1.0, y0 + 1.0),
                    text,
                    font=self.log_font,
                    fill=(5, 10, 18, int(215 * alpha)),
                    anchor="ls",
                    stroke_width=2,
                    stroke_fill=(5, 10, 18, int(180 * alpha)),
                )
            for (text, col), off in zip(runs, offs):
                draw.text((x0 + off, y0), text, font=self.log_font, fill=(*col, int(245 * alpha)), anchor="ls")

    def _draw_header(self, draw: ImageDraw.ImageDraw, frame: Image.Image) -> None:
        v = self.current_v
        # title
        draw.rounded_rectangle((64, 37, 69, 101), radius=2, fill=(*theme.ACCENT_CORAL, 255))
        draw.text((TITLE_X, TITLE_TOP), self.title, font=self.title_font, fill=(244, 248, 252, 255), anchor="lt")
        draw.text(
            (TITLE_X + 1, 89),
            self.subtitle,
            font=self.subtitle_font,
            fill=(128, 151, 175, 235),
            anchor="lt",
        )
        # overall progress block (decorative + informational)
        bx0, bx1 = 640, 1240
        by = 68.0
        draw.text((bx0, 34), "OVERALL PROGRESS", font=self.small_mono14, fill=(116, 139, 163, 220), anchor="lt")
        count_txt = f"{self.last_spawned:,} / {self.n_commits:,} COMMITS"
        draw.text((bx1, 34), count_txt, font=self.small_mono14, fill=(184, 203, 222, 230), anchor="rt")
        draw.rounded_rectangle((bx0, int(by), bx1, int(by) + 3), radius=1, fill=(38, 59, 82, 255))
        prog = self.last_spawned / max(1, self.n_commits)
        fw = max(0.0, (bx1 - bx0) * prog)
        if fw > 1.5:
            draw.rounded_rectangle((bx0, int(by), int(bx0 + fw), int(by) + 3), radius=1, fill=(*theme.ACCENT_CYAN, 255))
            # leading glint
            draw.ellipse((bx0 + fw - 4, by - 2, bx0 + fw + 4, by + 6), fill=(216, 245, 255, 255))
        month_names = ["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"]
        start_dt = dt.datetime.fromtimestamp(self.timeline.t_first, self.timezone)
        end_dt = dt.datetime.fromtimestamp(self.timeline.t_last, self.timezone)
        draw.text((bx0, 78), f"{month_names[start_dt.month - 1]} {start_dt.year}", font=self.small_mono, fill=(88, 112, 137, 220), anchor="lt")
        draw.text((bx1, 78), f"{month_names[end_dt.month - 1]} {end_dt.year}", font=self.small_mono, fill=(88, 112, 137, 220), anchor="rt")

        # current playhead date, right aligned
        draw.text((DATE_RIGHT, 23), "PLAYHEAD DATE", font=self.small_mono14, fill=(141, 166, 191, 235), anchor="rt")
        # small warm dot before the label
        lab_w = self.small_mono14.getlength("PLAYHEAD DATE")
        draw.ellipse((DATE_RIGHT - lab_w - 14, 29, DATE_RIGHT - lab_w - 7, 36), fill=(*theme.ACCENT_WARM, 245))
        animating = self.date_animate and (v - self.date_anim_t0) < self.date_anim_dur
        if animating:
            p = clamp((v - self.date_anim_t0) / self.date_anim_dur)
            off = 58.0
            # Roll inside a clipped date window so ascending/descending digits
            # never touch the small label above or the pace caption below.
            rx0, ry0 = 1430, 40
            rw, rh = DATE_RIGHT - rx0 + 8, 63
            region = frame.crop((rx0, ry0, rx0 + rw, ry0 + rh))
            rd = ImageDraw.Draw(region, "RGBA")
            rdx, rty = DATE_RIGHT - rx0, DATE_TOP - ry0
            if p < 0.46:
                # Phase 1: old date rolls up and disappears through the mask.
                q = p / 0.46
                e = q * q
                rd.text((rdx, rty - off * e), self.date_prev, font=self.date_font, fill=(243, 247, 252, int(255 * (1.0 - 0.25 * q * q))), anchor="rt")
            else:
                # Phase 2: new date rolls in from below. Only one value is
                # ever on screen, so digits can never double-expose.
                q = (p - 0.46) / 0.54
                e = ease_out_cubic(q)
                rd.text((rdx, rty + off * (1.0 - e)), self.date_str, font=self.date_font, fill=(243, 247, 252, int(255 * min(1.0, 0.35 + q * 1.6))), anchor="rt")
            frame.paste(region, (rx0, ry0))
        else:
            draw.text((DATE_RIGHT, DATE_TOP), self.date_str, font=self.date_font, fill=(243, 247, 252, 255), anchor="rt")

        # live pace under date (never dominates the date itself)
        if v < self.cfg.intro + 0.05:
            pace = "PLAYBACK READY"
        elif v >= self.timeline.active_end_video - 1e-3:
            pace = "HOLD  /  END OF HISTORY"
        else:
            spd = float(self.timeline.speed_days_per_second[max(0, self.current_frame)])
            if spd >= 100:
                pace = f"PACE  {spd:,.0f} DAYS / SEC"
            elif spd >= 1:
                pace = f"PACE  {spd:,.2f} DAYS / SEC"
            else:
                pace = f"PACE  {spd:.3f} DAYS / SEC"
        draw.text((DATE_RIGHT, 103), pace, font=self.speed_font, fill=(120, 145, 170, 225), anchor="rt")
        # header rule
        draw.line([(64, 128), (1856, 128)], fill=(45, 64, 85, 255), width=1)
        draw.line([(64, 128), (148, 128)], fill=(*theme.ACCENT_WARM, 240), width=2)

    def draw_frame(self, n: int) -> Image.Image:
        """State for frame n must already have been advanced via step_state(n)."""
        frame = self.bg.copy()
        draw = ImageDraw.Draw(frame, "RGBA")
        v = float(self.timeline.times[n])
        tau = float(self.timeline.tau[n])
        pday = float(self.timeline.px_per_day[n])
        self._draw_ticks(draw, tau, pday)
        self._draw_tracks_base(draw)
        self._draw_playhead(draw, tau)
        self._draw_track_names(draw)
        self._draw_event_labels(draw)
        self._draw_event_dots(draw, frame)
        self._draw_logs(draw)
        self._draw_legend(draw, frame)
        self._draw_header(draw, frame)

        # opening/final soft dip to ink (never a hard cut)
        if v < 0.55:
            a = (1.0 - smoothstep(v / 0.55)) * 70.0
            draw.rectangle((0, 0, W, H), fill=(*theme.INK_DEEP, int(a)))
        end_v = self.cfg.duration
        if v > end_v - 0.5:
            p = smoothstep(clamp((v - (end_v - 0.5)) / 0.5))
            draw.rectangle((0, 0, W, H), fill=(*theme.INK_DEEP, int(255 * p)))
        return frame

    def render_stills(self, video_times: list[float], out_dir: Path) -> list[Path]:
        out_dir.mkdir(parents=True, exist_ok=True)
        wanted: dict[int, list[float]] = defaultdict(list)
        for t in video_times:
            n = min(self.n_frames - 1, max(0, int(round(t * FPS))))
            wanted[n].append(t)
        max_n = max(wanted)
        paths: list[Path] = []
        for n in range(max_n + 1):
            self.step_state(n)
            if n in wanted:
                img = self.draw_frame(n)
                for t in wanted[n]:
                    path = out_dir / f"still-{t:07.2f}s.png"
                    img.save(path)
                    paths.append(path)
                    print(f"still {t:7.2f}s -> {path}", flush=True)
        return paths

    def render_video(self, output: Path, start_frame: int = 0, end_frame: int | None = None) -> None:
        """Render frames [start_frame, end_frame) to an H.264 MP4.

        Effects are stateful, so a mid-film clip is produced by simulating
        frames 0..start_frame-1 first (not by seeking).  This is slower than
        a seek, but gives a frame-exact preview at any offset.
        """
        ffmpeg = shutil.which("ffmpeg")
        if ffmpeg is None:
            raise SystemExit("ffmpeg not found on PATH")
        output.parent.mkdir(parents=True, exist_ok=True)
        if start_frame < 0:
            raise ValueError("start_frame cannot be negative")
        limit = self.n_frames if end_frame is None else min(self.n_frames, end_frame)
        limit = max(int(start_frame), int(limit))
        for n in range(start_frame):
            self.step_state(n)
        self.step_state(start_frame)
        first = self.draw_frame(start_frame)
        cmd = [
            ffmpeg, "-y", "-hide_banner", "-loglevel", "error", "-nostats",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
            "-an",
            "-vf", "scale=in_range=pc:out_range=tv:out_color_matrix=bt709:flags=lanczos+accurate_rnd+full_chroma_int,format=yuv420p",
            "-c:v", "libx264", "-preset", "slow", "-crf", "16", "-tune", "animation",
            "-profile:v", "high", "-level", "4.2", "-g", "120", "-keyint_min", "60", "-sc_threshold", "0",
            "-bsf:v", "h264_metadata=colour_primaries=1:transfer_characteristics=1:matrix_coefficients=1",
            "-color_range", "tv", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
            "-movflags", "+faststart", "-metadata", f"title={self.title}",
            str(output),
        ]
        started = time.perf_counter()
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        assert proc.stdin is not None
        try:
            proc.stdin.write(first.tobytes())
            if limit - start_frame > 1:
                print(
                    f"frame {start_frame + 1:5d}/{limit}  {start_frame / FPS:6.1f}s video  ",
                    end="", flush=True,
                )
            for n in range(start_frame + 1, limit):
                self.step_state(n)
                frame = self.draw_frame(n)
                proc.stdin.write(frame.tobytes())
                if n % 120 == 0 or n == limit - 1:
                    elapsed = time.perf_counter() - started
                    done = n - start_frame + 1
                    rate = done / max(elapsed, 1e-6)
                    eta = (limit - n - 1) / max(rate, 1e-6)
                    print(
                        f"\rframe {n + 1:5d}/{limit}  {n / FPS:6.1f}s video  "
                        f"{rate:5.1f} fps  ETA {eta / 60:5.1f} min",
                        end="", flush=True,
                    )
            proc.stdin.close()
        except BrokenPipeError:
            pass
        finally:
            stderr = proc.stderr.read().decode("utf-8", "replace") if proc.stderr else ""
            rc = proc.wait()
        print()
        if rc != 0:
            raise SystemExit(f"ffmpeg failed ({rc}):\n{stderr}")
        print(f"Wrote {output} ({output.stat().st_size / 1e6:.2f} MB) in {(time.perf_counter() - started) / 60:.2f} min")

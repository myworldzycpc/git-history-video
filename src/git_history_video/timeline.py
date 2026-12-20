"""Playback-time warp and adaptive zoom model for the Git history film.

Two independent mechanisms keep the moving timeline readable:

1. Event-budget warp.  Each distinct commit timestamp gets a small slice of
   screen time.  Extra time is added for long real-time gaps and for rapid
   bursts, then a monotone cubic curve smooths velocity through every slice.
   Vault-only commits are deliberately absent from this calculation.

2. Adaptive zoom with two selectable models (`TimelineConfig.zoom_model`):

   "delayed" (default) - causal average density.  Lookahead is deliberately
   removed.  The target window is
       K * mean(recent N inter-arrival gaps)
   using only commits that have already arrived.  Individual gaps are
   winsorised at a short cap so one multi-day pause does not poison the
   average when a new dense run starts.  The window therefore starts
   tightening only after several closely spaced arrivals have been observed,
   not before the burst reaches the playhead.  Both zoom-in and zoom-out are
   eased (causal exponential filters).  A visibility guard keeps the previous
   commit inside the viewport while the next one arrives during a dense run
   (gaps up to 18h):
       window_days >= margin * max(time_since_latest, latest_gap).
   The guard is capped at margin * visibility_horizon_days so multi-day
   pauses do not suddenly reopen the whole old cluster.

   "predictive" - the original look-ahead quantile model.  The smaller of
   the past-K and future-K spans sets the target (so it zooms in before a
   burst arrives), with a density gamma boost and an optional local
   +/- band count that catches same-afternoon micro-bursts.  Zoom-in is
   immediate and zoom-out is eased.

   Both models use the shared [min_window_days, max_window_days] bounds.
"""

from __future__ import annotations

import json
import math
from collections import defaultdict
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any

import numpy as np


@dataclass(frozen=True)
class TimelineConfig:
    zoom_model: str = "delayed"  # "delayed" | "predictive"
    width: int = 1920
    height: int = 1080
    fps: int = 60
    duration: float = 360.0
    intro: float = 2.0
    tail: float = 2.4

    axis_left: int = 352
    playhead_x: int = 1408
    window_px: int = 1056

    # Event-budget warp (seconds of video time per arrival slice, unless noted)
    event_base: float = 0.03
    gap_extra: float = 0.20
    gap_scale_days: float = 1.0
    burst_extra: float = 0.08
    burst_scale_seconds: float = 43.0

    # Shared adaptive-zoom target/bounds
    visible_events_target: int = 16
    past_ahead_events: int = 16
    min_window_days: float = 0.00006  # ~5.18 seconds
    max_window_days: float = 5.0      # delayed default; predictive users often pass 30

    # Delayed causal average-density model
    zoom_in_tau_seconds: float = 0.15  # gradual zoom-in after the average turns dense
    zoom_out_tau_seconds: float = 0.80
    moving_average_gaps: int = 4       # average the last N past inter-arrival gaps
    gap_winsor_days: float = 1.0 / 24.0  # cap any single gap contribution at 1h
    previous_visible_margin: float = 1.25
    previous_visibility_horizon_days: float = 0.75  # keep previous visible for gaps up to 18h

    # Predictive look-ahead quantile model (the earlier algorithm)
    predictive_density_gamma: float = 1.15
    predictive_zoom_in_sigma_seconds: float = 0.08
    predictive_zoom_out_tau_seconds: float = 0.65
    predictive_local_band_days: float = 1.0 / 24.0
    predictive_local_count_lo: float = 6.0
    predictive_local_count_hi: float = 10.0

    # Rendering layout, shared with renderer
    tracks_top: int = 178
    tracks_bottom: int = 956
    tick_top: int = 169
    tick_bottom: int = 1003


def pchip_slopes(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Shape-preserving slopes (Fritsch-Carlson / PCHIP) for strictly increasing x."""
    h = np.diff(x)
    delta = np.diff(y) / h
    n = len(x)
    if n == 2:
        return np.array([delta[0], delta[0]], dtype=np.float64)
    m = np.zeros(n, dtype=np.float64)
    for i in range(1, n - 1):
        if delta[i - 1] > 0 and delta[i] > 0:
            w1 = 2.0 * h[i] + h[i - 1]
            w2 = h[i] + 2.0 * h[i - 1]
            m[i] = (w1 + w2) / (w1 / delta[i - 1] + w2 / delta[i])

    def endpoint(h0: float, h1: float, d0: float, d1: float) -> float:
        d = ((2.0 * h0 + h1) * d0 - h0 * d1) / (h0 + h1)
        if np.sign(d) != np.sign(d0):
            d = 0.0
        elif np.sign(d0) != np.sign(d1) and abs(d) > 3.0 * abs(d0):
            d = 3.0 * d0
        return float(max(d, 0.0))

    m[0] = endpoint(h[0], h[1], delta[0], delta[1])
    m[-1] = endpoint(h[-1], h[-2], delta[-1], delta[-2])
    return m


def pchip_eval(x: np.ndarray, y: np.ndarray, xq: np.ndarray, slopes: np.ndarray | None = None) -> np.ndarray:
    """Evaluate a monotone cubic Hermite interpolant; flat outside the anchors."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    xq = np.asarray(xq, dtype=np.float64)
    h = np.diff(x)
    m = pchip_slopes(x, y) if slopes is None else slopes
    out = np.full(xq.shape, y[0], dtype=np.float64)
    idx = np.searchsorted(x, xq, side="right") - 1
    inside = (idx >= 0) & (idx < len(x) - 1)
    ii = idx[inside]
    s = (xq[inside] - x[ii]) / h[ii]
    h00 = 2.0 * s**3 - 3.0 * s**2 + 1.0
    h10 = s**3 - 2.0 * s**2 + s
    h01 = -2.0 * s**3 + 3.0 * s**2
    h11 = s**3 - s**2
    out[inside] = h00 * y[ii] + h10 * h[ii] * m[ii] + h01 * y[ii + 1] + h11 * h[ii] * m[ii + 1]
    out[xq >= x[-1]] = y[-1]
    out[xq <= x[0]] = y[0]
    return np.clip(out, y[0], y[-1])


def gaussian_smooth_edge(values: np.ndarray, sigma_frames: float) -> np.ndarray:
    sigma_frames = max(sigma_frames, 1e-6)
    radius = math.ceil(4.0 * sigma_frames)
    xx = np.arange(-radius, radius + 1, dtype=np.float64)
    kernel = np.exp(-0.5 * (xx / sigma_frames) ** 2)
    kernel /= kernel.sum()
    return np.convolve(np.pad(values, radius, mode="edge"), kernel, mode="valid")


class TimelineModel:
    def __init__(self, dataset: dict[str, Any], cfg: TimelineConfig | None = None):
        self.dataset = dataset
        self.cfg = cfg or TimelineConfig()
        if self.cfg.zoom_model not in ("delayed", "predictive"):
            raise ValueError("zoom_model must be 'delayed' or 'predictive'")
        self.n_frames = int(round(self.cfg.duration * self.cfg.fps))
        self.times = np.arange(self.n_frames, dtype=np.float64) / self.cfg.fps
        self.tau = np.zeros(self.n_frames, dtype=np.float64)
        self.window_days = np.zeros(self.n_frames, dtype=np.float64)
        self.px_per_day = np.zeros(self.n_frames, dtype=np.float64)
        self.speed_days_per_second = np.zeros(self.n_frames, dtype=np.float64)
        self.last_active_frame = self.n_frames - 1
        self.build()
        if self.cfg.zoom_model == "predictive":
            self._build_predictive_zoom()

    def build(self) -> None:
        cfg = self.cfg
        vault_ids = {r["id"] for r in self.dataset["repos"] if r.get("points_only")}
        labelled = sorted(
            [c for c in self.dataset["commits"] if c["repo_id"] not in vault_ids],
            key=lambda c: (c["committer_time"], c["hash"]),
        )
        self.labelled = labelled
        t_arr = np.array([c["committer_time"] for c in labelled], dtype=np.float64)
        self.labelled_times = t_arr
        uniq, inverse = np.unique(t_arr, return_inverse=True)
        self.labelled_unique_times = uniq
        # Point-only rails normally lie inside the labelled commits' time
        # range and add zero anchors here (so they cannot influence pacing).
        # If a points-only repository extends *outside* that range, we must
        # still show its dots: add anchors only for those outside timestamps.
        # This is the only case where point-only data affects axis time.
        all_times = np.array([c["committer_time"] for c in self.dataset["commits"]], dtype=np.float64)
        outer = np.unique(all_times[(all_times < uniq[0]) | (all_times > uniq[-1])])
        anchor_real = np.unique(np.concatenate([outer, uniq]))
        self.unique_times = anchor_real
        self.group_index = np.searchsorted(anchor_real, t_arr).astype(np.int32)
        self.t_first, self.t_last = float(anchor_real[0]), float(anchor_real[-1])

        gaps = np.diff(anchor_real)
        gaps_sec = gaps  # epoch seconds
        du = (
            cfg.event_base
            + cfg.gap_extra * (1.0 - np.exp(-gaps_sec / (cfg.gap_scale_days * 86400.0)))
            + cfg.burst_extra
            * np.exp(-gaps_sec / cfg.burst_scale_seconds)
        )
        anchor_video_unscaled = np.concatenate([[0.0], np.cumsum(du)])
        target_span = cfg.duration - cfg.intro - cfg.tail
        self.warp_scale = target_span / float(anchor_video_unscaled[-1])
        self.anchor_video = anchor_video_unscaled * self.warp_scale
        self.anchor_real = anchor_real
        self.slopes = pchip_slopes(self.anchor_video, self.anchor_real)
        self.active_end_video = cfg.intro + float(self.anchor_video[-1])
        self.last_active_frame = min(
            self.n_frames - 1, int(math.floor(self.active_end_video * cfg.fps + 1e-9))
        )

        # Real time shown at the playhead.
        core_v = self.times - cfg.intro
        core = np.clip(core_v, 0.0, float(self.anchor_video[-1]))
        tau = pchip_eval(self.anchor_video, self.anchor_real, core, self.slopes)
        tau[core_v <= 0.0] = self.t_first
        tau[core_v >= float(self.anchor_video[-1])] = self.t_last
        self.tau = tau
        self.core_v = core_v

        # Delayed causal average-density zoom.  Uses ONLY already-arrived
        # commits: no future quantile, no look-ahead kernel.  Raw target is
        # K times the mean of the last N inter-arrival gaps.  A single huge
        # pause is winsorised to gap_winsor_days so it cannot make the view
        # explode when a new dense run begins; it still delays the average
        # until several new gaps have accumulated.
        n_seen = np.searchsorted(t_arr, self.tau, "right")
        latest_index = np.maximum(n_seen - 1, 0)
        t_latest = t_arr[latest_index]
        K = cfg.past_ahead_events
        N = cfg.moving_average_gaps
        maxw, minw = cfg.max_window_days, cfg.min_window_days
        gaps = np.diff(t_arr)
        winsor = np.minimum(gaps, cfg.gap_winsor_days * 86400.0)
        cs = np.concatenate([[0.0], np.cumsum(winsor)])  # cs[j] = sum(winsor[0:j])
        raw_target = np.full(self.n_frames, maxw, dtype=np.float64)
        enough = n_seen > N
        s = n_seen[enough]
        # last N gaps before the latest arrived commit: gaps[s-1-N : s-1]
        avg_gap_sec = (cs[s - 1] - cs[s - 1 - N]) / float(N)
        raw_target[enough] = K * avg_gap_sec / 86400.0
        # Safety cap: never show more than K labelled arrivals at once.  The
        # causal span of the last K arrived commits is itself a past-only
        # average-density measure; taking min() can only tighten the view.
        # It has teeth during long dense runs (e.g. 2023-08-02 / 2026-05-23)
        # after the moving average has already warmed up.
        past_k_span = np.full(self.n_frames, maxw, dtype=np.float64)
        enough_k = n_seen >= K
        past_k_span[enough_k] = (
            self.tau[enough_k] - t_arr[n_seen[enough_k] - K]
        ) / 86400.0
        raw_target = np.minimum(raw_target, past_k_span)
        raw_target = np.clip(raw_target, minw, maxw)
        self.moving_average_gap_days = np.where(
            enough,
            (cs[np.maximum(n_seen - 1, 0)] - cs[np.maximum(n_seen - 1 - N, 0)]) / float(N) / 86400.0,
            maxw / K,
        )
        # Ignore time after the last commit anchor when computing zoom targets:
        # that is a deliberate hold, not a sudden quiet stretch to zoom out on.
        raw_target[self.last_active_frame + 1 :] = raw_target[self.last_active_frame]
        # Before the start of playback, keep the initial target constant.
        raw_target[: int(round(cfg.intro * cfg.fps))] = raw_target[
            int(round(cfg.intro * cfg.fps))
        ]
        dt = 1.0 / cfg.fps
        alpha_in = 1.0 - math.exp(-dt / cfg.zoom_in_tau_seconds)
        alpha_out = 1.0 - math.exp(-dt / cfg.zoom_out_tau_seconds)
        # Visibility guard: keep the previous point inside the viewport while
        # the next commit arrives during a dense run.  While waiting, the
        # window must cover the elapsed time AND the most recent gap; both are
        # capped to the visibility horizon so multi-day pauses do not reopen
        # a huge old cluster.  Longer gaps may scroll the old point away.
        elapsed = np.maximum(self.tau - t_latest, 0.0) / 86400.0
        previous_arrival = t_arr[np.maximum(latest_index - 1, 0)]
        last_gap_days = (t_latest - previous_arrival) / 86400.0
        hold_days = np.minimum(
            np.maximum(elapsed, last_gap_days), cfg.previous_visibility_horizon_days
        )
        visibility_floor = np.minimum(maxw, cfg.previous_visible_margin * hold_days)
        win = np.empty(self.n_frames, dtype=np.float64)
        state = float(raw_target[0])
        for i in range(self.n_frames):
            target = float(raw_target[i])
            if target < state:
                state += (target - state) * alpha_in
            else:
                state += (target - state) * alpha_out
            if state < visibility_floor[i]:
                state = float(visibility_floor[i])
            win[i] = state
        # Freeze zoom through the end hold; freeze it at the initial value in
        # the pre-roll so the ruler is still while the title arrives.
        active_tail_value = float(win[self.last_active_frame])
        win[self.last_active_frame + 1 :] = active_tail_value
        win[: int(round(cfg.intro * cfg.fps))] = win[int(round(cfg.intro * cfg.fps))]
        self.window_days = win
        self.raw_zoom_target = raw_target
        self.px_per_day = cfg.window_px / win
        self.active_label_counts = n_seen

        # Smoothed playback speed in days per video second (for the HUD only).
        speed = np.gradient(self.tau) / 86400.0 * cfg.fps
        self.speed_days_per_second = np.maximum(speed, 0.0)

        # Per-event spawn time. Same-second commits deliberately share a time.
        self.spawn_global = cfg.intro + self.anchor_video[self.group_index]
        self.spawn_global = np.minimum(self.spawn_global, self.active_end_video)

    def _build_predictive_zoom(self) -> None:
        """Original look-ahead quantile zoom (kept as the 'predictive' option).

        Past/future K-event spans set the target, a gamma curve boosts zoom-in
        at high density, and a symmetric +/- band count catches micro-bursts.
        This model anticipates a burst; it is intentionally *not* the default
        because it can zoom in before the dense arrivals reach the playhead.
        """
        cfg, tau = self.cfg, self.tau
        t_arr = self.labelled_times
        K = cfg.past_ahead_events
        maxw, minw = cfg.max_window_days, cfg.min_window_days
        if maxw < minw:
            raise ValueError("max_window_days must be >= min_window_days")
        seen = np.searchsorted(t_arr, tau, "right")
        past = np.full(self.n_frames, maxw, dtype=np.float64)
        enough = seen >= K
        past[enough] = (tau[enough] - t_arr[seen[enough] - K]) / 86400.0
        future = np.full(self.n_frames, np.inf, dtype=np.float64)
        has_future = seen + K <= len(t_arr)
        ni = seen[has_future]
        future[has_future] = (t_arr[ni + K - 1] - tau[has_future]) / 86400.0
        quantile_target = np.clip(np.minimum(past, future), minw, maxw)
        raw_target = np.clip(
            maxw * np.power(quantile_target / maxw, cfg.predictive_density_gamma), minw, maxw
        )
        band = cfg.predictive_local_band_days
        local_counts = (
            np.searchsorted(t_arr, tau + band * 86400.0, "right")
            - np.searchsorted(t_arr, tau - band * 86400.0, "left")
        ).astype(np.int32)
        self.local_density_counts = local_counts
        if band > 0:
            weight = np.clip(
                (local_counts - cfg.predictive_local_count_lo)
                / (cfg.predictive_local_count_hi - cfg.predictive_local_count_lo),
                0.0, 1.0,
            )
            local_window = np.clip(
                K * (2.0 * band) / np.maximum(local_counts, 1), minw, maxw
            )
            blended = np.exp((1.0 - weight) * np.log(raw_target) + weight * np.log(local_window))
            density_target = np.clip(blended, minw, maxw)
            raw_target = np.minimum(raw_target, density_target)
            self.density_zoom_target = density_target
        else:
            self.density_zoom_target = raw_target.copy()
        raw_target[self.last_active_frame + 1 :] = raw_target[self.last_active_frame]
        intro_frames = int(round(cfg.intro * cfg.fps))
        raw_target[:intro_frames] = raw_target[intro_frames]
        sigma_frames = cfg.predictive_zoom_in_sigma_seconds * cfg.fps
        pre = np.minimum(gaussian_smooth_edge(raw_target, sigma_frames), raw_target)
        win = np.empty(self.n_frames, dtype=np.float64)
        state = float(pre[0])
        dt = 1.0 / cfg.fps
        alpha_out = 1.0 - math.exp(-dt / cfg.predictive_zoom_out_tau_seconds)
        for i in range(self.n_frames):
            if pre[i] < state:
                state = float(pre[i])
            else:
                state += (float(pre[i]) - state) * alpha_out
            win[i] = state
        tail_value = float(win[self.last_active_frame])
        win[self.last_active_frame + 1 :] = tail_value
        win[:intro_frames] = win[intro_frames]
        self.window_days = win
        self.raw_zoom_target = raw_target
        self.quantile_zoom_target = quantile_target
        self.px_per_day = cfg.window_px / win
        self.active_label_counts = seen

    def state_at(self, frame: int) -> dict[str, float]:
        return {
            "video_time": float(self.times[frame]),
            "tau": float(self.tau[frame]),
            "window_days": float(self.window_days[frame]),
            "px_per_day": float(self.px_per_day[frame]),
            "speed_days_per_second": float(self.speed_days_per_second[frame]),
        }

    def summary(self) -> dict[str, Any]:
        cfg = self.cfg
        p = self.px_per_day
        # count labelled events visible per frame using exact window geometry
        margin_days_px = 6.0 / p
        counts = np.zeros(self.n_frames, dtype=np.int32)
        windows = self.window_days
        for i in range(self.n_frames):
            lo = np.searchsorted(self.labelled_times, self.tau[i] - windows[i] * 86400, "left")
            hi = np.searchsorted(self.labelled_times, self.tau[i], "right")
            counts[i] = hi - lo
        top = []
        for idx in np.argsort(counts)[-8:][::-1]:
            top.append({
                "frame": int(idx),
                "video_s": round(float(self.times[idx]), 2),
                "visible_labelled": int(counts[idx]),
                "window_days": round(float(windows[idx]), 5),
                "px_per_day": round(float(p[idx]), 1),
            })
        # Explicit direction audit: local commit density in a fixed +/-12h real
        # window versus the displayed day span.  Dense decile must have a
        # smaller window_days and larger px_per_day than the sparse decile.
        sample = np.arange(int(round(cfg.intro * cfg.fps)), int(self.active_end_video * cfg.fps), 6)
        sample_t = self.tau[sample]
        half = 12 * 3600.0
        density = (
            np.searchsorted(self.labelled_times, sample_t + half, "right")
            - np.searchsorted(self.labelled_times, sample_t - half, "left")
        )
        lo_cut, hi_cut = np.percentile(density, [10, 90])
        dense_mask, sparse_mask = density >= hi_cut, density <= lo_cut
        # Previous-commit visibility audit at every labelled arrival.
        # The window at the arrival frame is divided by the real gap to the
        # previous commit; ratio > 1 means the previous point is still inside
        # the viewport.  The visibility guard covers gaps up to the configured
        # previous_visibility_horizon_days.
        t_arr = self.labelled_times
        arrivals = np.arange(1, len(t_arr))
        arrival_frames = np.minimum(
            self.n_frames - 1, np.ceil(self.spawn_global[arrivals] * cfg.fps).astype(np.int64)
        )
        arrival_gap_days = (t_arr[arrivals] - t_arr[arrivals - 1]) / 86400.0
        arrival_ratio = windows[arrival_frames] / np.maximum(arrival_gap_days, 1e-12)
        guaranteed = arrival_gap_days <= cfg.previous_visibility_horizon_days
        dw = windows[sample]
        corr = 0.0
        if float(np.std(density)) > 1e-12 and float(np.std(dw)) > 1e-12:
            corr = float(np.corrcoef(density, dw)[0, 1])
        if cfg.zoom_model == "delayed":
            audit: dict[str, Any] = {
                "model": "delayed causal average density (past-only, no lookahead)",
                "density_measure": "labelled commits in +/-12h real time",
                "target_events": cfg.past_ahead_events,
                "moving_average_gaps": cfg.moving_average_gaps,
                "gap_winsor_hours": round(cfg.gap_winsor_days * 24.0, 2),
                "zoom_in_tau_seconds": cfg.zoom_in_tau_seconds,
                "zoom_out_tau_seconds": cfg.zoom_out_tau_seconds,
                "window_ceiling_days": cfg.max_window_days,
                "corr_density_vs_window_days": round(corr, 4),
                "sparse_decile_mean_days": round(float(windows[sample][sparse_mask].mean()), 4),
                "dense_decile_mean_days": round(float(windows[sample][dense_mask].mean()), 4),
                "sparse_decile_mean_px_per_day": round(float(p[sample][sparse_mask].mean()), 1),
                "dense_decile_mean_px_per_day": round(float(p[sample][dense_mask].mean()), 1),
                "dense_is_smaller_window_than_sparse": bool(windows[sample][dense_mask].mean() < windows[sample][sparse_mask].mean()),
                "previous_visibility_at_arrivals": {
                    "checked_arrivals": int(len(arrivals)),
                    "margin_cfg": cfg.previous_visible_margin,
                    "visibility_horizon_hours": round(cfg.previous_visibility_horizon_days * 24.0, 2),
                    "gaps_within_visibility_horizon": int(guaranteed.sum()),
                    "min_window_over_previous_gap_within_horizon": (
                        round(float(arrival_ratio[guaranteed].min()), 3) if guaranteed.any() else None
                    ),
                    "all_previous_visible_within_horizon": (
                        bool((arrival_ratio[guaranteed] > 1.0).all()) if guaranteed.any() else None
                    ),
                    "note": "gaps longer than previous_visibility_horizon_days can naturally scroll the previous commit away",
                },
            }
        else:
            audit = {
                "model": "predictive look-ahead quantile (earlier algorithm)",
                "density_measure": "labelled commits in +/-12h real time",
                "target_events": cfg.past_ahead_events,
                "density_gamma": cfg.predictive_density_gamma,
                "local_band_hours": round(cfg.predictive_local_band_days * 24.0, 2),
                "local_count_lo_hi": [cfg.predictive_local_count_lo, cfg.predictive_local_count_hi],
                "zoom_in_sigma_seconds": cfg.predictive_zoom_in_sigma_seconds,
                "zoom_out_tau_seconds": cfg.predictive_zoom_out_tau_seconds,
                "window_ceiling_days": cfg.max_window_days,
                "corr_density_vs_window_days": round(corr, 4),
                "sparse_decile_mean_days": round(float(windows[sample][sparse_mask].mean()), 4),
                "dense_decile_mean_days": round(float(windows[sample][dense_mask].mean()), 4),
                "dense_is_smaller_window_than_sparse": bool(windows[sample][dense_mask].mean() < windows[sample][sparse_mask].mean()),
                "previous_visibility_at_arrivals": {
                    "checked_arrivals": int(len(arrivals)),
                    "min_window_over_previous_gap": round(float(np.min(arrival_ratio)), 3) if len(arrival_ratio) else None,
                    "fraction_with_previous_visible": round(float((arrival_ratio > 1.0).mean()), 3),
                    "note": "predictive zoom looks ahead and does not provide the delayed model's visibility guarantee",
                },
            }
        return {
            "duration": cfg.duration,
            "fps": cfg.fps,
            "frames": self.n_frames,
            "intro": cfg.intro,
            "active_end_video": round(self.active_end_video, 3),
            "tail": round(cfg.duration - self.active_end_video, 3),
            "warp_scale": round(self.warp_scale, 5),
            "arrival_intervals_min_median_max": [
                round(float(v), 4)
                for v in (
                    np.diff(self.anchor_video).min(),
                    np.median(np.diff(self.anchor_video)),
                    np.diff(self.anchor_video).max(),
                )
            ],
            "window_days_min_max": [round(float(windows.min()), 6), round(float(windows.max()), 3)],
            "px_per_day_min_max": [round(float(p.min()), 1), round(float(p.max()), 1)],
            "speed_days_s_min_median_p95_max": [
                round(float(v), 4)
                for v in (
                    np.percentile(self.speed_days_per_second, 0),
                    np.median(self.speed_days_per_second),
                    np.percentile(self.speed_days_per_second, 95),
                    self.speed_days_per_second.max(),
                )
            ],
            "visible_labelled_max_p95_mean": [
                int(counts.max()), round(float(np.percentile(counts, 95)), 1), round(float(counts.mean()), 2)
            ],
            "top_visible_frames": top,
            "zoom_direction_audit": audit,
        }

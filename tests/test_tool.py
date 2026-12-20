from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from git_history_video import (  # noqa: E402
    TimelineModel,
    build_dataset,
    collect_repositories,
    make_renderer,
    make_timeline_config,
)


def _git(cwd: Path, *args: str, env: dict[str, str] | None = None) -> None:
    subprocess.run(["git", "-C", str(cwd), *args], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=env)


def _commit(repo: Path, message: str, name: str, email: str, date: str) -> None:
    env = dict(os.environ)
    env.update(GIT_AUTHOR_NAME=name, GIT_AUTHOR_EMAIL=email, GIT_COMMITTER_NAME=name,
               GIT_COMMITTER_EMAIL=email, GIT_AUTHOR_DATE=date, GIT_COMMITTER_DATE=date)
    subprocess.run(["git", "-C", str(repo), "commit", "--allow-empty", "-m", message],
                   check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=env)


def make_fixture(base: Path) -> list[Path]:
    alpha = base / "alpha"
    alpha.mkdir()
    _git(alpha, "init", "-b", "main")
    _commit(alpha, "init alpha", "Alice", "alice@example.com", "2024-01-01T10:00:00+0800")
    _commit(alpha, "shared work", "Alice", "alice@example.com", "2024-01-02T10:00:00+0800")
    _git(alpha, "checkout", "-b", "feature")
    _commit(alpha, "feature branch", "Bob", "bob@example.com", "2024-02-01T10:00:00+0800")
    _git(alpha, "checkout", "main")
    _commit(alpha, "main fix", "Alice", "alice@example.com", "2024-03-01T10:00:00+0800")
    _commit(alpha, "alias fix", "Alice Smith", "alice@example.com", "2024-03-02T10:00:00+0800")
    dots = base / "dots"
    dots.mkdir()
    _git(dots, "init", "-b", "main")
    _commit(dots, "dot one", "Event", "event@example.com", "2024-01-05T10:00:00+0800")
    _commit(dots, "dot two", "Event", "event@example.com", "2024-02-05T10:00:00+0800")
    dots2 = base / "dots2"
    dots2.mkdir()
    _git(dots2, "init", "-b", "main")
    _commit(dots2, "second rail one", "Event", "event@example.com", "2024-01-06T10:00:00+0800")
    _commit(dots2, "second rail two", "Event Two", "event@example.com", "2024-02-06T10:00:00+0800")
    dup = base / "dup"
    dup.mkdir()
    _git(dup, "init", "-b", "main")
    _commit(dup, "duplicate message", "Dana", "dana@example.com", "2024-04-01T12:00:00+0800")
    _commit(dup, "duplicate message", "Dana", "dana@example.com", "2024-04-01T12:00:00+0800")
    _commit(dup, "unique message", "Dana", "dana@example.com", "2024-04-02T12:00:00+0800")
    return [alpha, dots, dots2, dup]


class ToolTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tmp = tempfile.TemporaryDirectory()
        cls.base = Path(cls.tmp.name)
        cls.repos = make_fixture(cls.base)
        cls.collection = collect_repositories(cls.repos, cache_dir=cls.base / "cache")

    @classmethod
    def tearDownClass(cls) -> None:
        cls.tmp.cleanup()

    def test_collect_default_all_refs_and_metadata(self) -> None:
        self.assertEqual(len(self.collection["sources"]), 4)
        self.assertEqual(len(self.collection["commits"]), 12)
        alpha = self.collection["sources"][0]
        self.assertEqual(alpha["commit_count"], 5)
        self.assertIn("feature branch", {c["subject"] for c in self.collection["commits"]})
        self.assertEqual(alpha["kind"], "local")

    def test_branch_filter(self) -> None:
        c = collect_repositories([self.repos[0]], branches=["main"])
        subjects = {x["subject"] for x in c["commits"]}
        self.assertEqual(len(c["commits"]), 4)
        self.assertNotIn("feature branch", subjects)
        c = collect_repositories([self.repos[0]], branches=["feature"])
        self.assertEqual({x["subject"] for x in c["commits"]}, {"init alpha", "shared work", "feature branch"})

    def test_author_and_date_filters(self) -> None:
        ds = build_dataset(self.collection, authors=["Bob"])
        self.assertEqual(ds["stats"]["commits_total"], 1)
        self.assertEqual(ds["authors"][0]["name"], "Bob")
        ds = build_dataset(self.collection, since="2024-01-05", until="2024-02-01")
        subjects = {c["subject"] for c in ds["commits"]}
        self.assertIn("feature branch", subjects)       # 2024-02-01 included whole day
        self.assertNotIn("init alpha", subjects)
        self.assertNotIn("main fix", subjects)

    def test_author_alias_normalisation(self) -> None:
        ds = build_dataset(self.collection, authors=["Alice"], points_only=[])
        self.assertEqual(len(ds["authors"]), 1)
        self.assertEqual(ds["authors"][0]["name"], "Alice")
        self.assertEqual(ds["authors"][0]["count"], 4)
        self.assertEqual({a["name"] for a in ds["authors"][0]["aliases"]}, {"Alice", "Alice Smith"})

    def test_points_only_multiple_and_dedupe(self) -> None:
        ds = build_dataset(
            self.collection, points_only="dots,dots2", dedupe_fields="message,time,author"
        )
        self.assertEqual(ds["stats"]["dedupe_removed"], 1)
        self.assertEqual(ds["stats"]["commits_total"], 11)
        self.assertEqual(ds["stats"]["commits_points_only"], 4)
        self.assertEqual(ds["stats"]["commits_labelled"], 7)
        self.assertEqual({r["name"] for r in ds["repos"] if r["points_only"]}, {"dots", "dots2"})
        # the two identical message/time/author commits collapse to one
        self.assertEqual(sum(c["subject"] == "duplicate message" for c in ds["commits"]), 1)
        # alias identity remains one author after dedupe
        self.assertEqual(sum(a["name"] == "Event" for a in ds["authors"]), 1)

    def test_timeline_models_and_renderer_still(self) -> None:
        ds = build_dataset(self.collection, points_only="dots,dots2", dedupe_fields="subject,time,author")
        delayed = TimelineModel(ds, make_timeline_config("delayed", duration=12))
        predictive = TimelineModel(ds, make_timeline_config("predictive", duration=12))
        self.assertTrue(np.allclose(delayed.tau, predictive.tau))
        self.assertFalse(np.allclose(delayed.window_days, predictive.window_days))
        self.assertIn("delayed causal", delayed.summary()["zoom_direction_audit"]["model"])
        self.assertIn("predictive", predictive.summary()["zoom_direction_audit"]["model"])
        r = make_renderer(ds, zoom="delayed", duration=12, timezone_hours=8)
        self.assertEqual(len(r.vault_ids), 2)
        n = int(3.0 * 60)
        seen_vault_ids: set[str] = set()
        for k in range(r.n_frames):
            r.step_state(k)
            seen_vault_ids.update(r.current_vault_info)
        self.assertEqual(seen_vault_ids, set(r.vault_ids))
        r2 = make_renderer(ds, zoom="delayed", duration=12, timezone_hours=8)
        for k in range(n + 1):
            r2.step_state(k)
        img = r2.draw_frame(n)
        self.assertEqual(img.size, (1920, 1080))

    def test_point_only_events_outside_labelled_range_are_still_visible(self) -> None:
        # Only Bob (2024-02-01) is a labelled commit; dots span Jan-05..Feb-05.
        ds = build_dataset(self.collection, authors=["Bob", "^Event <"], points_only="dots,dots2")
        noisy = TimelineModel(ds, make_timeline_config("delayed", duration=12))
        vault_ids = {r["id"] for r in ds["repos"] if r["points_only"]}
        self.assertEqual({r["name"] for r in ds["repos"]}, {"alpha", "dots", "dots2"})
        self.assertLess(noisy.t_first, min(c["committer_time"] for c in ds["commits"] if c["repo_id"] not in vault_ids))
        self.assertGreater(noisy.t_last, max(c["committer_time"] for c in ds["commits"] if c["repo_id"] not in vault_ids))
        r = make_renderer(ds, zoom="delayed", duration=12)
        saw_outer_dot = False
        for k in range(r.n_frames):
            r.step_state(k)
            if any(r.current_vault_info.get(vid) for vid in vault_ids):
                saw_outer_dot = True
                break
        self.assertTrue(saw_outer_dot)


if __name__ == "__main__":
    unittest.main(verbosity=2)

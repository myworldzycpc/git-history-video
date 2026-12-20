"""Turn a raw collection into the canonical dataset consumed by the renderer.

This stage is deliberately independent from Git and the network: author,
date-range and duplicate policies can be retuned directly on a saved
collection without collecting any repository again.
"""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from . import __version__
from .collect import load_collection, write_collection

DATASET_FORMAT = "git-history-video.dataset"
DATASET_VERSION = 1


def _normalise_list(value: str | Sequence[str] | None) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [x.strip() for x in value.split(",") if x.strip()]
    return [str(x).strip() for x in value if str(x).strip()]


def _epoch(value: Any, tz_hours: float, *, end_of_day: bool = False) -> float | None:
    if value is None or value == "":
        return None
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).strip()
    if re.fullmatch(r"-?\d+(?:\.\d+)?", text) and len(text) >= 9:
        return float(text)
    dt = datetime.fromisoformat(text.replace("Z", "+00:00"))
    date_only = len(text) == 10 and "T" not in text
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone(timedelta(hours=tz_hours)))
    if date_only and end_of_day:
        dt = dt + timedelta(days=1) - timedelta(microseconds=1)
    return dt.timestamp()


def _matches(patterns: Sequence[str], name: str, email: str) -> bool:
    if not patterns:
        return True
    text = f"{name} <{email}>"
    return any(re.search(p, text, flags=re.IGNORECASE) for p in patterns)


def _canonical_authors(rows: Sequence[Mapping[str, Any]]) -> tuple[list[dict[str, Any]], dict[tuple[str, str], str]]:
    """Union author identities by exact name OR case-insensitive email."""
    parent: dict[tuple[str, str], tuple[str, str]] = {}

    def find(x: tuple[str, str]) -> tuple[str, str]:
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: tuple[str, str], b: tuple[str, str]) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for c in rows:
        find((c["author_name"], c["author_email"].lower()))
    by_name: dict[str, tuple[str, str]] = {}
    by_email: dict[str, tuple[str, str]] = {}
    for c in rows:
        ident = (c["author_name"], c["author_email"].lower())
        if ident[0] in by_name:
            union(ident, by_name[ident[0]])
        else:
            by_name[ident[0]] = ident
        if ident[1] in by_email:
            union(ident, by_email[ident[1]])
        else:
            by_email[ident[1]] = ident
    clusters: dict[tuple[str, str], list[tuple[str, str]]] = defaultdict(list)
    for ident in parent:
        clusters[find(ident)].append(ident)
    ident_count = Counter((c["author_name"], c["author_email"].lower()) for c in rows)
    records = []
    for root, members in clusters.items():
        total = sum(ident_count[m] for m in members)
        by_count: Counter[str] = Counter()
        for name, _email in members:
            by_count[name] += ident_count[(name, _email)]
        display = sorted(by_count, key=lambda n: (-by_count[n], len(n), n))[0]
        records.append((total, display, members))
    records.sort(key=lambda x: (-x[0], x[1]))
    authors: list[dict[str, Any]] = []
    ident_to_id: dict[tuple[str, str], str] = {}
    for idx, (total, display, members) in enumerate(records, 1):
        aid = f"a{idx:03d}" if len(records) >= 100 else f"a{idx:02d}"
        for ident in members:
            ident_to_id[ident] = aid
        authors.append({
            "id": aid,
            "name": display,
            "count": total,
            "aliases": [
                {"name": name, "email": email, "count": ident_count[(name, email)]}
                for name, email in sorted(members, key=lambda m: (-ident_count[m], m[0], m[1]))
            ],
        })
    return authors, ident_to_id


def _dedupe_key(c: Mapping[str, Any], fields: Sequence[str], provisional_aid: str) -> tuple[Any, ...]:
    key: list[Any] = []
    for field in fields:
        if field == "message":
            key.append((c.get("message") or c.get("subject") or "").replace("\r\n", "\n").replace("\r", "\n").rstrip())
        elif field == "subject":
            key.append(c.get("subject", ""))
        elif field == "time":
            key.append(int(c["committer_time"]))
        elif field == "author":
            key.append(provisional_aid)
        elif field == "author_name":
            key.append(c["author_name"].strip().casefold())
        elif field == "author_email":
            key.append(c["author_email"].strip().casefold())
        else:
            raise ValueError(f"unknown dedupe field {field!r}; use message/subject/time/author/author_name/author_email")
    return tuple(key)


def build_dataset(
    collection: str | Path | Mapping[str, Any],
    *,
    points_only: str | Sequence[str] | None = None,
    authors: Sequence[str] | str | None = None,
    exclude_authors: Sequence[str] | str | None = None,
    since: Any = None,
    until: Any = None,
    dedupe_fields: Sequence[str] | str | None = None,
    dedupe_scope: str = "global",
    timezone_hours: float = 8.0,
) -> dict[str, Any]:
    """Apply filters/identity policies to a collection and return a dataset.

    ``authors``/``exclude_authors`` are regular expressions matched against
    ``Name <email>``.  ``since``/``until`` accept ISO dates/times or epoch
    seconds and compare commit (committer) timestamps; date-only values are
    interpreted in ``timezone_hours`` and ``until`` includes the whole day.
    ``dedupe_fields`` may combine ``message``, ``subject``, ``time``,
    ``author`` (canonical identity), ``author_name`` and ``author_email``.
    """
    obj = load_collection(collection) if not isinstance(collection, Mapping) else dict(collection)
    sources = list(obj["sources"])
    by_id = {s["id"]: s for s in sources}
    authored = _normalise_list(authors)
    excluded_authored = _normalise_list(exclude_authors)
    dedupe = [x.lower() for x in _normalise_list(dedupe_fields)]
    if dedupe_scope not in ("global", "repo"):
        raise ValueError("dedupe_scope must be 'global' or 'repo'")
    since_ts = _epoch(since, timezone_hours)
    until_ts = _epoch(until, timezone_hours, end_of_day=True)
    if since_ts is not None and until_ts is not None and since_ts > until_ts:
        raise ValueError("since is after until")
    selected: list[dict[str, Any]] = []
    for c in obj["commits"]:
        if since_ts is not None and c["committer_time"] < since_ts:
            continue
        if until_ts is not None and c["committer_time"] > until_ts:
            continue
        if authored and not _matches(authored, c["author_name"], c["author_email"]):
            continue
        if excluded_authored and _matches(excluded_authored, c["author_name"], c["author_email"]):
            continue
        selected.append(c)
    if not selected:
        raise ValueError("no commits remain after author/time filters")

    # Primary repository assignment: earliest input source that contains the
    # hash.  (Cross-source duplicate hashes are naturally deduplicated by Git
    # before we get here and are recorded in repos_seen.)
    def primary_repo(c: Mapping[str, Any]) -> int:
        rid = min(int(x) for x in c["repos"])
        if rid not in by_id:
            raise ValueError(f"commit references unknown source id {rid}")
        return rid

    # Provisional author ids are needed for 'author' dedupe.  Final ids/counts
    # are recalculated after duplicate removal.
    _, provisional = _canonical_authors(selected)
    if dedupe:
        seen_keys: set[tuple[Any, ...]] = set()
        kept: list[dict[str, Any]] = []
        removed: list[dict[str, Any]] = []
        for c in sorted(selected, key=lambda c: (c["committer_time"], c["hash"])):
            ident = (c["author_name"], c["author_email"].lower())
            key = _dedupe_key(c, dedupe, provisional[ident])
            if dedupe_scope == "repo":
                key = (primary_repo(c),) + key
            if key in seen_keys:
                removed.append(c)
            else:
                seen_keys.add(key)
                kept.append(c)
        selected_after = kept
    else:
        removed = []
        selected_after = sorted(selected, key=lambda c: (c["committer_time"], c["hash"]))
    if not selected_after:
        raise ValueError("no commits remain after dedupe")
    selected = selected_after
    authors_out, ident_to_id = _canonical_authors(selected)

    active_ids = sorted({primary_repo(c) for c in selected})
    wanted_points = _normalise_list(points_only)
    point_source_ids: set[int] = set()
    for wanted in wanted_points:
        matches = [s for s in sources if s["name"] == wanted or s["input"] == wanted or str(s["id"]) == wanted]
        if not matches:
            raise ValueError(f"points_only repository not found: {wanted!r}. Available: {[s['name'] for s in sources]}")
        for s in matches:
            point_source_ids.add(s["id"])
    if point_source_ids - set(active_ids):
        missing = [by_id[i]["name"] for i in sorted(point_source_ids - set(active_ids))]
        raise ValueError(f"points_only repositories have no commits after filters: {missing}")
    repo_key = {sid: f"p{i:02d}" for i, sid in enumerate(active_ids, 1)}
    repos_out: list[dict[str, Any]] = []
    for sid in active_ids:
        s = by_id[sid]
        repos_out.append({
            "id": repo_key[sid],
            "name": s["name"],
            "primary_id": sid,
            "repo_ids": [sid],
            "paths": [s.get("git_dir") or s.get("input", "")],
            "aliases": [],
            "points_only": sid in point_source_ids,
            "merged_repo_count": 1,
            "source_input": s.get("input", ""),
            "source_kind": s.get("kind", ""),
            "source_url": s.get("url"),
        })
    commits_out: list[dict[str, Any]] = []
    repo_counts: Counter[str] = Counter()
    for c in sorted(selected, key=lambda c: (c["committer_time"], c["hash"])):
        sid = primary_repo(c)
        ident = (c["author_name"], c["author_email"].lower())
        aid = ident_to_id[ident]
        commits_out.append({
            "hash": c["hash"],
            "repo_id": repo_key[sid],
            "author_id": aid,
            "author_name": c["author_name"],
            "author_email": c["author_email"],
            "parents": len(c["parents"]),
            "committer_time": c["committer_time"],
            "author_time": c["author_time"],
            "committer_name": c["committer_name"],
            "subject": c["subject"],
            "repos_seen": c["repos"],
        })
        repo_counts[repo_key[sid]] += 1
    author_counts = Counter(c["author_id"] for c in commits_out)
    for a in authors_out:
        a["count"] = author_counts[a["id"]]
    authors_out = [a for a in authors_out if a["count"] > 0]
    # Re-number after dropping any zero-count aliases (dedupe may remove all
    # commits of a marginal identity).
    renumber = {a["id"]: f"a{i:02d}" for i, a in enumerate(authors_out, 1)}
    for a in authors_out:
        a["id"] = renumber[a["id"]]
    for c in commits_out:
        c["author_id"] = renumber[c["author_id"]]
    for r in repos_out:
        r["commit_count"] = repo_counts[r["id"]]
        r["authors"] = sorted({c["author_id"] for c in commits_out if c["repo_id"] == r["id"]})
    labelled = [c for c in commits_out if not next(r for r in repos_out if r["id"] == c["repo_id"])["points_only"]]
    if not labelled:
        raise ValueError("at least one labelled (non points_only) commit is required for the timeline")
    commit_count_by_id = {r["id"]: r["commit_count"] for r in repos_out}
    stats = {
        "source_repositories": len(sources),
        "kept_repositories": len(repos_out),
        "input_commits_raw": len(obj["commits"]),
        "commits_after_filters_before_dedupe": len(selected) + len(removed),
        "dedupe_removed": len(removed),
        "commits_total": len(commits_out),
        "commits_points_only": len(commits_out) - len(labelled),
        "commits_labelled": len(labelled),
        "authors": len(authors_out),
        "commits_merge": sum(c["parents"] > 1 for c in commits_out),
    }
    return {
        "format": DATASET_FORMAT,
        "version": DATASET_VERSION,
        "meta": {
            "tool_version": __version__,
            "timezone_offset_hours": timezone_hours,
            "time_basis": "Git committer timestamp",
            "color_basis": "Git author identity, normalised by shared name or email",
            "points_only_repository_names": sorted(by_id[i]["name"] for i in point_source_ids),
            "authors_include_regex": authored,
            "authors_exclude_regex": excluded_authored,
            "since_epoch": since_ts,
            "until_epoch": until_ts,
            "dedupe": {
                "fields": dedupe, "scope": dedupe_scope, "removed": len(removed),
                "removed_hashes_sample": [c["hash"] for c in removed[:20]],
            },
        },
        "stats": stats,
        "repos": repos_out,
        "authors": authors_out,
        "commits": commits_out,
    }


def write_dataset(dataset: Mapping[str, Any], path: str | Path) -> Path:
    target = Path(path)
    if target.suffix.lower() != ".json":
        target = target / "dataset.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(dataset, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    return target


def load_dataset(path: str | Path) -> dict[str, Any]:
    p = Path(path)
    if p.is_dir():
        p = p / "dataset.json"
    obj = json.loads(p.read_text(encoding="utf-8"))
    if obj.get("format") != DATASET_FORMAT:
        raise ValueError(f"not a git-history-video dataset: {p}")
    return obj

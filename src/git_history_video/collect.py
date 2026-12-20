"""Collect commit metadata from local and remote Git repositories.

Only commit objects are read; blobs and working trees are never needed.
Remote URLs are cached as bare mirrors inside ``cache_dir`` so later builds
and renders never touch the network again.
"""

from __future__ import annotations

import fnmatch
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence
from urllib.parse import urlparse

COLLECTION_FORMAT = "git-history-video.collection"
COLLECTION_VERSION = 1
_URL_RE = re.compile(r"^(?:[a-zA-Z][a-zA-Z0-9+.-]*://|[^@\s]+@[^:]+:)")
_GIT_ENV = dict(os.environ, GIT_OPTIONAL_LOCKS="0", GIT_TERMINAL_PROMPT="0")


class CollectionError(RuntimeError):
    """Raised when a repository cannot be read or a selector matches nothing."""


def _git_command(git_dir: Path | str | None, args: Sequence[str]) -> list[str]:
    cmd = ["git"]
    if git_dir is not None:
        cmd += ["-C", str(git_dir)]
    return cmd + list(args)


def _run(
    git_dir: Path | str | None,
    args: Sequence[str],
    *,
    input_bytes: bytes | None = None,
    check: bool = True,
    timeout: int = 900,
) -> subprocess.CompletedProcess:
    try:
        proc = subprocess.run(
            _git_command(git_dir, args),
            input=input_bytes,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=_GIT_ENV,
            timeout=timeout,
        )
    except FileNotFoundError as exc:  # git not installed
        raise CollectionError("Git executable was not found on PATH") from exc
    except subprocess.TimeoutExpired as exc:
        raise CollectionError(f"git command timed out: {' '.join(args)}") from exc
    if check and proc.returncode:
        raise CollectionError(
            f"git {' '.join(args)} failed ({proc.returncode}): "
            + proc.stderr.decode("utf-8", "replace").strip()
        )
    return proc


def _is_url(value: str) -> bool:
    return bool(_URL_RE.match(value)) and not Path(value).exists()


def _slug(value: str) -> str:
    if _is_url(value):
        if "://" in value:
            path = urlparse(value).path
        else:
            path = value.split(":", 1)[-1]
        raw = path.rstrip("/").rsplit("/", 1)[-1]
    else:
        raw = Path(value).name
    if raw.endswith(".git"):
        raw = raw[:-4]
    slug = re.sub(r"[^A-Za-z0-9._-]+", "-", raw).strip("-._") or "repo"
    return slug


def _check_git_dir(path: Path) -> bool:
    if not path.exists():
        return False
    proc = _run(None, ["-C", str(path), "rev-parse", "--git-dir"], check=False)
    return proc.returncode == 0


def _ensure_remote(url: str, cache_dir: Path, refresh: bool) -> Path:
    cache_dir.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha1(url.encode("utf-8")).hexdigest()[:10]
    dest = cache_dir / f"{_slug(url)}-{key}.git"
    if dest.exists():
        if not _check_git_dir(dest):
            raise CollectionError(f"cache path exists but is not a git repository: {dest}")
        if refresh:
            _run(dest, ["remote", "update", "--prune"], timeout=1800)
        return dest
    # Prefer a metadata-only clone.  Some servers do not support filters, so
    # fall back to a normal mirror without changing the user-facing API.
    base = ["clone", "--mirror", "--no-single-branch"]
    attempts = [base[:2] + ["--filter=blob:none"] + base[2:], base]
    last: CollectionError | None = None
    for attempt in attempts:
        try:
            _run(None, attempt + [url, str(dest)], timeout=1800)
            return dest
        except CollectionError as exc:
            last = exc
            if dest.exists():
                shutil.rmtree(dest)
    raise CollectionError(f"could not clone {url}: {last}")


def _parse_ident(value: str) -> tuple[str, str, int, str]:
    m = re.match(r"^(.*) <([^<>]*)> (-?\d+) ([+-]\d{4})$", value)
    if not m:
        raise CollectionError(f"cannot parse git identity: {value!r}")
    return m.group(1), m.group(2), int(m.group(3)), m.group(4)


def _parse_commit(oid: str, raw: bytes) -> dict[str, Any]:
    header_bytes, sep, message_bytes = raw.partition(b"\n\n")
    if not sep:
        raise CollectionError(f"commit {oid} has no message separator")
    headers: dict[str, list[bytes]] = {}
    current: str | None = None
    for line in header_bytes.split(b"\n"):
        if line.startswith(b" "):
            headers[current][-1] += b"\n" + line[1:]  # type: ignore[index]
            continue
        key, _, val = line.partition(b" ")
        current = key.decode("ascii", "replace")
        headers.setdefault(current, []).append(val)
    enc = headers.get("encoding", [b"utf-8"])[0].decode("ascii", "replace").strip()

    def decode(value: bytes) -> str:
        try:
            return value.decode(enc)
        except (LookupError, UnicodeDecodeError):
            return value.decode("utf-8", "replace")

    an, ae, ats, atz = _parse_ident(decode(headers["author"][0]))
    cn, ce, cts, ctz = _parse_ident(decode(headers["committer"][0]))
    msg = decode(message_bytes).replace("\r\n", "\n").replace("\r", "\n").rstrip("\n")
    return {
        "hash": oid,
        "parents": [p.decode("ascii") for p in headers.get("parent", [])],
        "author_name": an,
        "author_email": ae,
        "author_time": ats,
        "author_tz": atz,
        "committer_name": cn,
        "committer_email": ce,
        "committer_time": cts,
        "committer_tz": ctz,
        "encoding": enc,
        "subject": msg.split("\n", 1)[0].strip() if msg else "",
        "message": msg,
        "message_bytes": len(message_bytes),
    }


def _read_commits(repo: Path, hashes: Sequence[str]) -> list[dict[str, Any]]:
    if not hashes:
        return []
    payload = ("\n".join(hashes) + "\n").encode("ascii")
    proc = _run(repo, ["cat-file", "--batch"], input_bytes=payload)
    bio = io.BytesIO(proc.stdout)
    out: list[dict[str, Any]] = []
    while True:
        line = bio.readline()
        if not line:
            break
        parts = line.rstrip(b"\r\n").split(b" ")
        if len(parts) != 3 or parts[1] != b"commit":
            raise CollectionError(f"unexpected cat-file header: {line!r}")
        oid = parts[0].decode("ascii")
        body = bio.read(int(parts[2]))
        if bio.read(1) != b"\n":
            raise CollectionError("truncated cat-file output")
        out.append(_parse_commit(oid, body))
    if len(out) != len(hashes):
        raise CollectionError(f"expected {len(hashes)} commits, parsed {len(out)}")
    return out


def _refs(repo: Path) -> list[tuple[str, str]]:
    proc = _run(
        repo,
        ["for-each-ref", "--format=%(refname)\t%(objectname)", "refs/heads", "refs/remotes", "refs/tags"],
    )
    refs: list[tuple[str, str]] = []
    for line in proc.stdout.decode("utf-8", "replace").splitlines():
        if "\t" not in line:
            continue
        name, oid = line.split("\t", 1)
        if name.endswith("/HEAD"):
            continue
        refs.append((name, oid))
    return refs


def _select_refs(repo: Path, patterns: Sequence[str] | None) -> list[str]:
    if not patterns:
        return []
    refs = _refs(repo)
    matched: set[str] = set()
    for pattern in patterns:
        p = pattern.strip()
        for ref, _oid in refs:
            is_branch = ref.startswith(("refs/heads/", "refs/remotes/"))
            if not is_branch:
                continue
            short = ref.split("/", 2)[-1] if ref.startswith("refs/remotes/") else ref.split("/", 2)[-1]
            if fnmatch.fnmatchcase(ref, p) or fnmatch.fnmatchcase(short, p):
                matched.add(ref)
    if not matched:
        raise CollectionError(
            "no branches matched: " + ", ".join(patterns)
            + "\nAvailable: " + ", ".join(sorted({r for r, _ in refs if r.startswith(("refs/heads/", "refs/remotes/"))}))
        )
    return sorted(matched)


def _rev_list(repo: Path, args: Sequence[str]) -> list[str]:
    proc = _run(repo, ["rev-list", *args])
    return [line for line in proc.stdout.decode("ascii").splitlines() if line]


def collect_repositories(
    repositories: Sequence[str | os.PathLike],
    *,
    branches: Sequence[str] | None = None,
    revision_range: str | None = None,
    cache_dir: str | os.PathLike | None = None,
    refresh_remote: bool = False,
) -> dict[str, Any]:
    """Read commit metadata from repository paths and/or Git URLs.

    By default every ref and HEAD are walked (all branches, tags and the
    reachable commit graph).  ``branches`` limits the walk to matching local
    or remote-tracking branches; glob patterns such as ``release/*`` work.
    ``revision_range`` accepts a Git expression such as ``v1..v2``.

    The returned JSON-serialisable collection is deterministic: commits are
    sorted by committer timestamp + hash, sources keep the input order.
    """
    if not repositories:
        raise CollectionError("no repositories supplied")
    cache = Path(cache_dir) if cache_dir is not None else Path.cwd() / ".git-history-video-cache"
    commits_by_hash: dict[str, dict[str, Any]] = {}
    used_names: set[str] = set()
    sources: list[dict[str, Any]] = []
    for input_index, raw in enumerate(repositories, 1):
        value = os.fspath(raw).strip()
        remote = _is_url(value)
        name = _slug(value)
        base_name, k = name, 2
        while name in used_names:
            name = f"{base_name}-{k}"
            k += 1
        used_names.add(name)
        if remote:
            repo = _ensure_remote(value, cache, refresh_remote)
            url = value
        else:
            path = Path(value).expanduser().resolve()
            if not _check_git_dir(path):
                raise CollectionError(f"not a Git repository: {path}")
            repo = path
            url = None
        # A bare remote mirror only has refs/heads while a local repository
        # may also have refs/remotes; both are accepted as "branches".
        if revision_range:
            rev_args: list[str] = [revision_range]
            selected_refs: list[str] = []
        else:
            selected_refs = _select_refs(repo, branches)
            if selected_refs:
                rev_args = selected_refs
            else:
                proc = _run(repo, ["rev-list", "--all", "HEAD"], check=False)
                if proc.returncode == 0:
                    hashes_raw = proc.stdout.decode("ascii").splitlines()
                else:
                    hashes_raw = _rev_list(repo, ["--all"])
                rev_args = ["--all", "HEAD"]
        if not revision_range:
            proc = _run(repo, ["rev-list", *rev_args])
            hashes = proc.stdout.decode("ascii").splitlines()
        else:
            hashes = _rev_list(repo, rev_args)
        hashes = sorted(set(hashes))
        for c in _read_commits(repo, hashes):
            known = commits_by_hash.get(c["hash"])
            if known is None:
                c["repos"] = [input_index]
                commits_by_hash[c["hash"]] = c
            else:
                known["repos"].append(input_index)
        try:
            head = _run(repo, ["rev-parse", "HEAD"], check=False).stdout.decode().strip() or None
        except CollectionError:
            head = None
        sources.append({
            "id": input_index,
            "name": name,
            "input": value,
            "kind": "remote" if remote else "local",
            "git_dir": str(repo),
            "url": url,
            "branch_patterns": list(branches) if branches and not revision_range else [],
            "revision_range": revision_range,
            "selected_refs": selected_refs,
            "head": head,
            "commit_count": len(hashes),
        })
        print(f"[{input_index}] {name}: {len(hashes):,} commits ({'remote mirror' if remote else repo})", flush=True)
    commits = [commits_by_hash[h] for h in sorted(commits_by_hash, key=lambda h: (commits_by_hash[h]["committer_time"], h))]
    return {
        "format": COLLECTION_FORMAT,
        "version": COLLECTION_VERSION,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "sources": sources,
        "commits": commits,
    }


def write_collection(collection: dict[str, Any], path: str | os.PathLike) -> Path:
    target = Path(path)
    if target.suffix.lower() != ".json":
        target = target / "collection.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(collection, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    return target


def load_collection(path: str | os.PathLike) -> dict[str, Any]:
    p = Path(path)
    if p.is_dir():
        p = p / "collection.json"
    obj = json.loads(p.read_text(encoding="utf-8"))
    if obj.get("format") != COLLECTION_FORMAT:
        raise CollectionError(f"not a git-history-video collection: {p}")
    return obj

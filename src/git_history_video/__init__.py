"""Turn any set of Git repositories into a cinematic commit-history film."""

from __future__ import annotations

__version__ = "0.1.0"

from .api import make_renderer, make_timeline_config, render_stills, render_video
from .collect import CollectionError, collect_repositories, load_collection, write_collection
from .dataset import build_dataset, load_dataset, write_dataset
from .timeline import TimelineConfig, TimelineModel

__all__ = [
    "__version__",
    "CollectionError",
    "TimelineConfig",
    "TimelineModel",
    "build_dataset",
    "collect_repositories",
    "load_collection",
    "load_dataset",
    "make_renderer",
    "make_timeline_config",
    "render_stills",
    "render_video",
    "write_collection",
    "write_dataset",
]

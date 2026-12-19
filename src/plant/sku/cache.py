"""The on-disk cache for fetched equipment lists.

The same shape as :class:`mkt.series.Cache` and for the same reasons: the
source files are large, served from someone else's repository, and change
without notice. Caching by the request means a rerun of a study is free, and
recording the digest means a disagreement between two runs can be traced to
the file rather than argued about.

One deliberate difference from ``mkt``. A market cache entry is keyed by a
query and is immutable once written - the day-ahead price for a past hour
does not change. An equipment list is a *living* file at a stable URL, so the
key here is the URL plus the retrieval date, and a refetch on a later date
makes a new entry rather than overwriting the old one. That is what makes it
possible to re-run last quarter's study against last quarter's list.

The environment variable ``PLANT_CACHE`` overrides the location.
"""

from __future__ import annotations

import hashlib
import os
import urllib.request
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

__all__ = ["CACHE_DIR", "LibraryCache", "fetch_text"]

CACHE_DIR = Path(os.environ.get("PLANT_CACHE", Path.home() / ".cache" / "plant"))

_USER_AGENT = "plant/0.1 (+https://github.com/joe-hagerty-dsml)"


@dataclass
class LibraryCache:
    """Text files fetched from a URL, kept by URL and retrieval date."""

    root: Path = field(default_factory=lambda: CACHE_DIR)

    def __post_init__(self) -> None:
        if not isinstance(self.root, Path):
            self.root = Path(self.root)

    def path(self, url: str, on: date) -> Path:
        digest = hashlib.sha256(url.encode()).hexdigest()[:16]
        return self.root / "libraries" / f"{on.isoformat()}-{digest}.csv"

    def get(self, url: str, on: date) -> str | None:
        p = self.path(url, on)
        return p.read_text(encoding="utf-8-sig") if p.exists() else None

    def put(self, url: str, on: date, text: str) -> Path:
        p = self.path(url, on)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".tmp")
        tmp.write_text(text, encoding="utf-8")
        tmp.replace(p)  # atomic, so an interrupted fetch cannot poison the cache
        return p

    def latest(self, url: str) -> tuple[date, str] | None:
        """The most recent cached copy of ``url``, if there is one.

        Lets an offline run use whatever is on disk, and lets a run that does
        not care about freshness avoid the network entirely. The date comes
        back with the text so the caller can record which copy it used.
        """
        digest = hashlib.sha256(url.encode()).hexdigest()[:16]
        found = sorted((self.root / "libraries").glob(f"*-{digest}.csv"))
        if not found:
            return None
        newest = found[-1]
        on = date.fromisoformat(newest.name.split("-" + digest)[0])
        return on, newest.read_text(encoding="utf-8-sig")


def fetch_text(
    url: str,
    *,
    on: date,
    cache: LibraryCache | None = None,
    offline: bool = False,
    timeout: float = 60.0,
) -> tuple[str, str]:
    """Fetch ``url`` as text, through the cache. Returns ``(text, sha256)``.

    Parameters
    ----------
    on:
        The retrieval date to file the copy under. Passed rather than read
        from the clock so that a test, or a re-run of a past study, can be
        exact about which copy it means.
    offline:
        Never touch the network. Uses the newest cached copy of the URL and
        raises :class:`FileNotFoundError` if there is none. This is the mode
        CI runs in: a test suite whose result depends on someone else's
        repository being up is not a test suite.
    """
    cache = cache or LibraryCache()

    hit = cache.get(url, on)
    if hit is not None:
        return hit, hashlib.sha256(hit.encode()).hexdigest()

    if offline:
        fallback = cache.latest(url)
        if fallback is None:
            raise FileNotFoundError(
                f"offline and nothing cached for {url}. Run once with "
                "offline=False, or point PLANT_CACHE at a populated cache."
            )
        _, text = fallback
        return text, hashlib.sha256(text.encode()).hexdigest()

    request = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT})
    with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310
        raw = response.read()
    text = raw.decode("utf-8-sig")
    cache.put(url, on, text)
    return text, hashlib.sha256(text.encode()).hexdigest()

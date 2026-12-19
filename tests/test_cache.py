"""The library cache: keyed by URL and date, atomic, and offline-capable.

No test here touches the network. The one that would is marked ``download``
and lives in ``test_cec.py``'s sibling world; everything about the cache's
behaviour can be established by writing into it directly.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pytest

from plant.sku.cache import LibraryCache, fetch_text

URL = "https://example.invalid/CEC%20Modules.csv"


def test_a_miss_is_none_and_a_hit_round_trips(tmp_path: Path):
    cache = LibraryCache(root=tmp_path)
    on = date(2026, 12, 19)
    assert cache.get(URL, on) is None

    cache.put(URL, on, "a,b\n1,2\n")
    assert cache.get(URL, on) == "a,b\n1,2\n"


def test_a_string_root_is_coerced(tmp_path: Path):
    """A string is the obvious thing to pass, and failing on it later is rude."""
    cache = LibraryCache(root=str(tmp_path))
    assert isinstance(cache.root, Path)
    cache.put(URL, date(2026, 1, 1), "x")
    assert cache.get(URL, date(2026, 1, 1)) == "x"


def test_different_dates_are_different_entries(tmp_path: Path):
    """An equipment list is a living file at a stable URL.

    So a refetch on a later date must not overwrite the earlier copy: that is
    what makes it possible to re-run last quarter's study against last
    quarter's list.
    """
    cache = LibraryCache(root=tmp_path)
    cache.put(URL, date(2026, 6, 1), "june")
    cache.put(URL, date(2026, 12, 1), "december")

    assert cache.get(URL, date(2026, 6, 1)) == "june"
    assert cache.get(URL, date(2026, 12, 1)) == "december"


def test_latest_returns_the_newest_copy_with_its_date(tmp_path: Path):
    cache = LibraryCache(root=tmp_path)
    cache.put(URL, date(2025, 3, 2), "old")
    cache.put(URL, date(2026, 11, 30), "new")

    found = cache.latest(URL)
    assert found is not None
    on, text = found
    assert on == date(2026, 11, 30)
    assert text == "new"


def test_latest_is_none_when_nothing_is_cached(tmp_path: Path):
    assert LibraryCache(root=tmp_path).latest(URL) is None


def test_two_urls_do_not_collide(tmp_path: Path):
    cache = LibraryCache(root=tmp_path)
    other = "https://example.invalid/CEC%20Inverters.csv"
    cache.put(URL, date(2026, 1, 1), "modules")
    cache.put(other, date(2026, 1, 1), "inverters")

    assert cache.get(URL, date(2026, 1, 1)) == "modules"
    assert cache.get(other, date(2026, 1, 1)) == "inverters"
    assert cache.latest(other) == (date(2026, 1, 1), "inverters")


def test_a_partial_write_cannot_be_read_as_a_hit(tmp_path: Path):
    """put() writes to a temporary name and renames, so this is a .tmp file."""
    cache = LibraryCache(root=tmp_path)
    on = date(2026, 1, 1)
    path = cache.path(URL, on)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.with_suffix(".tmp").write_text("half a fi")

    assert cache.get(URL, on) is None
    assert cache.latest(URL) is None


def test_offline_falls_back_to_the_newest_copy(tmp_path: Path):
    """CI mode: a test suite that needs someone else's repository to be up
    is not a test suite."""
    cache = LibraryCache(root=tmp_path)
    cache.put(URL, date(2026, 6, 1), "cached text")

    text, digest = fetch_text(URL, on=date(2026, 12, 19), cache=cache, offline=True)
    assert text == "cached text"
    assert len(digest) == 64


def test_offline_with_an_empty_cache_says_what_to_do(tmp_path: Path):
    with pytest.raises(FileNotFoundError, match="offline"):
        fetch_text(URL, on=date(2026, 12, 19), cache=LibraryCache(root=tmp_path), offline=True)


def test_an_exact_date_hit_is_preferred_to_the_fallback(tmp_path: Path):
    cache = LibraryCache(root=tmp_path)
    cache.put(URL, date(2026, 6, 1), "older")
    cache.put(URL, date(2026, 12, 19), "exact")

    text, _ = fetch_text(URL, on=date(2026, 12, 19), cache=cache, offline=True)
    assert text == "exact"


def test_the_digest_identifies_the_content(tmp_path: Path):
    """So that a disagreement between two runs can be traced to the file."""
    cache = LibraryCache(root=tmp_path)
    cache.put(URL, date(2026, 1, 1), "one")
    cache.put(URL, date(2026, 1, 2), "two")

    first, _ = fetch_text(URL, on=date(2026, 1, 1), cache=cache, offline=True)
    second, _ = fetch_text(URL, on=date(2026, 1, 2), cache=cache, offline=True)
    assert first != second

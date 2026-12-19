"""What crosses the boundary from ``hzrd``: daily rows for one site.

:class:`HazardForcing` is the contract. It holds a date axis, the physical met
variables every ``hzrd`` gold table carries, and whichever normalized hazard
indices were asked for — for **one** H3 cell, because a plant occupies one
site and a model that accepted a whole grid would have to decide which cell
the array is on, which is a siting question and not this module's.

Two things about the shape are load-bearing.

**It is daily, and the plant model is hourly.** ``hzrd`` publishes daily rows;
the electrical model runs on intervals of an hour or less. Converting between
them is :meth:`HazardForcing.broadcast`, and it is a method with a docstring
rather than a line of numpy inside a loop because the conversion is lossy in a
way that matters: a daily maximum temperature broadcast over 24 hours says the
site spent all night at its afternoon peak. What the broadcast is *for* is the
quantities where a day is the right resolution anyway — whether it rained,
whether it snowed, how many wet-dry cycles there were — and the module says so
rather than letting a caller discover it.

**Nothing here computes anything.** Reading, selecting a cell, aligning a date
axis, and nothing else. The physics is in :mod:`plant.hazard.performance` and
:mod:`plant.hazard.fragility`, and keeping the reader free of it is what makes
the reader testable against a four-row fixture.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from plant.hazard.perils import KEY_COLUMNS, MET_COLUMNS, PERILS, Peril

__all__ = ["HazardForcing", "read_gold_csv"]


@dataclass(frozen=True)
class HazardForcing:
    """Daily hazard and met forcing for one site.

    Parameters
    ----------
    dates:
        ``datetime64[D]``, strictly increasing, no gaps. A gap is rejected
        rather than interpolated: a soiling model integrates dry days, and a
        missing week read as a continuous dry spell would invent a loss.
    met:
        Physical variables by column name — see
        :data:`plant.hazard.perils.MET_COLUMNS`. Units are ``hzrd``'s:
        degrees Celsius, millimetres per day, per cent, metres per second.
    indices:
        Normalized hazard indices by peril. Roughly [0, 1] against a
        climatology, and *not* physical — see the note in
        :mod:`plant.hazard.perils`.
    cell:
        Which H3 cell these rows came from, carried so a result can say so.
    source:
        Where the rows came from, for provenance.
    """

    dates: np.ndarray
    met: dict[str, np.ndarray] = field(default_factory=dict)
    indices: dict[Peril, np.ndarray] = field(default_factory=dict)
    cell: str = ""
    source: str = ""

    def __post_init__(self) -> None:
        if self.dates.dtype != np.dtype("datetime64[D]"):
            raise TypeError(f"dates must be datetime64[D], not {self.dates.dtype}")
        if self.dates.size == 0:
            raise ValueError("no rows")
        steps = np.diff(self.dates).astype(int)
        if np.any(steps <= 0):
            raise ValueError("dates must be strictly increasing")
        if np.any(steps != 1):
            missing = int(np.sum(steps - 1))
            first = self.dates[int(np.argmax(steps != 1))]
            raise ValueError(
                f"{missing} day(s) missing from the series, the first after "
                f"{first}. Gaps are rejected rather than filled: a dry-spell "
                "integral over a gap invents a soiling loss that never happened."
            )
        for name, values in {**self.met}.items():
            if values.shape != self.dates.shape:
                raise ValueError(
                    f"met column {name!r} has {values.shape} values for "
                    f"{self.dates.shape} dates"
                )
        for peril, values in self.indices.items():
            if values.shape != self.dates.shape:
                raise ValueError(
                    f"index for {peril} has {values.shape} values for "
                    f"{self.dates.shape} dates"
                )

    def __len__(self) -> int:
        return int(self.dates.size)

    def require(self, *columns: str) -> tuple[np.ndarray, ...]:
        """Fetch met columns, naming what is missing and what is present.

        Called by every performance model on its own inputs, so that a
        forcing series read without ``precipitation`` fails where the
        soiling model is invoked rather than three frames deeper with a
        ``KeyError`` on a bare string.
        """
        missing = [c for c in columns if c not in self.met]
        if missing:
            raise KeyError(
                f"forcing is missing {missing}; it carries "
                f"{sorted(self.met)}. Read those columns from the gold table "
                "or pass them explicitly."
            )
        return tuple(self.met[c] for c in columns)

    def index(self, peril: Peril) -> np.ndarray:
        if peril not in self.indices:
            raise KeyError(
                f"no index for {peril}; this forcing carries "
                f"{sorted(str(p) for p in self.indices)}"
            )
        return self.indices[peril]

    def broadcast(self, per_day: int) -> dict[str, np.ndarray]:
        """Repeat every daily met value across ``per_day`` sub-intervals.

        Returns a plain mapping of column name to array, deliberately **not**
        a :class:`HazardForcing`: a date axis with each day repeated 24 times
        is not a date axis, and this class's whole contract is that its dates
        are daily, increasing and gap-free. Handing back something that
        violates its own invariant to save a type would be the kind of
        convenience that gets a gap check bypassed later.

        For aligning daily forcing with an hourly energy model. The result is
        not an hourly series in any physical sense: a daily maximum
        temperature repeated 24 times says the site spent the night at its
        afternoon peak, and a daily rainfall total repeated 24 times says it
        rained all day at the daily rate.

        Use it for the day-resolution quantities — did it rain, did it snow,
        how many wet-dry cycles — and take hourly temperature and wind from
        the weather series the energy model already has.
        :func:`plant.hazard.performance.check_consistency` is what to point
        at the two sources when they disagree about the same day.
        """
        if per_day < 1:
            raise ValueError("per_day must be at least 1")
        return {k: np.repeat(v, per_day) for k, v in self.met.items()}

    def slice_dates(self, start: str, end: str) -> HazardForcing:
        """Inclusive date window, for running one season."""
        lo, hi = np.datetime64(start, "D"), np.datetime64(end, "D")
        keep = (self.dates >= lo) & (self.dates <= hi)
        if not np.any(keep):
            raise ValueError(f"no rows between {start} and {end}")
        return HazardForcing(
            dates=self.dates[keep],
            met={k: v[keep] for k, v in self.met.items()},
            indices={k: v[keep] for k, v in self.indices.items()},
            cell=self.cell,
            source=self.source,
        )

    def describe(self) -> str:
        lines = [
            f"hazard forcing for cell {self.cell or '<unnamed>'}"
            f" from {self.source or '<unknown>'}",
            f"  {len(self):,} days, {self.dates[0]} to {self.dates[-1]}",
            f"  met: {', '.join(sorted(self.met))}" if self.met else "  met: none",
        ]
        if self.indices:
            lines.append(
                f"  indices: {', '.join(sorted(str(p) for p in self.indices))}"
            )
        return "\n".join(lines)


def read_gold_csv(
    path: str | Path,
    *,
    cell: str | None = None,
    peril: Peril | None = None,
    cell_column: str = "h3_index_res9",
) -> HazardForcing:
    """Read one ``hzrd`` gold table exported to CSV.

    Parameters
    ----------
    path:
        A CSV export of one hazard family's gold table. Delta and Parquet
        are ``hzrd``'s native formats and reading them would mean a
        dependency on ``pyarrow``; CSV is what crosses a boundary without
        one, and ``hzrd``'s own CLI can produce it.
    cell:
        Which H3 cell to keep. ``None`` is permitted only when the file
        contains exactly one, because silently averaging a grid into a site
        is the kind of convenience that produces a plausible wrong answer.
    peril:
        Which family this table belongs to. Needed because two families
        publish their index as a bare ``hazard_index``; see
        :func:`plant.hazard.perils.peril_for_column`.
    cell_column:
        Which key column identifies the cell. H3 resolution 9 is ``hzrd``'s
        working resolution — roughly 0.1 km², smaller than one inverter
        block — so a utility-scale plant spans many cells and picking one is
        a decision the caller has to make.

    Notes
    -----
    Rows with a missing or unparseable value in a requested column are kept
    as ``nan`` rather than dropped, because dropping them would put a gap in
    the date axis and the date axis rejects gaps. A forcing series full of
    ``nan`` is a visible problem; a series silently three days short is not.
    """
    path = Path(path)
    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"{path} has no rows")

    header = set(rows[0])
    if "date" not in header:
        raise ValueError(f"{path} has no 'date' column; columns are {sorted(header)}")

    if cell is None:
        present = {r.get(cell_column, "") for r in rows} if cell_column in header else {""}
        if len(present) > 1:
            raise ValueError(
                f"{path} covers {len(present)} cells in {cell_column!r}. Pass "
                "cell= to choose one: averaging a grid into a site would "
                "produce a plausible number for a place that does not exist."
            )
        cell = next(iter(present))
    else:
        rows = [r for r in rows if r.get(cell_column) == cell]
        if not rows:
            raise ValueError(f"{path} has no rows for {cell_column}={cell!r}")

    rows.sort(key=lambda r: r["date"])
    dates = np.array([np.datetime64(r["date"][:10], "D") for r in rows])

    def column(name: str) -> np.ndarray:
        out = np.full(len(rows), np.nan)
        for i, row in enumerate(rows):
            raw = (row.get(name) or "").strip()
            if raw:
                try:
                    out[i] = float(raw)
                except ValueError:
                    pass
        return out

    met = {name: column(name) for name in MET_COLUMNS if name in header}
    # Physical intermediates some performance models want, carried when the
    # table happens to have them.
    for extra in ("time_of_wetness", "snow_fraction", "wet_dry_cycles",
                  "wind_speed_gust_mps"):
        if extra in header:
            met[extra] = column(extra)

    indices: dict[Peril, np.ndarray] = {}
    if peril is not None:
        wanted = PERILS[peril].column
        if wanted in header:
            indices[peril] = column(wanted)
    else:
        for candidate, spec in PERILS.items():
            if spec.column in header and spec.column != "hazard_index":
                indices[candidate] = column(spec.column)

    unknown = header - set(KEY_COLUMNS) - set(met) - {
        PERILS[p].column for p in indices
    }
    del unknown  # read but not required; the schema carries far more than this

    return HazardForcing(
        dates=dates, met=met, indices=indices, cell=cell or "", source=str(path)
    )

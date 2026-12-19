"""The resolver: from a design intent to an actual part.

A design wants to say "a 2500 kVA MV transformer at 34.5 kV" and get back a
part with a real impedance, because the electrical model needs the impedance
and the economics need the loss. That is the whole job:

    >>> catalog.resolve(SKUClass.TRANSFORMER, primary_kv=34.5,
    ...                 prefer=Near("kva", 2500))      # doctest: +SKIP
    TransformerSKU(key='pad-2500-34.5-0.6', ...)

Three things about the design are deliberate.

**A failed lookup reports margins, not just failure.** When nothing matches,
:class:`NoMatch` says how many records each constraint admits on its own and
how many survive the constraints applied in order. The difference between
"the voltage constraint eliminated everything" and "nineteen parts match the
voltage and none of them match the rating" is the difference between a typo
and a design that needs a different part class, and a bare ``KeyError``
distinguishes neither. It is the same reasoning as the interconnection
screens reporting the margin on each screen rather than a pass/fail.

**Ties break on the key, always.** Two parts equally close to 2500 kVA must
resolve to the same one on every run and on every machine, or a study is not
reproducible. Ranking is therefore ``(objective, key)`` and never relies on
dictionary or file order.

**Staleness is reported, not enforced by default.** A resolver that refused
to return a 2018 inverter would be useless for reproducing a 2018 study.
``asof`` makes the resolver measure what it returned; ``require_fresh`` makes
it filter. The default is to answer and let the caller see the state, through
:meth:`Catalog.staleness_report`.

``require_fresh`` drops both :attr:`~plant.sku.records.Staleness.STALE` and
:attr:`~plant.sku.records.Staleness.UNDATED` records, and the second half of
that is the consequential one: it drops every module in the CEC list, because
that list carries no per-part dates at all. That is not a usability problem to
be softened by letting undated records through - it is the honest consequence
of asking for parts of known vintage from a source that does not record
vintage. The fix is to date the parts from somewhere else, not to loosen the
filter.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from datetime import date

from plant.sku.machinery import machine_records, stack_records, tracker_records
from plant.sku.passive import conductor_records, transformer_records
from plant.sku.records import DEFAULT_STALENESS, SKU, SKUClass, Staleness, StalenessPolicy
from plant.sku.switching import (
    breaker_records,
    fuse_records,
    instrument_transformer_records,
    recloser_records,
    relay_records,
)

__all__ = [
    "Constraint",
    "Exactly",
    "Between",
    "AtLeast",
    "AtMost",
    "OneOf",
    "Contains",
    "Objective",
    "Max",
    "Min",
    "Near",
    "NoMatch",
    "Catalog",
    "default_catalog",
]


# --------------------------------------------------------------------------
# Constraints
# --------------------------------------------------------------------------


class Constraint:
    """A predicate on one field of a record, with a description of itself.

    The description is not cosmetic: it is what :class:`NoMatch` prints, and
    a diagnostic that says ``kva: 0 of 8 records`` is useful only if it can
    also say what ``kva`` was asked for.
    """

    def matches(self, value: object) -> bool:  # pragma: no cover - interface
        raise NotImplementedError

    def describe(self) -> str:  # pragma: no cover - interface
        raise NotImplementedError


@dataclass(frozen=True)
class Exactly(Constraint):
    """Equality. Strings compare case-insensitively after stripping.

    Numbers compare with a relative tolerance, because a catalog records
    ``34.5`` and a caller writes ``34.5`` but a caller who computed the
    voltage from a ratio writes ``34.499999999999996``, and an exact float
    comparison would turn that into a failed lookup with no explanation.
    """

    value: object
    rtol: float = 1e-9

    def matches(self, value: object) -> bool:
        if isinstance(self.value, str) or isinstance(value, str):
            return str(value).strip().casefold() == str(self.value).strip().casefold()
        if isinstance(self.value, bool) or isinstance(value, bool):
            return bool(value) == bool(self.value)
        try:
            a, b = float(value), float(self.value)  # type: ignore[arg-type]
        except (TypeError, ValueError):
            return value == self.value
        return abs(a - b) <= self.rtol * max(abs(a), abs(b), 1.0)

    def describe(self) -> str:
        return f"== {self.value!r}"


@dataclass(frozen=True)
class Between(Constraint):
    """Inclusive range. A 2-tuple passed as a constraint becomes one of these."""

    lo: float
    hi: float

    def matches(self, value: object) -> bool:
        try:
            v = float(value)  # type: ignore[arg-type]
        except (TypeError, ValueError):
            return False
        return self.lo <= v <= self.hi

    def describe(self) -> str:
        return f"in [{self.lo:g}, {self.hi:g}]"


@dataclass(frozen=True)
class AtLeast(Constraint):
    """``>= bound``. The usual form for a rating that must cover a load."""

    bound: float

    def matches(self, value: object) -> bool:
        try:
            return float(value) >= self.bound  # type: ignore[arg-type]
        except (TypeError, ValueError):
            return False

    def describe(self) -> str:
        return f">= {self.bound:g}"


@dataclass(frozen=True)
class AtMost(Constraint):
    """``<= bound``. The usual form for a limit that must not be exceeded."""

    bound: float

    def matches(self, value: object) -> bool:
        try:
            return float(value) <= self.bound  # type: ignore[arg-type]
        except (TypeError, ValueError):
            return False

    def describe(self) -> str:
        return f"<= {self.bound:g}"


@dataclass(frozen=True)
class OneOf(Constraint):
    """Membership. Strings compare case-insensitively."""

    options: tuple[object, ...]

    def __init__(self, *options: object) -> None:
        object.__setattr__(self, "options", tuple(options))

    def matches(self, value: object) -> bool:
        return any(Exactly(option).matches(value) for option in self.options)

    def describe(self) -> str:
        return f"in {list(self.options)!r}"


@dataclass(frozen=True)
class Contains(Constraint):
    """Case-insensitive substring. For manufacturer and model searches."""

    needle: str

    def matches(self, value: object) -> bool:
        return self.needle.strip().casefold() in str(value).casefold()

    def describe(self) -> str:
        return f"contains {self.needle!r}"


#: What ``require_fresh`` keeps. Undated records are excluded along with
#: stale ones: "of known, recent vintage" is the question being asked, and an
#: undated part cannot answer it either way.
_CURRENT = frozenset({Staleness.FRESH, Staleness.AGING})


def _is_current(record: SKU, asof: date, policy: StalenessPolicy | None) -> bool:
    return record.staleness(asof, policy) in _CURRENT


def _as_constraint(value: object) -> Constraint:
    if isinstance(value, Constraint):
        return value
    if isinstance(value, tuple) and len(value) == 2 and not isinstance(value[0], str):
        return Between(float(value[0]), float(value[1]))
    return Exactly(value)


# --------------------------------------------------------------------------
# Ranking
# --------------------------------------------------------------------------


class Objective:
    """How to rank the records that survive the constraints.

    ``cost`` is minimized. Expressing everything as a cost rather than
    carrying a direction flag keeps the comparison in one place, which is
    where the tie-breaking rule has to live anyway.
    """

    field_name: str

    def cost(self, value: object) -> float:  # pragma: no cover - interface
        raise NotImplementedError

    def describe(self) -> str:  # pragma: no cover - interface
        raise NotImplementedError


@dataclass(frozen=True)
class Max(Objective):
    """Prefer the largest value of a field."""

    field_name: str

    def cost(self, value: object) -> float:
        return -float(value)  # type: ignore[arg-type]

    def describe(self) -> str:
        return f"maximize {self.field_name}"


@dataclass(frozen=True)
class Min(Objective):
    """Prefer the smallest value of a field."""

    field_name: str

    def cost(self, value: object) -> float:
        return float(value)  # type: ignore[arg-type]

    def describe(self) -> str:
        return f"minimize {self.field_name}"


@dataclass(frozen=True)
class Near(Objective):
    """Prefer the value closest to a target.

    Distance is relative, not absolute. Asking for 2500 kVA among parts
    rated 2000 and 3000 is a tie either way; asking for 2500 among 2400 and
    2700 should pick 2400, and on an absolute scale it does, but on a
    catalog spanning 500 kVA to 50 MVA an absolute distance makes every
    small part look equally good. Relative distance is scale-free, which is
    the property a catalog that spans two orders of magnitude needs.
    """

    field_name: str
    target: float

    def cost(self, value: object) -> float:
        v = float(value)  # type: ignore[arg-type]
        return abs(v - self.target) / max(abs(self.target), 1e-12)

    def describe(self) -> str:
        return f"{self.field_name} near {self.target:g}"


# --------------------------------------------------------------------------
# The catalog
# --------------------------------------------------------------------------


class NoMatch(LookupError):
    """Raised when nothing satisfies the constraints, with the margins.

    Attributes
    ----------
    sku_class:
        What was being looked for.
    per_constraint:
        ``field -> (admitted, population)`` for each constraint evaluated on
        its own against the whole class.
    cumulative:
        ``field -> survivors`` with the constraints applied in the order
        they were given, so the one that emptied the set is visible.
    """

    def __init__(
        self,
        sku_class: SKUClass,
        per_constraint: dict[str, tuple[int, int]],
        cumulative: dict[str, int],
        population: int,
    ) -> None:
        self.sku_class = sku_class
        self.per_constraint = per_constraint
        self.cumulative = cumulative
        self.population = population
        super().__init__(self._message())

    def _message(self) -> str:
        lines = [
            f"no {self.sku_class} matches, out of {self.population:,} in the catalog:"
        ]
        for name, (admitted, population) in self.per_constraint.items():
            surviving = self.cumulative.get(name, 0)
            lines.append(
                f"  {name}: {admitted:,} of {population:,} alone, "
                f"{surviving:,} cumulative"
            )
        empties = [n for n, s in self.cumulative.items() if s == 0]
        if empties:
            lines.append(f"  first constraint to empty the set: {empties[0]}")
        return "\n".join(lines)


@dataclass
class Catalog:
    """Parts, indexed by class and key.

    Not a database. The whole catalog is a few tens of thousands of frozen
    dataclasses, which is small enough to hold and scan, and the honesty of
    a linear scan with a reported margin beats the speed of an index whose
    staleness nobody checks.
    """

    records: dict[SKUClass, dict[str, SKU]] = field(default_factory=dict)

    def add(self, records: Iterable[SKU]) -> Catalog:
        """Add records. Returns ``self`` so loads can chain.

        A duplicate key within a class raises rather than overwriting. The
        CEC lists contain near-duplicate names - the same inverter at three AC
        voltages, distinguished by a ``{208V}`` suffix - and those are
        genuinely different keys. An exact collision means two sources
        disagree about what a key means, and silently keeping the last one
        read makes the answer depend on load order.

        Collisions *within* one source are resolved earlier, at ingestion:
        see :func:`plant.sku.cec._dedupe`, which handles the 36 module names
        the CEC lists twice under different parameter fits. By the time
        records reach here they are already unique within their library, so a
        collision at this point means two libraries, or a library loaded
        twice.
        """
        for record in records:
            bucket = self.records.setdefault(record.sku_class, {})
            if record.key in bucket:
                raise ValueError(
                    f"duplicate {record.sku_class} key {record.key!r}: already loaded "
                    f"from {bucket[record.key].provenance.source!r}, now offered by "
                    f"{record.provenance.source!r}"
                )
            bucket[record.key] = record
        return self

    def __len__(self) -> int:
        return sum(len(bucket) for bucket in self.records.values())

    def classes(self) -> tuple[SKUClass, ...]:
        return tuple(sorted(self.records, key=str))

    def all(self, sku_class: SKUClass) -> tuple[SKU, ...]:
        """Every record of a class, in key order."""
        bucket = self.records.get(sku_class, {})
        return tuple(bucket[k] for k in sorted(bucket))

    def get(self, sku_class: SKUClass, key: str) -> SKU:
        try:
            return self.records[sku_class][key]
        except KeyError as exc:
            raise NoMatch(sku_class, {"key": (0, len(self.all(sku_class)))}, {"key": 0},
                          len(self.all(sku_class))) from exc

    def resolve_all(
        self,
        sku_class: SKUClass,
        *,
        prefer: Objective | None = None,
        asof: date | None = None,
        require_fresh: bool = False,
        policy: StalenessPolicy | None = None,
        limit: int | None = None,
        **constraints: object,
    ) -> tuple[SKU, ...]:
        """Every matching record, best first. Empty tuple rather than raising.

        Parameters
        ----------
        prefer:
            An :class:`Objective`. Without one, results come back in key
            order, which is deterministic but arbitrary.
        asof, require_fresh, policy:
            ``require_fresh`` drops records that are
            :attr:`~plant.sku.records.Staleness.STALE` or
            :attr:`~plant.sku.records.Staleness.UNDATED` as of ``asof``, which
            then becomes required. See the module docstring for why this is
            off by default and for what it does to the CEC module list.
        limit:
            Truncate the ranked result.
        """
        population = self.all(sku_class)
        if require_fresh and asof is None:
            raise ValueError("require_fresh needs an asof date to measure staleness from")

        predicates = {name: _as_constraint(value) for name, value in constraints.items()}
        self._check_fields(sku_class, predicates, prefer, population)

        survivors = [
            record
            for record in population
            if all(
                predicate.matches(getattr(record, name))
                for name, predicate in predicates.items()
            )
        ]
        if require_fresh and asof is not None:
            survivors = [r for r in survivors if _is_current(r, asof, policy)]

        if prefer is not None:
            key: Callable[[SKU], tuple[float, str]] = lambda r: (  # noqa: E731
                prefer.cost(getattr(r, prefer.field_name)),
                r.key,
            )
            survivors.sort(key=key)

        return tuple(survivors[:limit] if limit is not None else survivors)

    def resolve(
        self,
        sku_class: SKUClass,
        *,
        prefer: Objective | None = None,
        asof: date | None = None,
        require_fresh: bool = False,
        policy: StalenessPolicy | None = None,
        **constraints: object,
    ) -> SKU:
        """The single best match, or :class:`NoMatch` with the margins."""
        matches = self.resolve_all(
            sku_class,
            prefer=prefer,
            asof=asof,
            require_fresh=require_fresh,
            policy=policy,
            limit=1,
            **constraints,
        )
        if matches:
            return matches[0]
        raise self._diagnose(sku_class, constraints, asof, require_fresh, policy)

    # ----------------------------------------------------------------
    # Diagnostics
    # ----------------------------------------------------------------

    def _check_fields(
        self,
        sku_class: SKUClass,
        predicates: dict[str, Constraint],
        prefer: Objective | None,
        population: Sequence[SKU],
    ) -> None:
        """Fail on a field name the class does not have, naming the alternatives.

        A typo in a constraint name would otherwise be an ``AttributeError``
        from inside a comprehension, or - worse, if the records were dicts -
        a constraint that silently matches nothing and reads as "no such
        part exists".
        """
        if not population:
            return
        available = sorted(vars(population[0]))
        wanted = list(predicates) + ([prefer.field_name] if prefer else [])
        unknown = [name for name in wanted if not hasattr(population[0], name)]
        if unknown:
            raise AttributeError(
                f"{sku_class} has no field(s) {unknown}. Available: {available}"
            )

    def _diagnose(
        self,
        sku_class: SKUClass,
        constraints: dict[str, object],
        asof: date | None,
        require_fresh: bool,
        policy: StalenessPolicy | None,
    ) -> NoMatch:
        population = self.all(sku_class)
        predicates = {name: _as_constraint(value) for name, value in constraints.items()}

        per_constraint: dict[str, tuple[int, int]] = {}
        cumulative: dict[str, int] = {}
        running = list(population)
        for name, predicate in predicates.items():
            alone = sum(1 for r in population if predicate.matches(getattr(r, name)))
            per_constraint[f"{name} {predicate.describe()}"] = (alone, len(population))
            running = [r for r in running if predicate.matches(getattr(r, name))]
            cumulative[f"{name} {predicate.describe()}"] = len(running)

        if require_fresh and asof is not None:
            fresh = [r for r in running if _is_current(r, asof, policy)]
            label = f"require_fresh as of {asof.isoformat()}"
            per_constraint[label] = (len(fresh), len(running))
            cumulative[label] = len(fresh)

        return NoMatch(sku_class, per_constraint, cumulative, len(population))

    # ----------------------------------------------------------------
    # Reporting
    # ----------------------------------------------------------------

    def staleness_report(
        self, asof: date, policies: dict[SKUClass, StalenessPolicy] | None = None
    ) -> dict[SKUClass, dict[Staleness, int]]:
        """How much of each class is fresh, aging and stale as of ``asof``.

        This is the number that decides whether a catalog needs re-ingesting,
        and it is a report rather than a warning because the answer is
        usually "most of the inverter list is stale", which is a fact about
        the CEC list and not something a run should be blocked on.
        """
        policies = policies or DEFAULT_STALENESS
        out: dict[SKUClass, dict[Staleness, int]] = {}
        for sku_class, bucket in self.records.items():
            counts = dict.fromkeys(Staleness, 0)
            for record in bucket.values():
                counts[record.staleness(asof, policies.get(sku_class))] += 1
            out[sku_class] = counts
        return out


def default_catalog() -> Catalog:
    """Every table that ships with the package. No network, no cache.

    Transformers, conductor, breakers, reclosers, fuses, relays, instrument
    transformers, trackers, rotating machinery and electrochemical stacks —
    the classes with no public list, assembled from the standards and from
    published performance ranges and every one of them marked
    representative.

    The CEC module and inverter lists are **not** here. They are fetched, not
    shipped, so a catalog with modules in it has to be built explicitly with
    :func:`plant.sku.cec.load_modules`. That asymmetry is deliberate: it
    makes "where did this module come from" a question with an answer in the
    calling code rather than a default nobody looked at.
    """
    return (
        Catalog()
        .add(transformer_records())
        .add(conductor_records())
        .add(breaker_records())
        .add(recloser_records())
        .add(fuse_records())
        .add(relay_records())
        .add(instrument_transformer_records())
        .add(tracker_records())
        .add(machine_records())
        .add(stack_records())
    )

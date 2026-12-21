"""What the interconnection requirements actually make you buy.

Passing every screen means no study is required. It does not mean the
interconnection is free, and for a transmission connection the equipment is
usually the larger number by an order of magnitude. This module is the part
that turns requirements into parts: each item carries **what required it**, so
a reviewer can argue with the requirement rather than with a total.

Three paths, and they are different projects rather than different sizes of
the same project:

**Direct site interconnection.** Behind one customer's meter, or at a
dedicated service. No network upgrade, no utility protection to coordinate
with, and often no revenue metering at all because the energy never crosses a
settlement boundary. The economics are avoided retail rate, not a market
price. The cheapest path by a wide margin and the one with the smallest
addressable market.

**Distribution interconnection.** FERC fast track, Rule 21 or a state
analogue. The plant has to coordinate with utility protection that already
exists, and the equipment is driven by *which screens it failed*: a grounding
transformer if the configuration screen failed, direct transfer trip if
anti-islanding cannot be demonstrated, voltage regulation if the rise screen
failed, a dedicated transformer if the point is on a network secondary.

**Transmission interconnection.** The large-generator path. A switchyard, and
the breaker count follows the **bus configuration** rather than the plant
size: a ring bus needs one breaker per position and a breaker-and-a-half
scheme needs one and a half per circuit, which at 245 kV is a $400,000
difference per position. Redundant protection — two independent relay systems
with two communications paths — is standard rather than optional, and the
network upgrades the study assigns are not modelled here at all because they
are a property of the system rather than of the plant.

**On lead time.** Carried next to every cost and rolled up separately,
because for the high-voltage items it is the binding constraint. A 245 kV
breaker at 78 weeks and a 100 MVA step-up at 120 weeks decide a project
schedule in a way their prices do not, and a bill of materials that reports
only money is answering the easier question.

**What this is not.** It is not an estimate. Every price is a representative
budgetary figure with a year and a source attached, the installed-versus-
equipment distinction is tracked but the installation factors are themselves
assumptions, and no allowance is made for site civil work, land, or the
interconnection study and application fees. See
:meth:`BillOfMaterials.caveats`.

References
----------
FERC Order No. 2003 and the Large Generator Interconnection Procedures, for
the transmission path.

IEEE Std C37.2-2008 for the device numbers the protection requirements are
written in.

IEEE Std 1547-2018, clause 6, for the interconnection protection functions
and the conditions under which transfer trip substitutes for passive
anti-islanding.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum

from plant.electrical.sizing import Check
from plant.interconnect.fault import PointOfInterconnection
from plant.sku.records import SKU, Confidence, SKUClass
from plant.sku.resolve import AtLeast, Between, Catalog, Min, NoMatch

__all__ = [
    "InterconnectionPath",
    "BusConfiguration",
    "Requirement",
    "BillOfMaterials",
    "BREAKERS_PER_POSITION",
    "requirements",
    "resolve_bill",
]


class InterconnectionPath(StrEnum):
    """Which process the interconnection goes through."""

    DIRECT = "direct site"
    DISTRIBUTION = "distribution"
    TRANSMISSION = "transmission"


class BusConfiguration(StrEnum):
    """Switchyard arrangement, which sets the breaker count.

    The single largest equipment decision on a transmission interconnection
    and the one least related to the plant: a ring bus and a
    breaker-and-a-half scheme serving the same plant differ by half a breaker
    position per circuit, which at 245 kV is around $200,000 before the
    associated disconnects, structures and relaying.
    """

    RADIAL_TAP = "radial tap"
    """One breaker. Cheapest, and a fault on the line takes the plant off."""

    RING_BUS = "ring bus"
    """One breaker per position. Any single breaker can be maintained
    without losing a circuit, which is why it is the common choice for a
    four-position generation switchyard."""

    BREAKER_AND_A_HALF = "breaker and a half"
    """Three breakers per two circuits. Standard at 345 kV and above, where
    losing a circuit for maintenance is not acceptable."""

    DOUBLE_BREAKER = "double breaker double bus"
    """Two per circuit. The most robust and the most expensive."""


#: Breakers required per connected circuit, by configuration.
BREAKERS_PER_POSITION: dict[BusConfiguration, float] = {
    BusConfiguration.RADIAL_TAP: 1.0,
    BusConfiguration.RING_BUS: 1.0,
    BusConfiguration.BREAKER_AND_A_HALF: 1.5,
    BusConfiguration.DOUBLE_BREAKER: 2.0,
}


@dataclass(frozen=True)
class Requirement:
    """One thing the interconnection requires, and what required it.

    Parameters
    ----------
    item:
        Short description.
    sku_class:
        Which part class satisfies it, or ``None`` for an item the SKU
        database does not yet cover — civil work, a line extension, a
        synchronous condenser. Those are carried with a stated cost and
        flagged, rather than dropped, because dropping them is how a bill of
        materials comes out confident and low.
    constraints:
        Passed to :meth:`~plant.sku.resolve.Catalog.resolve` to find the
        part. **Constraints filter; they do not rank.**
    prefer:
        An :class:`~plant.sku.resolve.Objective` for ranking what survives
        the constraints. Separate from ``constraints`` because the resolver
        treats an objective passed as a constraint as an equality test
        against the objective object itself, which matches nothing and
        resolves to no part - a failure mode this module hit on its first
        run, where the step-up transformer silently priced at zero.
    quantity:
        May be fractional for breaker positions, which is how a
        breaker-and-a-half scheme is costed.
    driver:
        **What required this.** A screen name, a standard clause, or a
        utility practice. The field that makes a bill of materials arguable
        rather than a total: a reviewer who disagrees with an item can
        disagree with the requirement that produced it.
    optional:
        ``True`` where the requirement is conditional on something the model
        does not know — a utility's judgement, a study outcome — and the item
        is included so the number is not quietly optimistic.
    """

    item: str
    driver: str
    sku_class: SKUClass | None = None
    constraints: dict = field(default_factory=dict)
    prefer: object | None = None
    quantity: float = 1.0
    fallback_cost_usd: float = 0.0
    fallback_lead_weeks: float = 0.0
    optional: bool = False


@dataclass(frozen=True)
class LineItem:
    """A resolved requirement: the part, the count, the money and the time.

    ``unit_cost_usd`` is the band evaluated at the bill's chosen position;
    ``band`` is the band itself, so a reader can see how wide the number is
    rather than only what it came out as.
    """

    requirement: Requirement
    sku: SKU | None
    unit_cost_usd: float
    lead_time_weeks: float
    note: str = ""
    band: object | None = None

    @property
    def total_cost_usd(self) -> float:
        return self.unit_cost_usd * self.requirement.quantity

    @property
    def priced_from_part(self) -> bool:
        return self.sku is not None and self.sku.cost is not None


@dataclass(frozen=True)
class BillOfMaterials:
    """Everything the interconnection requires, with its cost and its clock.

    Two totals, because they answer different questions. The money decides
    whether the project clears its hurdle rate; the **longest lead time**
    decides whether it can be built in time to meet an interconnection
    agreement's in-service date, and missing that date usually means losing
    the queue position.
    """

    path: InterconnectionPath
    items: tuple[LineItem, ...]
    voltage_kv: float
    plant_mw: float

    cost_position: float = 0.5

    @property
    def total_cost_usd(self) -> float:
        return sum(item.total_cost_usd for item in self.items)

    def total_at(self, position: float) -> float:
        """The whole bill re-evaluated at one position across every band.

        The right way to build a pessimistic case: move every part together
        rather than taking the high end of whichever item somebody happens
        to be worried about. Items with no band move with their fallback,
        which does not move at all — so a bill with many placeholders has a
        narrower apparent range than it deserves, and
        :attr:`unpriced_items` is what says so.
        """
        total = 0.0
        for item in self.items:
            if item.band is None:
                total += item.total_cost_usd
                continue
            unit = item.band.at(position)
            # Reapply the per-unit scaling the resolver did.
            if item.unit_cost_usd and item.band.mid:
                unit *= item.unit_cost_usd / item.band.at(self.cost_position)
            total += unit * item.requirement.quantity
        return total

    @property
    def confidence(self) -> Confidence:
        """The weakest confidence among the priced items.

        One indicative line makes the whole total indicative. Averaging would
        let nine quoted items launder one guess, which is exactly how a
        capital estimate acquires a precision none of its inputs had. Returns
        the weakest level, or ``INDICATIVE`` if nothing is priced from a part
        at all.
        """
        order = list(Confidence)
        worst = Confidence.INDICATIVE
        for item in self.items:
            if item.band is None:
                continue
            if order.index(item.band.confidence) > order.index(worst):
                worst = item.band.confidence
        return worst

    @property
    def cost_range_usd(self) -> tuple[float, float]:
        """Low and high totals, with every band moved together."""
        return self.total_at(0.0), self.total_at(1.0)

    @property
    def cost_half_width(self) -> float:
        """The plus-or-minus figure for the bill as a whole.

        A capital estimate assembled from parts each carrying a +/-25% band
        does not become precise by being summed, and this is the number that
        says so.
        """
        low, high = self.cost_range_usd
        mid = self.total_cost_usd
        return (high - low) / (2.0 * mid) if mid > 0 else float("inf")

    @property
    def cost_per_kw(self) -> float:
        return self.total_cost_usd / (self.plant_mw * 1000.0) if self.plant_mw else 0.0

    @property
    def longest_lead(self) -> LineItem | None:
        """The item that sets the schedule, which is rarely the costliest."""
        if not self.items:
            return None
        return max(self.items, key=lambda i: i.lead_time_weeks)

    @property
    def unpriced_items(self) -> tuple[LineItem, ...]:
        """Items with no part behind the price.

        Reported because they are where the estimate is weakest, and a total
        that does not say which of its lines came from a catalogue and which
        from a placeholder is overstating what it knows.
        """
        return tuple(i for i in self.items if not i.priced_from_part)

    @property
    def conditional_cost_usd(self) -> float:
        """How much of the total depends on a condition the model cannot check."""
        return sum(i.total_cost_usd for i in self.items if i.requirement.optional)

    def caveats(self) -> tuple[str, ...]:
        unpriced = self.unpriced_items
        notes = [
            "Representative budgetary pricing, not an estimate. Every unit price "
            "carries its own year and source; see each part's Cost.",
            "Equipment scope only. Installation, site civil work, land, "
            "engineering, and application and study fees are not included, and "
            "for a transmission switchyard those roughly double the number.",
            "Network upgrades assigned by the interconnection study are not "
            "modelled: they are a property of the system rather than of the "
            "plant, and no amount of plant data predicts them.",
        ]
        if unpriced:
            notes.append(
                f"{len(unpriced)} of {len(self.items)} line items are placeholders "
                "with no part behind them: "
                + ", ".join(i.requirement.item for i in unpriced)
            )
        if self.conditional_cost_usd:
            notes.append(
                f"${self.conditional_cost_usd:,.0f} of the total is conditional on "
                "a utility judgement or a study outcome the model cannot check."
            )
        return tuple(notes)

    def report(self) -> str:
        head = (
            f"{self.path} interconnection at {self.voltage_kv:g} kV for "
            f"{self.plant_mw:,.1f} MW"
        )
        lines = [head, "=" * len(head), ""]
        for item in sorted(self.items, key=lambda i: -i.total_cost_usd):
            marker = "?" if item.requirement.optional else " "
            part = item.sku.key if item.sku is not None else "(no part)"
            lines.append(
                f"{marker} {item.requirement.item:<34} {item.requirement.quantity:>5.1f} "
                f"x ${item.unit_cost_usd:>10,.0f}  = ${item.total_cost_usd:>12,.0f}  "
                f"{item.lead_time_weeks:>3.0f}w  {part}"
            )
            lines.append(f"    driver: {item.requirement.driver}")
        lines.append("")
        low, high = self.cost_range_usd
        lines.append(
            f"  total ${self.total_cost_usd:,.0f} "
            f"(${self.cost_per_kw:,.0f}/kW of plant)"
        )
        lines.append(
            f"  across the cost bands: ${low:,.0f} to ${high:,.0f} "
            f"(+/-{100 * self.cost_half_width:.0f}%)"
        )
        longest = self.longest_lead
        if longest is not None:
            lines.append(
                f"  schedule set by {longest.requirement.item} at "
                f"{longest.lead_time_weeks:.0f} weeks, the high end of its band"
            )
        lines.append("")
        lines.extend(f"  caveat: {c}" for c in self.caveats())
        return "\n".join(lines)


# --------------------------------------------------------------------------
# What each path requires
# --------------------------------------------------------------------------


def _within(value: float, fraction: float):
    """A relative band, for matching a nominal voltage to a part's class.

    A 230 kV point and a part labelled 230 kV agree exactly; a 34.5 kV point
    and a part labelled 34.5 kV likewise. What this absorbs is the case where
    a study carries 230 and the catalogue carries 245 - the same class under
    two conventions - without letting a 345 kV unit through.
    """
    return Between(value * (1.0 - fraction), value * (1.0 + fraction))


def requirements(
    path: InterconnectionPath,
    *,
    plant_mw: float,
    poi: PointOfInterconnection,
    screens: tuple[Check, ...] = (),
    bus_configuration: BusConfiguration = BusConfiguration.RING_BUS,
    circuits: int = 1,
    anti_islanding_demonstrable: bool = True,
    redundant_protection: bool | None = None,
    line_extension_km: float = 0.0,
) -> tuple[Requirement, ...]:
    """The equipment list implied by a path and a set of screen results.

    Parameters
    ----------
    screens:
        Results from :func:`plant.interconnect.screens.run_screens`. **Failed
        screens add equipment**, which is the mechanism this function exists
        to express: a failed grounding screen buys a grounding transformer, a
        failed voltage-rise screen buys regulation, a failed system-strength
        screen buys a synchronous condenser. Pass an empty tuple to get the
        base list for the path.
    anti_islanding_demonstrable:
        Whether passive anti-islanding can be shown to work at this point.
        When it cannot — which is the usual answer once penetration is high
        or the circuit has multiple generators — the utility requires direct
        transfer trip, which is two communications paths and relaying at both
        ends and is frequently the largest single item on a distribution
        interconnection.
    redundant_protection:
        Two independent protection systems. Defaults to ``True`` for a
        transmission connection, where it is standard, and ``False``
        otherwise.
    """
    if redundant_protection is None:
        redundant_protection = path is InterconnectionPath.TRANSMISSION

    # A behind-the-meter connection is not subject to the utility's
    # fast-track screens, so a failed screen cannot buy it anything. Letting
    # the results through anyway put a utility switchgear allowance on a
    # direct site connection, which is somebody else's system.
    failed = (
        set()
        if path is InterconnectionPath.DIRECT
        else {c.name for c in screens if not c.passed}
    )
    items: list[Requirement] = []

    # ---- the step-up, which every path needs ------------------------
    items.append(
        Requirement(
            item="step-up transformer",
            driver="every path: the plant does not generate at the POI voltage",
            sku_class=SKUClass.TRANSFORMER,
            # Voltage filters and rating ranks: a step-up has to be at the
            # POI voltage and should be the smallest unit that covers the
            # plant, not the largest in the catalogue.
            constraints={
                "primary_kv": _within(poi.voltage_kv, 0.15),
                # Against the forced-cooling rating, which is what a step-up
                # is loaded to: a 100/133 MVA unit carries 133 with its fans on.
                "max_kva": AtLeast(plant_mw * 1000.0 / 0.95),
            },
            prefer=Min("kva"),
        )
    )

    # ---- protection and metering ------------------------------------
    if path is InterconnectionPath.DIRECT:
        items.append(
            Requirement(
                item="protective relay",
                driver="owner's equipment protection; no utility coordination",
                sku_class=SKUClass.RELAY,
                constraints={"model": "feeder overcurrent"},
            )
        )
    else:
        elements_needed = (25, 27, 32, 59, 81)
        items.append(
            Requirement(
                item="interconnection relay",
                driver=(
                    "IEEE 1547 clause 6: voltage and frequency trip, "
                    "directional power, synchronism check "
                    f"(elements {elements_needed})"
                ),
                sku_class=SKUClass.RELAY,
                constraints={"model": "interconnection protection"},
                quantity=2.0 if redundant_protection else 1.0,
            )
        )
        items.append(
            Requirement(
                item="revenue metering CT",
                driver="settlement-grade metering at the point of delivery",
                sku_class=SKUClass.INSTRUMENT_TRANSFORMER,
                constraints={"revenue_grade": True, "kind": "current"},
                quantity=3.0,
            )
        )
        items.append(
            Requirement(
                item="revenue metering VT",
                driver="settlement-grade metering at the point of delivery",
                sku_class=SKUClass.INSTRUMENT_TRANSFORMER,
                constraints={"revenue_grade": True, "kind": "voltage"},
                quantity=3.0,
            )
        )
        items.append(
            Requirement(
                item="protection CT",
                driver=(
                    "a metering CT saturates at twice rated current and cannot "
                    "reproduce a fault; protection needs its own"
                ),
                sku_class=SKUClass.INSTRUMENT_TRANSFORMER,
                constraints={"revenue_grade": False, "kind": "current"},
                quantity=3.0 * (2.0 if redundant_protection else 1.0),
            )
        )

    # ---- switching, which is where the paths diverge most -------------
    if path is InterconnectionPath.DIRECT:
        items.append(
            Requirement(
                item="main breaker",
                driver="isolation and fault interruption at the service",
                sku_class=SKUClass.BREAKER,
                constraints={
                    "voltage_class_kv": AtLeast(poi.voltage_kv),
                    "interrupting_ka": AtLeast(poi.utility_fault_ka * 1.25),
                },
                # The cheapest breaker that clears both bars, not the biggest.
                prefer=Min("voltage_class_kv"),
            )
        )
    elif path is InterconnectionPath.DISTRIBUTION:
        items.append(
            Requirement(
                item="point of common coupling breaker",
                driver="utility requirement for a visible, gang-operated device",
                sku_class=SKUClass.BREAKER,
                constraints={
                    "voltage_class_kv": AtLeast(poi.voltage_kv),
                    "interrupting_ka": AtLeast(poi.utility_fault_ka * 1.25),
                },
                prefer=Min("voltage_class_kv"),
            )
        )
        items.append(
            Requirement(
                item="utility recloser with fast curve blocked",
                driver=(
                    "reclosing into an energized island damages machines, so "
                    "the utility blocks the fast curve once a generator is "
                    "downstream"
                ),
                sku_class=SKUClass.RECLOSER,
                constraints={"fast_operations": 0},
            )
        )
    else:
        positions = BREAKERS_PER_POSITION[bus_configuration] * circuits
        items.append(
            Requirement(
                item=f"{bus_configuration} breaker positions",
                driver=(
                    f"{bus_configuration}: "
                    f"{BREAKERS_PER_POSITION[bus_configuration]:g} breakers per "
                    "circuit, a switchyard decision rather than a plant one"
                ),
                sku_class=SKUClass.BREAKER,
                constraints={
                    "voltage_class_kv": AtLeast(poi.voltage_kv),
                    "interrupting_ka": AtLeast(poi.utility_fault_ka * 1.25),
                },
                prefer=Min("voltage_class_kv"),
                quantity=positions,
            )
        )
        items.append(
            Requirement(
                item="switchyard structures and disconnects",
                driver="every breaker position needs isolation on both sides",
                fallback_cost_usd=85_000.0 * positions,
                fallback_lead_weeks=36.0,
            )
        )
        items.append(
            Requirement(
                item="SCADA RTU and control building",
                driver=(
                    "the transmission operator requires telemetry and remote "
                    "control of the POI breaker"
                ),
                fallback_cost_usd=450_000.0,
                fallback_lead_weeks=40.0,
            )
        )
        items.append(
            Requirement(
                item="redundant communications paths",
                driver=(
                    "line protection and transfer trip both require two "
                    "independent paths; a single path is a single point of "
                    "failure the operator will not accept"
                ),
                fallback_cost_usd=320_000.0,
                fallback_lead_weeks=52.0,
            )
        )

    # ---- what the failed screens buy ----------------------------------
    if "transformer grounding" in failed:
        items.append(
            Requirement(
                item="grounding transformer",
                driver=(
                    "FAILED transformer grounding screen: an ungrounded source "
                    "on an effectively grounded circuit produces 1.73 pu on the "
                    "unfaulted phases when the utility breaker opens"
                ),
                sku_class=SKUClass.TRANSFORMER,
                constraints={
                "primary_kv": _within(poi.voltage_kv, 0.15),
            },
                prefer=Min("kva"),
            )
        )
    if "steady-state voltage rise" in failed:
        items.append(
            Requirement(
                item="voltage regulation equipment",
                driver=(
                    "FAILED voltage rise screen: the point leaves ANSI C84.1 "
                    "Range A at minimum load, and absorbing vars costs energy "
                    "every hour the plant runs"
                ),
                fallback_cost_usd=180_000.0,
                fallback_lead_weeks=30.0,
            )
        )
    if "system strength (SCR)" in failed:
        items.append(
            Requirement(
                item="synchronous condenser",
                driver=(
                    "FAILED system strength screen: an inverter-based plant "
                    "below an SCR of 3 may not hold voltage stably, and the "
                    "remedy is rotating mass or grid-forming control"
                ),
                fallback_cost_usd=plant_mw * 1000.0 * 120.0,
                fallback_lead_weeks=78.0,
                optional=True,
            )
        )
    if "network secondary" in failed:
        items.append(
            Requirement(
                item="dedicated transformer off the network",
                driver=(
                    "FAILED network secondary screen: export trips the network "
                    "protectors, so the plant needs its own service from the "
                    "primary"
                ),
                sku_class=SKUClass.TRANSFORMER,
                constraints={
                    "primary_kv": _within(poi.voltage_kv, 0.15),
                    "max_kva": AtLeast(plant_mw * 1000.0 / 0.95),
                },
                prefer=Min("kva"),
            )
        )
    if "fault contribution" in failed or "line section stiffness" in failed:
        items.append(
            Requirement(
                item="utility switchgear replacement allowance",
                driver=(
                    "FAILED fault screen: the plant raises circuit fault duty "
                    "past what existing switchgear is rated for; the quantity "
                    "is whatever the study finds and is assigned to the plant"
                ),
                fallback_cost_usd=0.0,
                fallback_lead_weeks=60.0,
                optional=True,
            )
        )

    # ---- anti-islanding -----------------------------------------------
    if path is not InterconnectionPath.DIRECT and not anti_islanding_demonstrable:
        items.append(
            Requirement(
                item="direct transfer trip scheme",
                driver=(
                    "passive anti-islanding cannot be demonstrated at this "
                    "point, so IEEE 1547 permits the utility to require "
                    "transfer trip: relaying at both ends and two "
                    "communications paths"
                ),
                fallback_cost_usd=275_000.0,
                fallback_lead_weeks=44.0,
            )
        )

    if line_extension_km > 0:
        items.append(
            Requirement(
                item=f"line extension, {line_extension_km:g} km",
                driver="the point of interconnection is not at the plant",
                fallback_cost_usd=line_extension_km * 420_000.0,
                fallback_lead_weeks=48.0,
            )
        )

    return tuple(items)


def resolve_bill(
    path: InterconnectionPath,
    reqs: tuple[Requirement, ...],
    catalog: Catalog,
    *,
    plant_mw: float,
    voltage_kv: float,
    cost_position: float = 0.5,
) -> BillOfMaterials:
    """Resolve requirements against the catalog into a priced bill.

    A requirement whose part cannot be resolved is **kept** as a line item
    with its fallback price and a note saying why, rather than dropped.
    Dropping it is how a bill of materials comes out confident and low, and
    the note is what tells a reader which lines to distrust.

    ``cost_position`` picks where in each part's cost band to evaluate: 0 is
    every low end, 0.5 every midpoint, 1 every high end. It applies to the
    whole bill at once, because a pessimistic case built by moving one item
    is not a pessimistic case.
    """
    items: list[LineItem] = []
    for requirement in reqs:
        sku: SKU | None = None
        note = ""
        if requirement.sku_class is not None:
            try:
                sku = catalog.resolve(
                    requirement.sku_class,
                    prefer=requirement.prefer,
                    **requirement.constraints,
                )
            except (NoMatch, AttributeError) as exc:
                note = (
                    f"no part in the catalog satisfies this requirement "
                    f"({type(exc).__name__}); priced from the fallback"
                )

        if sku is not None and sku.cost is not None:
            # A per-unit price multiplies the *part's* rating where the part
            # has one, and the plant's only where it does not. Using the
            # plant rating for a transformer priced per kVA would price a
            # 50 MVA unit as if it were the whole plant.
            unit = sku.cost.at(cost_position)
            if sku.cost.basis == "per_kva":
                unit *= getattr(sku, "kva", None) or (plant_mw * 1000.0 / 0.95)
            elif sku.cost.basis == "per_kw":
                rating_w = getattr(sku, "rated_power_w", None)
                unit *= (rating_w / 1000.0) if rating_w else (plant_mw * 1000.0)
            # The **high** end of the lead-time band, not the midpoint. A
            # schedule built on a midpoint lead time is late half the time,
            # and for a 245 kV breaker or a step-up transformer that means
            # missing an in-service date and usually losing a queue position.
            # The asymmetry is the point: being early costs storage, being
            # late costs the interconnection agreement.
            lead = sku.cost.lead_time_weeks_high or sku.cost.lead_time_weeks or 0.0
        else:
            unit = requirement.fallback_cost_usd
            lead = requirement.fallback_lead_weeks
            if sku is not None and sku.cost is None:
                note = "part resolved but carries no cost; priced from the fallback"

        items.append(
            LineItem(
                requirement=requirement,
                sku=sku,
                unit_cost_usd=unit,
                lead_time_weeks=lead,
                note=note,
                band=sku.cost if sku is not None else None,
            )
        )

    return BillOfMaterials(
        path=path,
        items=tuple(items),
        voltage_kv=voltage_kv,
        plant_mw=plant_mw,
        cost_position=cost_position,
    )

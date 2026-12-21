"""What a plant is made of, and how the pieces connect.

The single line this package models:

.. code-block:: text

    module → string → combiner → DC bus → inverter
           → LV winding → pad-mount xfmr → MV feeder
           → collection bus → GSU → POI

Every object here holds **parts**, not derates. A :class:`PadMount` owns a
:class:`~plant.sku.records.TransformerSKU` with a real impedance and two
separately stated losses; a :class:`FeederSegment` owns a
:class:`~plant.sku.records.ConductorSKU` with a resistance at a stated
temperature and a length in metres. Nothing in this module carries a
percentage, because the whole argument of the package is that the
percentages are outputs.

**The collection network is a radial tree, and that is a modelling choice
with a reason.** Utility-scale PV collection circuits are built radial and
operated radial: a ring would need directional protection at every tap and
buys nothing when the generation is at the leaves. Modelling it as a tree
means the power flow is a two-pass sweep rather than an iterative nodal
solve, which is what makes an 8,760-hour run over a 40-pad-mount plant take
a second instead of a minute. :mod:`plant.electrical.network` relies on it.

**Three-phase balanced, and phase unbalance is deferred rather than
approximated.** A real collection circuit is unbalanced — unequal tap
spacing, single-phase auxiliary loads, untransposed conductor — and
quantifying that needs an unbalanced three-phase solver, which is what
OpenDSS is for and what phase 4 of ``docs/ROADMAP.md`` exists to do. What
this module computes is the positive-sequence behaviour, which is the right
answer for losses and the right answer to within a fraction of a percent for
voltage. Reporting an unbalance figure from a balanced model would be
fabricating the number this package is supposed to earn.

**Lengths are an input, not a layout.** This module does not place rows on
terrain or route a trench. It takes the conductor lengths a layout produces
and prices them. Geometry belongs with the resource and siting work in
phase 3.
"""

from __future__ import annotations

from dataclasses import dataclass

from plant.sku.records import ConductorSKU, InverterSKU, ModuleSKU, TransformerSKU

__all__ = [
    "StringDesign",
    "ArrayBlock",
    "PadMount",
    "FeederSegment",
    "FeederNode",
    "Feeder",
    "Substation",
    "PlantDesign",
]


@dataclass(frozen=True)
class StringDesign:
    """A series string of modules, and the conductor that carries it.

    Parameters
    ----------
    module:
        The module SKU. Every module in the string is this part; mismatch
        between nominally identical modules is not modelled, which is a
        documented omission worth 1-2% of DC energy in a real array. See
        the note in :mod:`plant.electrical.dc`.
    modules_per_string:
        The series count. This is the number string sizing decides, and
        getting it wrong by one at either end is the difference between a
        plant and a fault: one too many and cold-morning open-circuit
        voltage exceeds the inverter's absolute limit, one too few and the
        array falls out of the MPPT window on a hot afternoon.
    conductor:
        The home-run conductor from the string to its combiner.
    length_m:
        One-way run length. Resistance is doubled internally for the return
        path, which is the mistake worth making impossible rather than
        documenting: a DC circuit's loop length is twice its run length and
        a model that forgets it halves every DC wiring loss it reports.
    """

    module: ModuleSKU
    modules_per_string: int
    conductor: ConductorSKU
    length_m: float

    def __post_init__(self) -> None:
        if self.modules_per_string < 1:
            raise ValueError("a string needs at least one module")
        if self.length_m < 0:
            raise ValueError("length cannot be negative")

    @property
    def loop_length_m(self) -> float:
        """Out and back. The current flows through both conductors."""
        return 2.0 * self.length_m

    def resistance_ohm(self, temp_c: float = 75.0) -> float:
        """Loop resistance at a conductor temperature, in ohms."""
        return self.conductor.r_at(temp_c) * self.loop_length_m / 1000.0

    @property
    def stc_w(self) -> float:
        return self.module.stc_w * self.modules_per_string


@dataclass(frozen=True)
class ArrayBlock:
    """The strings feeding one inverter, through combiners and a DC bus.

    Parameters
    ----------
    string:
        The string design, repeated ``strings_per_block`` times in parallel.
    strings_per_block:
        Parallel count. With ``string.modules_per_string`` this fixes the
        block's DC rating and therefore the DC/AC ratio.
    inverter:
        The inverter SKU, whose MPPT window is enforced rather than assumed.
    combiner_conductor, combiner_length_m:
        The run from the combiners to the inverter's DC input, carrying the
        full block current. Short and fat in a real plant, which is why it
        is usually a smaller loss than the string home runs despite carrying
        every amp.
    combiner_parallel_sets:
        Conductors per polarity on that run. **Not cosmetic.** A 1.25 MW
        block at 1,500 Vdc draws something like 830 A, and the largest
        conductor in the shipped table is rated 445 A, so a real plant runs
        two or three sets in parallel. A model with one set would put three
        times the current in one conductor and report roughly nine times the
        correct loss, which is the kind of error that looks like a finding.
    strings_per_combiner:
        Only used to report how many combiners the block needs. The
        electrical model treats the combiner as a connection point with no
        impedance of its own, which understates reality by the contact and
        fuse resistance — tens of milliohms, worth under 0.05% at block
        current, and not worth a parameter nobody can source a value for.
    """

    string: StringDesign
    strings_per_block: int
    inverter: InverterSKU
    combiner_conductor: ConductorSKU
    combiner_length_m: float
    combiner_parallel_sets: int = 1
    strings_per_combiner: int = 24

    def __post_init__(self) -> None:
        if self.strings_per_block < 1:
            raise ValueError("a block needs at least one string")
        if self.combiner_parallel_sets < 1:
            raise ValueError("a run needs at least one conductor per polarity")

    @property
    def dc_stc_w(self) -> float:
        """Block DC rating at STC, in watts."""
        return self.string.stc_w * self.strings_per_block

    @property
    def ac_rating_w(self) -> float:
        return self.inverter.paco_w

    @property
    def dc_ac_ratio(self) -> float:
        """The number this package exists to argue is not enough on its own.

        It summarizes how much clipping to expect in aggregate. It cannot
        say whether the string sits inside the MPPT window at 45 C, which is
        a different failure and a worse one. See
        :mod:`plant.electrical.sizing`.
        """
        return self.dc_stc_w / self.ac_rating_w

    @property
    def combiner_count(self) -> int:
        return -(-self.strings_per_block // self.strings_per_combiner)

    def combiner_resistance_ohm(self, temp_c: float = 75.0) -> float:
        """Loop resistance of the combiner-to-inverter run, in ohms."""
        one_set = self.combiner_conductor.r_at(temp_c) * 2.0 * self.combiner_length_m / 1000.0
        return one_set / self.combiner_parallel_sets

    @property
    def combiner_ampacity_a(self) -> float:
        """Ampacity of the combiner run, all parallel sets together."""
        return self.combiner_conductor.ampacity_a * self.combiner_parallel_sets


@dataclass(frozen=True)
class PadMount:
    """A pad-mount transformer and the inverters under it.

    Parameters
    ----------
    transformer:
        The step-up from inverter LV to collection voltage. Its no-load loss
        runs 8,760 hours a year whether or not the blocks below it generate,
        which is the single clearest example of a loss a flat derate cannot
        locate.
    blocks:
        The inverters sharing this transformer. Two 1.25 MW inverters under
        a 2.5 MVA pad-mount is the common arrangement.
    lv_conductor, lv_length_m, lv_parallel_sets:
        The AC run from each inverter to the transformer's LV winding. Short
        — the pad is next to the inverter — but at 600 V and a thousand
        amps, short is not the same as negligible, and the parallel set
        count is load-bearing for the same reason it is on the DC side: a
        1.25 MW inverter at 600 V puts about 1,200 A on each phase, which
        is three sets of 750 kcmil aluminium, not one.
    """

    transformer: TransformerSKU
    blocks: tuple[ArrayBlock, ...]
    lv_conductor: ConductorSKU
    lv_length_m: float
    lv_parallel_sets: int = 1

    def __post_init__(self) -> None:
        if not self.blocks:
            raise ValueError("a pad-mount with no inverters under it is not a pad-mount")
        if self.lv_parallel_sets < 1:
            raise ValueError("an LV run needs at least one conductor per phase")

    def lv_resistance_ohm(self, temp_c: float = 60.0) -> float:
        """Per-phase resistance of one inverter's LV run, in ohms.

        Per phase, not loop: this is a three-phase circuit and the return
        path is the other two phases.
        """
        one_set = self.lv_conductor.r_at(temp_c) * self.lv_length_m / 1000.0
        return one_set / self.lv_parallel_sets

    @property
    def lv_ampacity_a(self) -> float:
        return self.lv_conductor.ampacity_a * self.lv_parallel_sets

    @property
    def dc_stc_w(self) -> float:
        return sum(b.dc_stc_w for b in self.blocks)

    @property
    def ac_rating_w(self) -> float:
        return sum(b.ac_rating_w for b in self.blocks)

    @property
    def loading_at_rating(self) -> float:
        """Transformer loading when every inverter below it is at nameplate.

        Above 1.0 the transformer is undersized for simultaneous full
        output, which is sometimes deliberate — the inverters never all hit
        nameplate at once on a large site — and sometimes an error. The
        sizing report says which by reporting the margin rather than a
        verdict.
        """
        return self.ac_rating_w / (self.transformer.kva * 1000.0)


@dataclass(frozen=True)
class FeederSegment:
    """One span of MV collection conductor between two nodes.

    Parameters
    ----------
    conductor, length_m:
        The part and the span. Unlike the DC side, this is a three-phase
        circuit and the per-phase impedance is used directly — there is no
        return conductor to double, because the return is the other two
        phases.
    """

    conductor: ConductorSKU
    length_m: float

    def impedance_ohm(self, temp_c: float = 50.0) -> complex:
        """Per-phase series impedance at a conductor temperature.

        50 C rather than 75 C as the default: a direct-buried MV collection
        circuit on a PV plant runs well below its thermal rating for most of
        the year, because it is sized for a noon peak that occurs a few
        hundred hours out of 8,760.
        """
        return self.conductor.z_ohm(self.length_m, temp_c=temp_c)


@dataclass(frozen=True)
class FeederNode:
    """A point on the collection circuit, with what taps in there.

    Parameters
    ----------
    name:
        Unique within the feeder.
    parent:
        The node one step closer to the collection bus, or ``None`` for the
        node that connects to it. Exactly one node per feeder has no parent.
    segment:
        The conductor between this node and its parent. ``None`` only for
        the root.
    pad_mounts:
        What injects here.
    """

    name: str
    parent: str | None
    segment: FeederSegment | None
    pad_mounts: tuple[PadMount, ...] = ()

    def __post_init__(self) -> None:
        if (self.parent is None) != (self.segment is None):
            raise ValueError(
                f"node {self.name!r}: a node has a parent and a segment, or neither. "
                "A segment with no parent has nothing to connect to, and a parent "
                "with no segment is a zero-impedance connection that should be the "
                "same node."
            )


@dataclass(frozen=True)
class Feeder:
    """One radial collection circuit, as a tree of nodes.

    The daisy chain that most plants actually build — pad-mounts tapped
    along a single run — is the degenerate case where every node has one
    child. Branching is supported because large sites branch.

    Parameters
    ----------
    name:
        Identifies the circuit in reports.
    nodes:
        In any order; :meth:`ordered` sorts them parent-before-child, which
        is what the sweep needs.
    nominal_kv:
        Line-to-line collection voltage. 34.5 kV dominates US utility-scale
        PV; 12.47 kV appears on smaller or distribution-connected sites.
    """

    name: str
    nodes: tuple[FeederNode, ...]
    nominal_kv: float = 34.5

    def __post_init__(self) -> None:
        names = [n.name for n in self.nodes]
        if len(set(names)) != len(names):
            raise ValueError(f"feeder {self.name!r} has duplicate node names")
        roots = [n for n in self.nodes if n.parent is None]
        if len(roots) != 1:
            raise ValueError(
                f"feeder {self.name!r} has {len(roots)} roots; a radial feeder has "
                "exactly one connection to the collection bus"
            )
        known = set(names)
        for node in self.nodes:
            if node.parent is not None and node.parent not in known:
                raise ValueError(
                    f"feeder {self.name!r}: node {node.name!r} names a parent "
                    f"{node.parent!r} that is not in the feeder"
                )
        self.ordered()  # raises on a cycle

        # A conductor rated below the circuit it is on is not an
        # approximation, it is an impossible object - and nothing else in
        # this package would ever notice. The loss model asks a conductor
        # only for resistance and the sizing model asks it only for
        # ampacity, and both are perfectly well defined on the wrong cable.
        # The reference plant ran a 600 V conductor on a 34.5 kV feeder for
        # the whole of phase 2 because of exactly that.
        underrated = [
            (node.name, node.segment.conductor.key, node.segment.conductor.voltage_class_kv)
            for node in self.nodes
            if node.segment is not None
            and node.segment.conductor.voltage_class_kv < self.nominal_kv
        ]
        if underrated:
            first = underrated[0]
            raise ValueError(
                f"feeder {self.name!r} runs at {self.nominal_kv} kV but "
                f"{len(underrated)} segment(s) use conductor rated below it - "
                f"{first[0]!r} uses {first[1]!r} at {first[2]} kV. A cable "
                "below its circuit voltage is not a modelling approximation; "
                "plant.sku.passive ships 35 kV class records for collection "
                "feeders, and their ampacity is an IEEE 835 figure rather "
                "than an NEC table value because a buried MV circuit is not "
                "governed by the NEC table."
            )

    def ordered(self) -> tuple[FeederNode, ...]:
        """Nodes parent-before-child.

        The backward-forward sweep walks this list in reverse to aggregate
        flows and forwards to propagate voltages, so the ordering is the
        data structure the solver actually runs on. Built here, once, rather
        than recomputed every hour.
        """
        by_name = {n.name: n for n in self.nodes}
        out: list[FeederNode] = []
        placed: set[str] = set()

        remaining = list(self.nodes)
        while remaining:
            progressed = False
            still: list[FeederNode] = []
            for node in remaining:
                if node.parent is None or node.parent in placed:
                    out.append(node)
                    placed.add(node.name)
                    progressed = True
                else:
                    still.append(node)
            if not progressed:
                stuck = ", ".join(sorted(n.name for n in still))
                raise ValueError(
                    f"feeder {self.name!r} is not a tree: {stuck} form a cycle or "
                    "hang off one"
                )
            remaining = still

        assert len(out) == len(self.nodes)
        del by_name
        return tuple(out)

    @property
    def pad_mounts(self) -> tuple[PadMount, ...]:
        return tuple(p for node in self.nodes for p in node.pad_mounts)

    @property
    def dc_stc_w(self) -> float:
        return sum(p.dc_stc_w for p in self.pad_mounts)

    @property
    def ac_rating_w(self) -> float:
        return sum(p.ac_rating_w for p in self.pad_mounts)

    def route_to_root(self, name: str) -> tuple[str, ...]:
        """Node names from ``name`` back to the root, inclusive.

        Useful for explaining a voltage: the drop at a pad-mount is the sum
        of the drops along this path, and a report that names the path is
        more useful than one that names a number.
        """
        by_name = {n.name: n for n in self.nodes}
        if name not in by_name:
            raise KeyError(f"no node {name!r} in feeder {self.name!r}")
        path = [name]
        while (parent := by_name[path[-1]].parent) is not None:
            path.append(parent)
        return tuple(path)


@dataclass(frozen=True)
class Substation:
    """The collection bus, the step-up to transmission, and the POI limit.

    Parameters
    ----------
    gsu:
        Generator step-up transformer. Its impedance is deliberately high —
        8-9% against a pad-mount's 5.75% — because that impedance is what
        limits the plant's fault contribution at the point of
        interconnection, which is the term the short-circuit screen in
        phase 5 turns on.
    poi_limit_mw:
        The interconnection agreement's export limit. Generation above it is
        curtailed, and the curtailment is reported as its own loss category
        rather than folded into anything else: it is bought with the
        interconnection agreement, not with the equipment, and a waterfall
        that merges the two cannot tell a contract problem from a design
        one.
    poi_kv:
        Transmission voltage at the POI.
    """

    gsu: TransformerSKU
    poi_limit_mw: float
    poi_kv: float = 115.0

    def __post_init__(self) -> None:
        if self.poi_limit_mw <= 0:
            raise ValueError("the POI limit must be positive")


@dataclass(frozen=True)
class PlantDesign:
    """A complete plant: feeders, a substation, and the operating choices.

    Parameters
    ----------
    name:
        For reports.
    feeders:
        The collection circuits, in parallel onto the collection bus.
    substation:
        The GSU and the POI limit.
    power_factor:
        Commanded at the inverter terminals. 1.0 is the default and is what
        a plant runs at absent a utility requirement; interconnection
        agreements routinely require ±0.95, and the difference is not
        cosmetic — at 0.95 the same real power draws 5% more current and
        therefore 10.8% more ``I²R`` everywhere upstream of the inverter.
    auxiliary_kw:
        Site load: trackers, SCADA, security, inverter HVAC, the O&M
        building. Constant here, which overstates it at night and
        understates it during a stow event. Reported as its own category so
        the approximation is visible rather than buried in a derate.
    soiling_derate, mismatch_derate:
        The two losses this package does **not** model from parts, carried
        as explicit multiplicative factors so that a comparison against SAM
        can switch them on. Both default to 1.0, meaning absent. Soiling
        properly comes from precipitation and time-of-wetness in phase 3;
        mismatch needs a distribution over module parameters that the CEC
        list does not publish. A number here is an assumption, and it is
        named as one.
    """

    name: str
    feeders: tuple[Feeder, ...]
    substation: Substation
    power_factor: float = 1.0
    auxiliary_kw: float = 0.0
    soiling_derate: float = 1.0
    mismatch_derate: float = 1.0

    def __post_init__(self) -> None:
        if not self.feeders:
            raise ValueError("a plant needs at least one feeder")
        if not 0.0 < abs(self.power_factor) <= 1.0:
            raise ValueError(f"power factor {self.power_factor} is not in (0, 1]")
        for name, value in (
            ("soiling_derate", self.soiling_derate),
            ("mismatch_derate", self.mismatch_derate),
        ):
            if not 0.0 < value <= 1.0:
                raise ValueError(f"{name} must be in (0, 1], not {value}")
        seen = [f.name for f in self.feeders]
        if len(set(seen)) != len(seen):
            raise ValueError("duplicate feeder names")

    @property
    def pad_mounts(self) -> tuple[PadMount, ...]:
        return tuple(p for f in self.feeders for p in f.pad_mounts)

    @property
    def blocks(self) -> tuple[ArrayBlock, ...]:
        return tuple(b for p in self.pad_mounts for b in p.blocks)

    @property
    def dc_capacity_mw(self) -> float:
        """DC nameplate at STC."""
        return sum(b.dc_stc_w for b in self.blocks) / 1e6

    @property
    def ac_capacity_mw(self) -> float:
        """Sum of inverter AC ratings, before the POI limit."""
        return sum(b.ac_rating_w for b in self.blocks) / 1e6

    @property
    def dc_ac_ratio(self) -> float:
        return self.dc_capacity_mw / self.ac_capacity_mw

    @property
    def module_count(self) -> int:
        return sum(
            b.string.modules_per_string * b.strings_per_block for b in self.blocks
        )

    def describe(self) -> str:
        """The single line in numbers, for the head of a report."""
        lines = [
            f"{self.name}",
            f"  {self.dc_capacity_mw:,.1f} MWdc / {self.ac_capacity_mw:,.1f} MWac "
            f"(DC:AC {self.dc_ac_ratio:.2f}), POI limit "
            f"{self.substation.poi_limit_mw:,.1f} MW",
            f"  {self.module_count:,} modules, {len(self.blocks)} inverters, "
            f"{len(self.pad_mounts)} pad-mounts, {len(self.feeders)} feeders",
            f"  collection at {self.feeders[0].nominal_kv:g} kV, POI at "
            f"{self.substation.poi_kv:g} kV, power factor {self.power_factor:g}",
        ]
        representative = {
            b.string.module.provenance.representative for b in self.blocks
        } | {p.transformer.provenance.representative for p in self.pad_mounts}
        if True in representative:
            lines.append(
                "  contains representative parts: losses are a credible estimate "
                "for a plant of this design, not a guarantee for this one"
            )
        return "\n".join(lines)

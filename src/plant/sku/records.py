"""What a part is, where its numbers came from, and when they stopped being true.

Every loss and every dollar in this package is supposed to come from a part
rather than from a percentage. That only works if a part is a record with
provenance attached, because the alternative - a number typed into a model
once - is indistinguishable from a guess six months later.

So three things are declared here and carried everywhere:

**The record is frozen and typed.** A :class:`ModuleSKU` carries the eleven
single-diode parameters the CEC publishes, in the CEC's units, under the
CEC's names. No rescaling at ingestion: ``adjust_pct`` is a percent because
the source column is a percent, and the one place that converts it is the
function that needs it in fractional form.

**Provenance is not optional.** :class:`Provenance` records which list the
record came from, which revision of that list, the date the list assigned to
this part, and the date the file was retrieved. A record cannot be
constructed without it. This is the difference between "a 2500 kVA
transformer with 2.05 kW of no-load loss" and "a 2500 kVA transformer with
2.05 kW of no-load loss, which is a representative value for a unit built to
the DOE efficiency rule and not a quote from a manufacturer".

**Staleness is computed, not assumed - and is often unknowable.** Product
lines turn over annually. A CEC inverter listed in 2018 is not a part anyone
can buy in 2026, and a model built on it will report an efficiency curve for a
product that left the market during the previous administration.
:meth:`SKU.staleness` returns where a record sits against a
:class:`StalenessPolicy`, and it takes ``asof`` as an argument rather than
reading the clock, because a study that reports a different answer tomorrow is
not reproducible.

The fourth state, :attr:`Staleness.UNDATED`, exists because the source data
forced it. The CEC module list as redistributed by SAM stamps every one of its
21,677 rows with the same ``Date`` and the same ``Version`` - the date the file
was exported, not the date each part was listed - and 43% of the inverter list
carries ``NaN`` in its date column. Neither can be aged. Reporting that as
"fresh" would be a lie in the flattering direction and reporting it as "stale"
would be a lie in the other, so it is reported as what it is. See
:mod:`plant.sku.cec`, which detects the condition rather than assuming it.

**On redistribution.** The CEC lists are public records published by the
California Energy Commission and redistributed in the SAM libraries, so they
are fetched and cached. Manufacturer datasheets are generally not, and
nothing in this package vendors one. Where a part class has no public list -
transformers, conductors, switchgear - the shipped table is assembled from
standards (DOE efficiency rules, NEC Chapter 9, IEEE C57) and is marked
``representative``, which means *a plausible part of that class*, not the
part in anyone's yard. See :mod:`plant.sku.passive`.

References
----------
California Energy Commission, *Solar Equipment Lists* (modules and
inverters), as redistributed in NREL SAM ``deploy/libraries``.

De Soto, W., Klein, S. A., Beckman, W. A. (2006). "Improvement and validation
of a model for photovoltaic array performance." *Solar Energy* 80(1), 78-88.

King, D. L., Gonzalez, S., Galbraith, G. M., Boyson, W. E. (2007).
*Performance Model for Grid-Connected Photovoltaic Inverters*. SAND2007-5036.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from enum import StrEnum

import numpy as np

__all__ = [
    "SKUClass",
    "Staleness",
    "StalenessPolicy",
    "DEFAULT_STALENESS",
    "Provenance",
    "SKU",
    "ModuleSKU",
    "InverterSKU",
    "TransformerSKU",
    "ConductorSKU",
]


class SKUClass(StrEnum):
    """The part classes the resolver knows how to look up.

    The split is by what the part *does to the model*, not by where it sits
    in the single line. A combiner and a recloser are both switchgear to a
    procurement system; to a loss model one is a parallel connection point
    with contact resistance and the other is an interrupting device with a
    time-current curve, so they are separate classes here.
    """

    MODULE = "module"
    INVERTER = "inverter"
    TRANSFORMER = "transformer"
    CONDUCTOR = "conductor"
    TRACKER = "tracker"
    COMBINER = "combiner"
    SWITCHGEAR = "switchgear"
    RELAY = "relay"


class Staleness(StrEnum):
    """How much to trust a record's numbers on a given date.

    Four states rather than a boolean. The interesting ones are the middle
    two: a part listed three years ago is probably still buildable but its
    price is wrong and its successor is better, which is a different situation
    from a part listed last month or one listed in 2014 - and different again
    from a part the source never dated at all.
    """

    FRESH = "fresh"
    """Within the policy's warning horizon. Use it."""

    AGING = "aging"
    """Past the warning horizon, inside the stale horizon. The physics is
    still the physics; the availability and the price are suspect."""

    STALE = "stale"
    """Past the stale horizon. Treat as a historical record, not a part. A
    design that resolves to one of these should say so in its output."""

    UNDATED = "undated"
    """The source does not date this part, so its age cannot be measured.
    Distinct from stale: a stale record is known to be old, an undated one is
    of unknown vintage, and the two call for different responses. Most of the
    CEC data lands here; see the module docstring."""


@dataclass(frozen=True)
class StalenessPolicy:
    """When a class of part stops counting as current.

    Parameters
    ----------
    warn_after_days, stale_after_days:
        Horizons measured from the record's ``listed`` date, not from the
        date the file was retrieved. Re-fetching a CEC list does not make a
        2018 inverter new; it only tells you that the CEC has not removed it.

    Notes
    -----
    The defaults differ by class and the reasoning is not symmetric. PV
    modules turn over fast - the 2019 flagship is below the 2026 entry level
    on every parameter that matters - so the horizons are short. A 2500 kVA
    pad-mount transformer built to the same DOE efficiency rule is the same
    part it was eight years ago, so its horizons are long. Conductor is
    governed by a code table that changes on the NEC cycle, which is three
    years, so the warning horizon tracks that.
    """

    warn_after_days: int
    stale_after_days: int

    def __post_init__(self) -> None:
        if self.warn_after_days <= 0 or self.stale_after_days <= 0:
            raise ValueError("staleness horizons must be positive")
        if self.stale_after_days < self.warn_after_days:
            raise ValueError(
                f"stale_after_days ({self.stale_after_days}) is before "
                f"warn_after_days ({self.warn_after_days}), which would make "
                "every aging record stale and the warning state unreachable"
            )

    def classify(self, listed: date | None, asof: date) -> Staleness:
        """Where a record listed on ``listed`` sits as of ``asof``.

        ``listed is None`` gives :attr:`Staleness.UNDATED` rather than a guess
        in either direction. See the module docstring for why that case is the
        common one rather than the exception.
        """
        if listed is None:
            return Staleness.UNDATED
        age = (asof - listed).days
        if age < self.warn_after_days:
            return Staleness.FRESH
        if age < self.stale_after_days:
            return Staleness.AGING
        return Staleness.STALE


DEFAULT_STALENESS: dict[SKUClass, StalenessPolicy] = {
    # Roughly two and five product cycles.
    SKUClass.MODULE: StalenessPolicy(warn_after_days=730, stale_after_days=1825),
    SKUClass.INVERTER: StalenessPolicy(warn_after_days=1095, stale_after_days=2555),
    # Built to a standard, not to a product roadmap.
    SKUClass.TRANSFORMER: StalenessPolicy(warn_after_days=2555, stale_after_days=5475),
    # One NEC cycle to the warning, three to stale.
    SKUClass.CONDUCTOR: StalenessPolicy(warn_after_days=1095, stale_after_days=3285),
    SKUClass.TRACKER: StalenessPolicy(warn_after_days=1095, stale_after_days=2555),
    SKUClass.COMBINER: StalenessPolicy(warn_after_days=1825, stale_after_days=3650),
    SKUClass.SWITCHGEAR: StalenessPolicy(warn_after_days=2555, stale_after_days=5475),
    SKUClass.RELAY: StalenessPolicy(warn_after_days=1825, stale_after_days=3650),
}


@dataclass(frozen=True)
class Provenance:
    """Where a record's numbers came from, and whether they can be shipped.

    Parameters
    ----------
    source:
        Human-readable name of the list or standard. ``"CEC Modules"``,
        ``"NEC 2023 Chapter 9 Table 9"``, ``"DOE 10 CFR 431 Subpart K"``.
    source_version:
        The revision of that source. For the CEC lists this is the ``Version``
        column, which SAM stamps per row - different rows of the same file
        genuinely carry different versions, because the list is amended in
        place.
    listed:
        The date the source assigned to **this part**, and the date staleness
        is measured from. ``None`` when the source does not date its parts
        individually, which is the usual case - see ``date_basis``.
    exported:
        The date the source file was produced, where the file carries one.
        This bounds a part's age from below and says nothing else about it: a
        file exported last week can be a verbatim re-export of a list that has
        not been touched in four years.
    date_basis:
        What the source's date column actually means, as determined at
        ingestion: ``"listed"`` when the dates vary across rows and therefore
        belong to the parts, ``"exported"`` when every row carries the same
        date and it therefore belongs to the file, ``"unknown"`` when the
        column is absent or unparseable. This field is why a staleness report
        can say *why* a record cannot be aged.
    retrieved:
        The date the file was fetched. Distinct from both of the above and
        much less interesting: it says when the cache was filled.
    sha256:
        Digest of the source file, so a disagreement between two runs can be
        traced to the data rather than argued about.
    representative:
        ``True`` when the numbers are a plausible value for the class rather
        than a quote for a specific part. Everything derived from a
        representative record inherits the flag, and a report that prints a
        representative number as a specification is a bug.
    redistributable:
        ``True`` when the source permits redistribution. Nothing with
        ``False`` is ever written into this repository; it is fetched into
        the local cache and stays there.
    url:
        Where it was fetched from, when it was fetched.
    """

    source: str
    source_version: str = ""
    listed: date | None = None
    exported: date | None = None
    date_basis: str = "listed"
    retrieved: date | None = None
    sha256: str = ""
    representative: bool = False
    redistributable: bool = True
    url: str = ""

    def cite(self) -> str:
        """One line naming the source, suitable for a figure caption."""
        parts = [self.source]
        if self.source_version:
            parts.append(f"v{self.source_version}")
        if self.listed is not None:
            parts.append(f"listed {self.listed.isoformat()}")
        elif self.exported is not None:
            parts.append(f"file exported {self.exported.isoformat()}, parts undated")
        if self.representative:
            parts.append("representative")
        return ", ".join(parts)


@dataclass(frozen=True)
class SKU:
    """A part: an identity, a class, and the provenance of its numbers.

    Parameters
    ----------
    key:
        Unique within a class. For the CEC lists this is the ``Name`` column
        verbatim, including its spaces and its punctuation, because that is
        the string a SAM user will recognize and any normalization of it is a
        second identifier to keep in sync.
    manufacturer, model:
        Split out where the source splits them. The CEC inverter list does
        not, so ``model`` carries the whole name and ``manufacturer`` is
        parsed from the prefix where it is unambiguous.
    """

    key: str
    sku_class: SKUClass
    provenance: Provenance
    manufacturer: str = ""
    model: str = ""

    def staleness(
        self, asof: date, policy: StalenessPolicy | None = None
    ) -> Staleness:
        """Where this record sits as of ``asof``.

        ``asof`` is required. Reading the clock here would make every study
        that resolves a part report a different answer depending on the day
        it was run, which is exactly the failure the suite's reproducibility
        convention exists to prevent.
        """
        policy = policy or DEFAULT_STALENESS[self.sku_class]
        return policy.classify(self.provenance.listed, asof)

    def describe(self, asof: date | None = None) -> str:
        """Identity, provenance and - if ``asof`` is given - staleness."""
        lines = [f"{self.key}  [{self.sku_class}]", f"  source: {self.provenance.cite()}"]
        if asof is not None:
            lines.append(f"  as of {asof.isoformat()}: {self.staleness(asof)}")
        return "\n".join(lines)


@dataclass(frozen=True)
class ModuleSKU(SKU):
    """A PV module, as the CEC six-parameter model describes it.

    The parameter names and units follow the CEC list exactly. In
    particular:

    - ``alpha_sc`` is A/K and ``beta_oc`` is V/K: absolute, not relative.
      The CEC publishes absolute temperature coefficients for current and
      voltage and a relative one for power, which is inconsistent and is the
      source's inconsistency, not this package's.
    - ``gamma_pmp`` is %/K.
    - ``adjust_pct`` is the CEC's ``Adjust``, a percent. It corrects
      ``alpha_sc`` for the fact that the six-parameter model fits
      short-circuit current and maximum-power temperature behavior with the
      same coefficient and cannot satisfy both. See
      :func:`plant.convert.single_diode.calcparams_cec`.
    - ``a_ref`` is the modified ideality factor ``n * N_s * k * T_ref / q``
      in volts, not the dimensionless ``n``.

    ``stc_w`` and ``ptc_w`` are carried for cross-checking: a conversion
    stack that does not reproduce ``stc_w`` at 1000 W/m2 and 25 C from the
    single-diode parameters has a bug, and that is a test rather than a
    comment. See ``tests/test_single_diode.py``.
    """

    technology: str = ""
    bifacial: bool = False
    stc_w: float = 0.0
    ptc_w: float = 0.0
    area_m2: float = 0.0
    length_m: float = 0.0
    width_m: float = 0.0
    n_cells_series: int = 0
    i_sc_ref: float = 0.0
    v_oc_ref: float = 0.0
    i_mp_ref: float = 0.0
    v_mp_ref: float = 0.0
    alpha_sc: float = 0.0
    beta_oc: float = 0.0
    gamma_pmp: float = 0.0
    t_noct_c: float = 0.0
    a_ref: float = 0.0
    i_l_ref: float = 0.0
    i_o_ref: float = 0.0
    r_s: float = 0.0
    r_sh_ref: float = 0.0
    adjust_pct: float = 0.0
    bipv: bool = False

    @property
    def efficiency_stc(self) -> float:
        """Module efficiency at STC, from nameplate and aperture area.

        Computed rather than carried: the CEC list publishes both ``STC`` and
        ``A_c``, and a third column that could disagree with their ratio is a
        column that will.
        """
        if self.area_m2 <= 0:
            raise ValueError(f"{self.key}: no aperture area, cannot compute efficiency")
        return self.stc_w / (self.area_m2 * 1000.0)


@dataclass(frozen=True)
class InverterSKU(SKU):
    """An inverter, as the Sandia performance model describes it.

    The Sandia model is an empirical fit, not a circuit: ``c0`` through
    ``c3`` have no physical interpretation and extrapolating outside the
    fitted range is meaningless rather than merely inaccurate. The MPPT
    window is the hard constraint that matters for plant design, and it is
    why :mod:`plant.electrical` computes clipping against ``mppt_low`` and
    ``mppt_high`` rather than against a DC/AC ratio.

    Parameters
    ----------
    paco_w:
        AC power rating. The nameplate.
    pdco_w:
        DC power at which ``paco_w`` is reached, at ``vdco_v``.
    vdco_v:
        DC voltage at which the ``c`` coefficients were fitted.
    pso_w:
        DC power required to start inverting. Below this the unit consumes
        ``pnt_w`` instead of producing.
    pnt_w:
        Night tare: self-consumption when not inverting. Small per unit and
        not small across a 300 MW plant over 4,000 dark hours.
    mppt_low_v, mppt_high_v:
        The tracking window. A string designed outside it does not produce
        less, it produces nothing, and this is the error that a DC/AC ratio
        cannot express.
    vdc_max_v, idc_max_a:
        Absolute limits, distinct from the MPPT window. ``vdc_max_v`` is what
        sizes a string against cold-morning open-circuit voltage.
    """

    vac_v: float = 0.0
    paco_w: float = 0.0
    pdco_w: float = 0.0
    vdco_v: float = 0.0
    pso_w: float = 0.0
    c0: float = 0.0
    c1: float = 0.0
    c2: float = 0.0
    c3: float = 0.0
    pnt_w: float = 0.0
    vdc_max_v: float = 0.0
    idc_max_a: float = 0.0
    mppt_low_v: float = 0.0
    mppt_high_v: float = 0.0
    hybrid: bool = False

    @property
    def nominal_efficiency(self) -> float:
        """``paco_w / pdco_w``: the efficiency at the rating point only.

        Not the CEC weighted efficiency and not the peak. The curve from
        :func:`plant.convert.inverter.sandia` is the thing to use; this is
        a sanity check on the record.
        """
        if self.pdco_w <= 0:
            raise ValueError(f"{self.key}: no pdco, cannot compute efficiency")
        return self.paco_w / self.pdco_w

    @property
    def night_tare_mwh_per_year(self) -> float:
        """Self-consumption over 4,000 dark hours, in MWh.

        4,000 h is a round number for a mid-latitude site and is stated
        rather than derived because this property exists to make the quantity
        visible, not to be the final word on it. The hour count a real study
        uses comes from the resource time series.
        """
        return self.pnt_w * 4000.0 / 1e6


@dataclass(frozen=True)
class TransformerSKU(SKU):
    """A transformer, with its two losses separated.

    This is the class SAM has no equivalent of, and the reason it matters is
    arithmetic rather than subtle. The 2500 kVA pad-mount in
    :mod:`plant.sku.passive` has 2.05 kW of no-load loss, so it burns
    ``2.05 kW x 8760 h = 18 MWh`` every year whether the plant generates or
    not. Across twenty pad-mounts on a 100 MW plant that is 359 MWh/yr, which
    at $35/MWh is $12,600/yr, which over a 30-year life at an 8% discount rate
    is about $142,000 of present value that a flat "transformer efficiency
    99%" derate does not locate anywhere.

    Load loss, by contrast, scales with the square of loading, so it is
    small at the hours when a PV plant is at 15% of rating and large at the
    few hundred hours near the POI limit. Keeping them separate is what lets
    the loss waterfall say *which* and *when*.

    Parameters
    ----------
    kva:
        Base rating. For an ONAN/ONAF unit this is the ONAN rating and
        ``kva_forced`` is the fan-cooled rating; impedance and losses are on
        the ONAN base.
    pct_z:
        Impedance on the ``kva`` base, in percent.
    no_load_loss_w:
        Core loss. Constant with loading, varies with voltage and
        temperature - both ignored here, which is a documented omission
        rather than an oversight.
    load_loss_w:
        Total loss at rated loading minus no-load loss: ``I2R`` in the
        windings plus stray and eddy loss in the tank and clamps.
    stray_fraction:
        The share of ``load_loss_w`` that is stray rather than ``I2R``. It
        matters only for the temperature correction, where the two move in
        opposite directions: ``I2R`` rises with winding temperature and stray
        loss falls. 0.1-0.2 is typical for a distribution unit.

    Notes
    -----
    ``X/R`` is deliberately **not** a field. It is determined by ``pct_z``
    and ``load_loss_w``: the resistive component is
    ``R% = 100 * load_loss_w / (kva * 1000)`` and the reactive one is
    ``X% = sqrt(Z% ** 2 - R% ** 2)``. A datasheet that prints all three
    prints one of them redundantly, and a record that stores all three has a
    field that can contradict the other two. See :attr:`x_over_r`.
    """

    kva: float = 0.0
    kva_forced: float = 0.0
    primary_kv: float = 0.0
    secondary_kv: float = 0.0
    pct_z: float = 0.0
    no_load_loss_w: float = 0.0
    load_loss_w: float = 0.0
    stray_fraction: float = 0.15
    vector_group: str = ""
    cooling: str = "ONAN"
    bil_kv: float = 0.0
    tap_range_pct: tuple[float, ...] = field(default_factory=tuple)
    winding_material: str = "Cu"

    def __post_init__(self) -> None:
        if self.kva > 0 and self.pct_z > 0 and self.load_loss_w > 0:
            if self.r_pct >= self.pct_z:
                raise ValueError(
                    f"{self.key}: load loss implies R = {self.r_pct:.3f}% on a "
                    f"{self.kva:g} kVA base, which is not less than the stated "
                    f"impedance Z = {self.pct_z:.3f}%. One of the two is wrong; "
                    "X cannot be imaginary."
                )

    @property
    def r_pct(self) -> float:
        """Resistive component of impedance, percent on the ``kva`` base."""
        return 100.0 * self.load_loss_w / (self.kva * 1000.0)

    @property
    def x_pct(self) -> float:
        """Reactive component of impedance, percent on the ``kva`` base."""
        return (self.pct_z**2 - self.r_pct**2) ** 0.5

    @property
    def x_over_r(self) -> float:
        """``X/R``, derived from impedance and load loss rather than stored."""
        return self.x_pct / self.r_pct

    def losses_w(self, loading_pu: float, winding_temp_c: float | None = None) -> float:
        """Total loss at a given loading.

        Parameters
        ----------
        loading_pu:
            Apparent power as a fraction of ``kva``.
        winding_temp_c:
            Winding temperature. When given, the ``I2R`` share of load loss is
            corrected by ``(K + T) / (K + T_ref)`` and the stray share by its
            inverse, per IEEE C57.12.90, with ``K = 234.5`` for copper and
            ``225`` for aluminum and ``T_ref = 85 C``. When omitted, load loss
            is used at its rated-temperature value, which understates losses
            on a hot afternoon and overstates them on a cold morning.
        """
        load = self.load_loss_w * loading_pu**2
        if winding_temp_c is not None:
            k = 234.5 if self.winding_material.upper().startswith("CU") else 225.0
            ratio = (k + winding_temp_c) / (k + 85.0)
            i2r = load * (1.0 - self.stray_fraction) * ratio
            stray = load * self.stray_fraction / ratio
            load = i2r + stray
        return self.no_load_loss_w + load

    def no_load_mwh_per_year(self, hours: float = 8760.0) -> float:
        """Core loss energy over a year, in MWh. Independent of generation."""
        return self.no_load_loss_w * hours / 1e6


@dataclass(frozen=True)
class ConductorSKU(SKU):
    """A conductor size, with resistance and reactance at a stated temperature.

    Parameters
    ----------
    size:
        AWG or kcmil as written: ``"1/0"``, ``"4/0"``, ``"500"``.
    material:
        ``"Cu"`` or ``"Al"``.
    r_ohm_per_km, x_ohm_per_km:
        At ``r_ref_temp_c`` and at 60 Hz, for the stated ``raceway``. AC
        resistance, so skin and proximity effect are already in it at that
        frequency and in that configuration - which is why the raceway is
        part of the record and not a footnote.
    ampacity_a:
        For the stated ``install_method``. See the note below.

    Notes
    -----
    **Ampacity here is the NEC value, and the NEC does not govern the whole
    plant.** Conductors inside the array - module strings, combiner outputs,
    inverter DC input - are NEC work. The MV collection circuit between the
    pad-mounts and the substation is utility work under the NESC, where the
    rating comes from a thermal calculation against soil thermal resistivity,
    burial depth, circuit spacing and load factor, and routinely lands well
    above the NEC table for the same conductor. Using ``ampacity_a`` on an MV
    feeder will undersize it. :mod:`plant.electrical` uses it for the DC side
    and flags MV segments for an IEEE 835 / Neher-McGrath calculation that is
    not implemented yet.
    """

    size: str = ""
    material: str = "Al"
    insulation: str = ""
    voltage_class_kv: float = 0.6
    r_ohm_per_km: float = 0.0
    x_ohm_per_km: float = 0.0
    r_ref_temp_c: float = 75.0
    ampacity_a: float = 0.0
    install_method: str = ""
    raceway: str = "PVC conduit"
    area_kcmil: float = 0.0
    cost_usd_per_m: float = 0.0

    def r_at(self, temp_c: float) -> float:
        """Resistance per km at ``temp_c``, in ohms.

        ``R(T) = R_ref * (K + T) / (K + T_ref)`` with ``K = 234.5`` for copper
        and ``228`` for aluminum: the resistivity-temperature relation, not a
        linear expansion about a reference. Over the 0-90 C range a
        collection circuit actually sees, the two differ by under a percent,
        but the exact form costs nothing and does not need a validity note.
        """
        k = 234.5 if self.material.upper().startswith("CU") else 228.0
        return self.r_ohm_per_km * (k + temp_c) / (k + self.r_ref_temp_c)

    def z_ohm(self, length_m: float, temp_c=None):
        """Series impedance of ``length_m`` of this conductor, in ohms.

        ``temp_c`` may be an array, in which case the result is one
        impedance per element. That is what lets the collection model run on
        a temperature series from :mod:`plant.hazard.performance` rather
        than on the single assumed value it otherwise uses - so the built
        form is ``r + 1j x`` rather than ``complex(r, x)``, which only
        accepts scalars.
        """
        r = self.r_at(temp_c) if temp_c is not None else self.r_ohm_per_km
        return (np.asarray(r) + 1j * self.x_ohm_per_km) * (length_m / 1000.0)

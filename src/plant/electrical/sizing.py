"""String sizing: the checks a DC/AC ratio cannot express, with their margins.

A DC/AC ratio of 1.35 says how much clipping to expect. It says nothing about
whether the string works, and the ways a string fails are not gradual:

- **Too many modules.** Open-circuit voltage on the coldest morning of the
  year exceeds the inverter's absolute maximum. The inverter is damaged. This
  happens at dawn, at zero output, on the one day a year nobody is watching.
- **Too few modules.** Maximum-power voltage on a hot afternoon falls below
  the MPPT floor. The inverter cannot track, and the block produces at the
  floor or not at all — during the hours of highest irradiance and, on a
  merchant plant, highest price.
- **Too few conductors.** Short-circuit current with the code factors applied
  exceeds the conductor's ampacity, or block current exceeds the inverter's
  DC input limit.

Each check reports a **margin**, not a verdict, for the same reason the SKU
resolver does: "the cold-voltage check passes with 1.2% of headroom" is a
different design from "passes with 19%", and only the first one is one module
away from being a fault. A reviewer needs to see which.

**The temperatures are design inputs, not constants.** The cold check is
conventionally run at the site's extreme annual minimum dry-bulb — ASHRAE's
record low, or the 0.4% value where a standard permits it — and the hot check
at the maximum *cell* temperature, which is 25-30 K above the design ambient
rather than equal to it. Both default to values appropriate for a hot
continental site and both should be set from the site's own record.

References
----------
NFPA 70 (National Electrical Code), Articles 690.7 (maximum voltage) and
690.8 (circuit sizing and current).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from plant.convert.single_diode import solve
from plant.electrical.topology import ArrayBlock
from plant.sku.records import ConductorSKU, InverterSKU, ModuleSKU

__all__ = [
    "Check",
    "SizingReport",
    "check_block",
    "choose_modules_per_string",
    "choose_strings_per_block",
    "choose_parallel_sets",
    "NEC_CONTINUOUS_FACTOR",
]

#: NEC 690.8(A)(1) takes 125% of short-circuit current as the maximum circuit
#: current, and 690.8(B)(1) requires the overcurrent device and conductor to
#: be rated for 125% of that. The product, 1.56, is what a PV source circuit
#: conductor is actually sized to.
NEC_CONTINUOUS_FACTOR = 1.25 * 1.25


@dataclass(frozen=True)
class Check:
    """One sizing check: what was computed, what the limit was, and by how much.

    Parameters
    ----------
    name:
        Short identifier.
    value, limit, units:
        The computed quantity and the limit it was tested against.
    upper:
        ``True`` when the limit is a ceiling (``value <= limit`` passes),
        ``False`` when it is a floor.
    why:
        What happens physically if it fails. Carried on the check rather
        than left to documentation, because the consequence is what decides
        whether a 2% margin is comfortable or alarming — 2% of headroom on
        a conductor ampacity means a warm cable, and 2% on cold-morning
        open-circuit voltage means a destroyed inverter.
    """

    name: str
    value: float
    limit: float
    units: str
    upper: bool
    why: str

    @property
    def passed(self) -> bool:
        return self.value <= self.limit if self.upper else self.value >= self.limit

    @property
    def margin(self) -> float:
        """Headroom as a fraction of the limit. Negative when failing.

        Signed the same way for ceilings and floors, so that a report can
        sort by margin and put the nearest-to-failure first regardless of
        which direction the check runs in.
        """
        if self.limit == 0:
            return float("nan")
        slack = (self.limit - self.value) if self.upper else (self.value - self.limit)
        return slack / abs(self.limit)

    def line(self) -> str:
        verdict = "pass" if self.passed else "FAIL"
        arrow = "<=" if self.upper else ">="
        return (
            f"{verdict:>4}  {self.name:<28} {self.value:10,.1f} {arrow} "
            f"{self.limit:10,.1f} {self.units:<4} margin {100 * self.margin:+7.2f}%"
        )


@dataclass(frozen=True)
class SizingReport:
    """Every check on one inverter block, with the binding one named."""

    checks: tuple[Check, ...]
    design_temp_min_c: float
    design_temp_cell_max_c: float

    @property
    def passed(self) -> bool:
        return all(c.passed for c in self.checks)

    @property
    def binding(self) -> Check:
        """The check with the least headroom — the one that decides the design."""
        return min(self.checks, key=lambda c: c.margin)

    def failures(self) -> tuple[Check, ...]:
        return tuple(c for c in self.checks if not c.passed)

    def report(self) -> str:
        head = (
            f"string sizing at {self.design_temp_min_c:g} C ambient (cold) and "
            f"{self.design_temp_cell_max_c:g} C cell (hot)"
        )
        lines = [head, "-" * len(head)]
        lines.extend(c.line() for c in self.checks)
        lines.append("")
        binding = self.binding
        lines.append(
            f"binding: {binding.name} at {100 * binding.margin:+.2f}% — {binding.why}"
        )
        return "\n".join(lines)


def check_block(
    block: ArrayBlock,
    *,
    design_temp_min_c: float = -10.0,
    design_temp_cell_max_c: float = 70.0,
    irradiance_w_m2: float = 1000.0,
) -> SizingReport:
    """Run every sizing check on one inverter block.

    Parameters
    ----------
    design_temp_min_c:
        Coldest expected cell temperature. At dawn with no irradiance the
        cell is at ambient, so the site's extreme minimum dry-bulb is the
        right number — not a cell temperature computed from a thermal model,
        which would be warmer and would flatter the check.
    design_temp_cell_max_c:
        Hottest expected *cell* temperature, which is 25-30 K above the
        design ambient for an open-rack array. Using the ambient here is the
        most common way to produce a string that sizes on paper and falls
        out of the MPPT window in July.
    irradiance_w_m2:
        Condition for both voltage checks. Open-circuit voltage rises
        logarithmically with irradiance, so the cold check at 1000 W/m2 is
        conservative relative to the dawn condition where the cold actually
        occurs — which is the direction a safety check should err in.

    Notes
    -----
    The cold check runs at ``design_temp_min_c`` and full irradiance
    simultaneously, which never happens: the coldest moment of the year is
    before sunrise. This is the convention NEC 690.7 encodes and it is
    deliberately conservative, because the consequence of getting it wrong is
    equipment damage rather than lost energy.
    """
    module = block.string.module
    n = block.string.modules_per_string
    m = block.strings_per_block
    inverter = block.inverter

    cold = solve(module, irradiance_w_m2, design_temp_min_c)
    hot = solve(module, irradiance_w_m2, design_temp_cell_max_c)

    voc_cold = float(np.asarray(cold.v_oc)) * n
    vmp_cold = float(np.asarray(cold.v_mp)) * n
    vmp_hot = float(np.asarray(hot.v_mp)) * n
    isc = float(np.asarray(cold.i_sc))

    string_current = isc * NEC_CONTINUOUS_FACTOR

    checks = (
        Check(
            name="Voc cold vs inverter max",
            value=voc_cold,
            limit=inverter.vdc_max_v,
            units="V",
            upper=True,
            why="the inverter's DC input is destroyed, at dawn, at zero output",
        ),
        Check(
            name="Vmp cold vs MPPT ceiling",
            value=vmp_cold,
            limit=inverter.mppt_high_v,
            units="V",
            upper=True,
            why="the inverter holds the array below its maximum power point on "
            "cold clear mornings",
        ),
        Check(
            name="Vmp hot vs MPPT floor",
            value=vmp_hot,
            limit=inverter.mppt_low_v,
            units="V",
            upper=False,
            why="the inverter cannot track during the hours of highest "
            "irradiance, which on a merchant plant are not the cheapest hours",
        ),
        Check(
            name="Voc cold vs MPPT ceiling",
            value=voc_cold,
            limit=inverter.mppt_high_v,
            units="V",
            upper=True,
            why="the array cannot be brought into the tracking window at "
            "sunrise, so the block starts late",
        ),
        Check(
            name="Voc cold vs string cable rating",
            value=voc_cold,
            limit=block.string.conductor.voltage_class_kv * 1000.0,
            units="V",
            upper=True,
            why="the home-run conductor is rated below the voltage it "
            "carries, which is not a derate but an insulation that is not "
            "qualified for the circuit. This check did not exist until the "
            "reference plant was found running 600 V building wire on a "
            "1,437 V string: the cold-voltage check was made against the "
            "inverter and never against the cable",
        ),
        Check(
            name="Voc cold vs combiner cable rating",
            value=voc_cold,
            limit=block.combiner_conductor.voltage_class_kv * 1000.0,
            units="V",
            upper=True,
            why="the combiner-to-inverter run is rated below the voltage it "
            "carries; the string and the combiner run see the same DC "
            "voltage and are often specified from different tables",
        ),
        Check(
            name="string Isc x 1.56 vs ampacity",
            value=string_current,
            limit=block.string.conductor.ampacity_a,
            units="A",
            upper=True,
            why="the home-run conductor runs over its rating and the "
            "insulation ages fast",
        ),
        Check(
            name="Idc for rated DC vs Idc max",
            # Evaluated at **nominal** DC voltage, not at hot-afternoon Vmp.
            #
            # That is not a softening. The CEC list's ``Idcmax`` is a derived
            # figure rather than an independent datasheet limit: across all
            # 2,343 inverters the median ratio of Pdco/Vdco to Idcmax is
            # exactly 1.000, and 50.7% clear it at nominal while **0%** clear
            # it at the MPPT floor. Testing against vmp_hot therefore flagged
            # every inverter ever listed, which is a check that cannot fail to
            # fail and so carries no information.
            #
            # The hot-voltage derate it was trying to describe is real, and it
            # is reported where it belongs - as ``current_limit_w`` in the DC
            # waterfall, where the model moves the array up its IV curve to
            # respect the limit and books the difference as energy rather than
            # as a violation.
            value=inverter.pdco_w / max(inverter.vdco_v, 1.0),
            limit=inverter.idc_max_a,
            units="A",
            upper=True,
            why="the inverter cannot draw its own rated DC power even at "
            "nominal voltage, so its DC input limit binds before its AC "
            "rating does and the array is current-limited rather than "
            "clipped",
        ),
        Check(
            name="array Isc x 1.56 vs combiner run",
            value=isc * m * NEC_CONTINUOUS_FACTOR,
            limit=block.combiner_ampacity_a,
            units="A",
            upper=True,
            why="the combiner-to-inverter run is undersized for the code "
            "current; add a parallel set",
        ),
    )

    return SizingReport(
        checks=checks,
        design_temp_min_c=design_temp_min_c,
        design_temp_cell_max_c=design_temp_cell_max_c,
    )


# --------------------------------------------------------------------------
# Choosing the dimensions, rather than checking ones somebody guessed
# --------------------------------------------------------------------------


def choose_modules_per_string(
    module: ModuleSKU,
    inverter: InverterSKU,
    *,
    design_temp_min_c: float = -10.0,
    design_temp_cell_max_c: float = 70.0,
    irradiance_w_m2: float = 1000.0,
    voltage_headroom: float = 0.02,
) -> int:
    """The largest series count that passes both voltage checks.

    The two constraints pull in opposite directions and there is often only a
    narrow band between them, sometimes none at all. Too many modules and
    cold open-circuit voltage exceeds the inverter's absolute maximum; too
    few and hot maximum-power voltage drops under the MPPT floor. This
    returns the largest count satisfying both, which is the right objective:
    a longer string carries the same power at a higher voltage and therefore
    a lower current, so every ``I²R`` downstream of it is smaller.

    Parameters
    ----------
    voltage_headroom:
        Fraction held back from the inverter's absolute maximum. 2% is a
        thin but conventional allowance for the difference between a
        datasheet temperature coefficient and a real module on a real cold
        morning.

    Raises
    ------
    ValueError
        When no count satisfies both. That is a real answer rather than a
        failure to find one: the pairing does not work at these design
        temperatures, and the fix is a different inverter, a different
        module, or a site with a milder winter.
    """
    cold = float(np.asarray(solve(module, irradiance_w_m2, design_temp_min_c).v_oc))
    hot = float(np.asarray(solve(module, irradiance_w_m2, design_temp_cell_max_c).v_mp))

    ceiling = inverter.vdc_max_v * (1.0 - voltage_headroom)
    most = int(ceiling // cold)
    fewest = int(-(-inverter.mppt_low_v // hot))  # ceiling division

    if most < fewest or most < 1:
        raise ValueError(
            f"no series count works for {module.key!r} on {inverter.key!r}: "
            f"cold Voc allows at most {most} modules ({cold:.1f} V each against "
            f"a {ceiling:.0f} V ceiling) but the {inverter.mppt_low_v:.0f} V MPPT "
            f"floor needs at least {fewest} ({hot:.1f} V each at "
            f"{design_temp_cell_max_c:g} C cell). Change the pairing or the "
            "design temperatures."
        )
    return most


def choose_strings_per_block(
    module: ModuleSKU,
    inverter: InverterSKU,
    modules_per_string: int,
    *,
    dc_ac_target: float = 1.30,
) -> int:
    """Parallel string count for a target DC/AC ratio, rounded down.

    Rounded down rather than to nearest, so the delivered ratio never
    exceeds what was asked for. The inverter's DC current limit is
    deliberately **not** applied here: above a DC/AC ratio of roughly 1.1 the
    array's short-circuit current exceeds any central inverter's input
    limit at midday, and that is not a design error — the inverter is
    clipping at those hours anyway, so it holds the array back up the I-V
    curve and the current limit and the AC clip are the same event seen from
    two sides. :func:`check_block` reports the margin;
    :mod:`plant.electrical.dc` models the consequence.
    """
    if dc_ac_target <= 0:
        raise ValueError("dc_ac_target must be positive")
    per_string_w = module.stc_w * modules_per_string
    target_w = inverter.paco_w * dc_ac_target
    return max(1, int(target_w // per_string_w))


def choose_parallel_sets(
    current_a: float, conductor: ConductorSKU, *, factor: float = NEC_CONTINUOUS_FACTOR
) -> int:
    """Conductors per polarity or per phase needed to carry a current.

    ``factor`` defaults to the NEC continuous-duty product for DC source
    circuits. Pass 1.25 for an AC inverter output circuit, where only the
    continuous-load factor applies.

    This is the parameter whose absence turns a loss model into fiction: a
    1.5 MW inverter at 600 Vac draws about 1,400 A per phase, and the
    largest conductor in the shipped table carries 385 A. A model with one
    set per phase reports roughly thirteen times the correct LV loss.
    """
    if conductor.ampacity_a <= 0:
        raise ValueError(f"conductor {conductor.key!r} has no ampacity recorded")
    return max(1, int(-(-current_a * factor // conductor.ampacity_a)))

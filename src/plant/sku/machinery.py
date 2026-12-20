"""Trackers, rotating machinery and electrochemical stacks.

The equipment the technology layer should be resolving rather than
hardcoding. :mod:`plant.tech.storage` currently carries its efficiency
coefficients as constructor defaults; those numbers belong here, as parts
with provenance, so that a pumped-hydro scheme built from a specific
pump-turbine gets that machine's curve rather than a class average.

Three families, and the parameters that matter are different in each:

**Trackers** are decided by geometry and limits, not by efficiency. The
rotation limit, the ground coverage range, whether the controller backtracks,
and the slope tolerance — which silently decides earthwork cost and is the
reason a cheaper tracker can be the more expensive plant.

**Rotating machinery** is decided by its efficiency curve and, for an
interconnection study, by two parameters that have nothing to do with
efficiency: the inertia constant and the sub-transient reactance. The second
is why a pumped-hydro scheme and a PV plant of the same rating are not the
same interconnection problem — 5 to 7 times rated current against 1.1 to 1.5.

**Electrochemical stacks** are decided by their polarization behaviour and
their degradation rate. A PEM electrolyzer ramps at over 10% a second and an
alkaline one does not, which decides whether the plant can chase a wind
profile at all; and stack life in hours is what forces a replacement line
into a twenty-year financial model.

**On ``specific_energy_kwh_per_kg``.** The sign convention differs by
direction and is stated here rather than inferred: for an **electrolyzer** it
is electricity *consumed* per kilogram of hydrogen produced, so lower is
better and 39.4 kWh/kg is the higher-heating-value floor — a quoted figure
below it is a measurement error or a different basis. For a **fuel cell** it
is electricity *produced* per kilogram consumed, so higher is better and
39.4 is the ceiling.

Everything here is marked representative. These are class representatives
assembled from published performance ranges, not quotes, and the technology
classes accept them as arguments precisely so a real machine's curve can
displace them.

References
----------
IEC 61400 series (wind) and IEC 62271 (switchgear) for the conventions these
records follow in naming ratings.

IEA (2023). *Global Hydrogen Review*, for the electrolyzer performance and
cost ranges.

US DOE Water Power Technologies Office (2021). *Pumped Storage Hydropower
Capability Assessment*, for the pump-turbine ranges.
"""

from __future__ import annotations

from datetime import date

from plant.sku.records import (
    Confidence,
    CostBand,
    ElectrochemicalStackSKU,
    Provenance,
    RotatingMachineSKU,
    SKUClass,
    TrackerSKU,
)

__all__ = [
    "TRACKERS",
    "MACHINES",
    "STACKS",
    "tracker_records",
    "machine_records",
    "stack_records",
]

_ASSEMBLED = date(2026, 12, 19)


def _prov(source: str) -> Provenance:
    return Provenance(
        source=source,
        source_version="2026.1",
        listed=_ASSEMBLED,
        date_basis="listed",
        retrieved=_ASSEMBLED,
        representative=True,
        redistributable=True,
    )


_SOURCE = "published performance ranges, 2024; representative, not quoted"
_TRACKER_PROV = _prov("Representative single-axis tracker")
_MACHINE_PROV = _prov("Representative rotating machine (DOE WPTO, IEC conventions)")
_STACK_PROV = _prov("Representative electrochemical stack (IEA Global Hydrogen Review)")


def _cost(
    amount: float, basis: str, lead: float | None, *, spread: float | None = None
) -> CostBand:
    """A band around a published midpoint.

    Benchmark confidence, so the default spread is the +/-30% a published
    cost study typically carries. The electrolyzer and fuel-cell entries
    pass a wider spread explicitly: their prices moved by more than that
    year on year over the period the figures come from, which is the same
    reason their staleness horizons are the shortest in the database.
    """
    return CostBand.around(
        amount,
        basis=basis,
        year=2024,
        source=_SOURCE,
        confidence=Confidence.BENCHMARK,
        spread=spread,
        lead_time_weeks=lead,
    )


# --------------------------------------------------------------------------
# Trackers
# --------------------------------------------------------------------------

TRACKERS: dict[str, TrackerSKU] = {
    t.key: t
    for t in [
        TrackerSKU(
            key="tracker-1p-60deg-standard",
            sku_class=SKUClass.TRACKER,
            provenance=_TRACKER_PROV,
            model="single-axis, 60 degree, independent row",
            cost=_cost(105.0, "per_kw", 14),
            rotation_limit_deg=60.0,
            gcr_range=(0.28, 0.50),
            backtracking=True,
            stow_wind_ms=20.0,
            stow_angle_deg=0.0,
            slope_tolerance_deg=8.5,
            modules_per_row=90,
            motor_per_row=True,
            independent_row_control=True,
        ),
        TrackerSKU(
            key="tracker-1p-45deg-economy",
            sku_class=SKUClass.TRACKER,
            provenance=_TRACKER_PROV,
            model="single-axis, 45 degree, shared drive",
            cost=_cost(82.0, "per_kw", 12),
            # A shorter rotation gives up the first and last hour of the day
            # and takes a slope tolerance penalty with it; the capital saving
            # is real and so is the energy it costs.
            rotation_limit_deg=45.0,
            gcr_range=(0.33, 0.55),
            backtracking=True,
            stow_wind_ms=18.0,
            stow_angle_deg=0.0,
            slope_tolerance_deg=5.0,
            modules_per_row=120,
            motor_per_row=False,
            independent_row_control=False,
        ),
        TrackerSKU(
            key="tracker-1p-60deg-terrain",
            sku_class=SKUClass.TRACKER,
            provenance=_TRACKER_PROV,
            model="single-axis, terrain following",
            cost=_cost(128.0, "per_kw", 18),
            rotation_limit_deg=60.0,
            gcr_range=(0.26, 0.45),
            backtracking=True,
            stow_wind_ms=22.0,
            stow_angle_deg=0.0,
            # The parameter that decides earthwork. On rolling ground this
            # product can be the cheaper plant despite costing 50% more per
            # watt, which no efficiency comparison will show.
            slope_tolerance_deg=20.0,
            modules_per_row=60,
            motor_per_row=True,
            independent_row_control=True,
        ),
        TrackerSKU(
            key="tracker-2p-dual-axis",
            sku_class=SKUClass.TRACKER,
            provenance=_TRACKER_PROV,
            model="dual-axis",
            cost=_cost(340.0, "per_kw", 20),
            rotation_limit_deg=60.0,
            # Dual axis gains 5-10% of annual energy over single axis and
            # costs three times as much per watt, which is why it is confined
            # to concentrating applications and small high-value arrays.
            gcr_range=(0.15, 0.25),
            backtracking=False,
            stow_wind_ms=16.0,
            stow_angle_deg=0.0,
            slope_tolerance_deg=3.0,
            modules_per_row=24,
            motor_per_row=True,
            independent_row_control=True,
        ),
    ]
}


# --------------------------------------------------------------------------
# Rotating machinery
# --------------------------------------------------------------------------

MACHINES: dict[str, RotatingMachineSKU] = {
    m.key: m
    for m in [
        RotatingMachineSKU(
            key="pump-turbine-francis-250mw",
            sku_class=SKUClass.TURBINE,
            provenance=_MACHINE_PROV,
            model="reversible Francis pump-turbine",
            cost=_cost(620.0, "per_kw", 156),
            machine="pump_turbine",
            rated_power_w=250e6,
            best_efficiency=0.91,
            # Peaks near 0.85 of rated flow and falls away sharply below 0.4,
            # which is the source of the part-load penalty that dominates a
            # pumped-hydro scheme's round trip.
            best_load_fraction=0.85,
            curvature=0.35,
            min_load_fraction=0.35,
            head_min_m=300.0,
            head_max_m=340.0,
            speed_rpm=300.0,
            inertia_constant_s=3.5,
            sub_transient_reactance_pu=0.22,
            start_time_s=90.0,
        ),
        RotatingMachineSKU(
            key="turbine-pelton-100mw",
            sku_class=SKUClass.TURBINE,
            provenance=_MACHINE_PROV,
            model="Pelton impulse turbine",
            cost=_cost(700.0, "per_kw", 130),
            machine="turbine",
            rated_power_w=100e6,
            best_efficiency=0.90,
            best_load_fraction=0.75,
            # Far flatter than a Francis machine, because individual jets can
            # be shut off: a Pelton unit holds efficiency down to a quarter
            # load and is the right machine for a load-following duty.
            curvature=0.12,
            min_load_fraction=0.15,
            head_min_m=400.0,
            head_max_m=900.0,
            speed_rpm=375.0,
            inertia_constant_s=3.0,
            sub_transient_reactance_pu=0.20,
            start_time_s=60.0,
        ),
        RotatingMachineSKU(
            key="turbine-kaplan-50mw",
            sku_class=SKUClass.TURBINE,
            provenance=_MACHINE_PROV,
            model="Kaplan propeller turbine",
            cost=_cost(840.0, "per_kw", 120),
            machine="turbine",
            rated_power_w=50e6,
            best_efficiency=0.92,
            best_load_fraction=0.80,
            # Double-regulated: blade and gate both adjust, which is what buys
            # the flat curve at low head.
            curvature=0.15,
            min_load_fraction=0.30,
            head_min_m=8.0,
            head_max_m=30.0,
            speed_rpm=150.0,
            inertia_constant_s=2.5,
            sub_transient_reactance_pu=0.24,
            start_time_s=45.0,
        ),
        RotatingMachineSKU(
            key="steam-turbine-110mw-csp",
            sku_class=SKUClass.TURBINE,
            provenance=_MACHINE_PROV,
            model="reheat steam turbine for solar thermal",
            cost=_cost(480.0, "per_kw", 140),
            machine="steam_turbine",
            rated_power_w=110e6,
            # The cycle efficiency, not a machine efficiency: this is what
            # makes a thermal store's "round trip" incomparable with a
            # battery's.
            best_efficiency=0.405,
            best_load_fraction=0.95,
            curvature=0.18,
            min_load_fraction=0.25,
            speed_rpm=3600.0,
            inertia_constant_s=4.0,
            sub_transient_reactance_pu=0.17,
            # An hour from cold, which is why a solar-thermal plant with
            # storage is a baseload-shaped resource and not a peaker.
            start_time_s=3600.0,
        ),
        RotatingMachineSKU(
            key="expander-caes-110mw",
            sku_class=SKUClass.TURBINE,
            provenance=_MACHINE_PROV,
            model="air expander train",
            cost=_cost(550.0, "per_kw", 120),
            machine="expander",
            rated_power_w=110e6,
            best_efficiency=0.88,
            best_load_fraction=0.90,
            curvature=0.20,
            min_load_fraction=0.30,
            speed_rpm=3600.0,
            inertia_constant_s=3.0,
            sub_transient_reactance_pu=0.18,
            start_time_s=600.0,
        ),
        RotatingMachineSKU(
            key="compressor-caes-60mw",
            sku_class=SKUClass.COMPRESSOR,
            provenance=_MACHINE_PROV,
            model="multistage intercooled compressor",
            cost=_cost(420.0, "per_kw", 110),
            machine="compressor",
            rated_power_w=60e6,
            best_efficiency=0.84,
            best_load_fraction=1.0,
            curvature=0.25,
            min_load_fraction=0.40,
            speed_rpm=3600.0,
            inertia_constant_s=2.0,
            sub_transient_reactance_pu=0.0,
            start_time_s=600.0,
        ),
        RotatingMachineSKU(
            key="pump-centrifugal-120mw",
            sku_class=SKUClass.PUMP,
            provenance=_MACHINE_PROV,
            model="multistage centrifugal pump",
            cost=_cost(540.0, "per_kw", 130),
            machine="pump",
            rated_power_w=120e6,
            best_efficiency=0.92,
            # A fixed-speed pump is effectively a point on its curve, which
            # is why a pumped-hydro scheme cannot offer regulation while
            # charging unless the machine is variable-speed.
            best_load_fraction=1.0,
            curvature=0.35,
            min_load_fraction=0.90,
            head_min_m=300.0,
            head_max_m=340.0,
            speed_rpm=300.0,
            inertia_constant_s=3.5,
            sub_transient_reactance_pu=0.22,
            start_time_s=120.0,
        ),
    ]
}


# --------------------------------------------------------------------------
# Electrochemical stacks
# --------------------------------------------------------------------------

#: The higher heating value of hydrogen, in kWh per kilogram. The
#: thermodynamic floor for an electrolyzer's specific energy and the ceiling
#: for a fuel cell's: a quoted figure on the wrong side of it is a
#: measurement error or a different basis.
HYDROGEN_HHV_KWH_PER_KG = 39.4

STACKS: dict[str, ElectrochemicalStackSKU] = {
    s.key: s
    for s in [
        ElectrochemicalStackSKU(
            key="electrolyzer-pem-20mw",
            sku_class=SKUClass.ELECTROLYZER,
            provenance=_STACK_PROV,
            model="PEM electrolyzer stack",
            cost=_cost(1_400.0, "per_kw", 52, spread=0.45),
            technology="PEM",
            rated_power_w=20e6,
            specific_energy_kwh_per_kg=52.0,
            stack_efficiency_hhv=HYDROGEN_HHV_KWH_PER_KG / 52.0,
            degradation_uv_per_h=2.0,
            stack_life_hours=80_000.0,
            # 5% turndown and a 20%/s ramp: this is the stack that can chase
            # a wind profile, and the reason it is chosen over alkaline
            # despite costing more.
            min_load_fraction=0.05,
            ramp_fraction_per_s=0.20,
            operating_pressure_bar=30.0,
            operating_temperature_c=60.0,
            water_l_per_kg=9.0,
        ),
        ElectrochemicalStackSKU(
            key="electrolyzer-alkaline-20mw",
            sku_class=SKUClass.ELECTROLYZER,
            provenance=_STACK_PROV,
            model="alkaline electrolyzer stack",
            cost=_cost(1_050.0, "per_kw", 48, spread=0.45),
            technology="alkaline",
            rated_power_w=20e6,
            specific_energy_kwh_per_kg=50.0,
            stack_efficiency_hhv=HYDROGEN_HHV_KWH_PER_KG / 50.0,
            degradation_uv_per_h=1.5,
            stack_life_hours=90_000.0,
            # Cheaper and more efficient, and cannot follow: 20% turndown and
            # a 2%/s ramp. For a plant on a firm supply that is irrelevant;
            # for one on a wind profile it is disqualifying.
            min_load_fraction=0.20,
            ramp_fraction_per_s=0.02,
            operating_pressure_bar=10.0,
            operating_temperature_c=80.0,
            water_l_per_kg=9.0,
        ),
        ElectrochemicalStackSKU(
            key="electrolyzer-soec-10mw",
            sku_class=SKUClass.ELECTROLYZER,
            provenance=_STACK_PROV,
            model="solid oxide electrolyzer stack",
            cost=_cost(2_600.0, "per_kw", 60, spread=0.45),
            technology="SOEC",
            rated_power_w=10e6,
            # Below the HHV of hydrogen because part of the energy arrives as
            # heat rather than electricity, which is the whole point of a
            # high-temperature stack and the reason it only makes sense
            # alongside a heat source.
            specific_energy_kwh_per_kg=38.0,
            stack_efficiency_hhv=HYDROGEN_HHV_KWH_PER_KG / 38.0,
            degradation_uv_per_h=6.0,
            stack_life_hours=40_000.0,
            min_load_fraction=0.30,
            ramp_fraction_per_s=0.005,
            operating_pressure_bar=1.0,
            operating_temperature_c=800.0,
            water_l_per_kg=9.0,
        ),
        ElectrochemicalStackSKU(
            key="fuel-cell-pem-5mw",
            sku_class=SKUClass.FUEL_CELL,
            provenance=_STACK_PROV,
            model="PEM fuel cell stack",
            cost=_cost(2_000.0, "per_kw", 44, spread=0.45),
            technology="PEM",
            rated_power_w=5e6,
            # Electricity produced per kilogram consumed: the opposite
            # convention from the electrolyzers above, stated on the record
            # rather than inferred.
            specific_energy_kwh_per_kg=19.7,
            stack_efficiency_hhv=19.7 / HYDROGEN_HHV_KWH_PER_KG,
            degradation_uv_per_h=3.0,
            stack_life_hours=40_000.0,
            min_load_fraction=0.05,
            ramp_fraction_per_s=0.30,
            operating_pressure_bar=2.0,
            operating_temperature_c=70.0,
            water_l_per_kg=0.0,
        ),
        ElectrochemicalStackSKU(
            key="fuel-cell-sofc-5mw",
            sku_class=SKUClass.FUEL_CELL,
            provenance=_STACK_PROV,
            model="solid oxide fuel cell stack",
            cost=_cost(3_400.0, "per_kw", 56, spread=0.45),
            technology="SOFC",
            rated_power_w=5e6,
            # Higher electrical efficiency than PEM and a usable exhaust
            # temperature, which is what makes it a cogeneration machine
            # rather than a generator with waste heat.
            specific_energy_kwh_per_kg=23.6,
            stack_efficiency_hhv=23.6 / HYDROGEN_HHV_KWH_PER_KG,
            degradation_uv_per_h=5.0,
            stack_life_hours=40_000.0,
            min_load_fraction=0.30,
            ramp_fraction_per_s=0.003,
            operating_pressure_bar=1.0,
            operating_temperature_c=750.0,
            water_l_per_kg=0.0,
        ),
    ]
}


def tracker_records() -> tuple[TrackerSKU, ...]:
    return tuple(TRACKERS.values())


def machine_records() -> tuple[RotatingMachineSKU, ...]:
    return tuple(MACHINES.values())


def stack_records() -> tuple[ElectrochemicalStackSKU, ...]:
    return tuple(STACKS.values())

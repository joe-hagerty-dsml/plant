"""Transformers and conductor, for the part classes with no public list.

There is no CEC list for a 2500 kVA pad-mount. Manufacturer datasheets carry
the numbers and are generally not redistributable, so what is shipped here is
assembled from the governing standards and from the efficiency rules those
parts are built to satisfy. Every record is marked
:attr:`~plant.sku.records.Provenance.representative`, which means *a
plausible part of that class* and not a quote.

That flag is load-bearing rather than decorative. A loss waterfall built on
these records is a credible estimate of what a plant of this design would
lose; it is not a guaranteed-loss calculation, and the difference is the
difference between a feasibility study and a performance guarantee. Anything
derived from a representative record inherits the flag, and the resolver
reports it.

**For a real project, pass the real numbers.** Every field is a constructor
argument. The factory acceptance test report for the actual unit gives
no-load loss, load loss and impedance measured on that serial number, and
substituting them is a one-line change.

**On the transformer losses.** Distribution transformers sold in the United
States since 2016 must meet the DOE efficiency standard (10 CFR 431 subpart
K), which effectively fixes the achievable loss range: modern liquid-immersed
units land near 0.08-0.11% of rating in no-load loss and 0.6-0.8% in load
loss at rated. The values here sit inside that range and were chosen so that
each unit's efficiency at 50% loading - the point the rule is written at -
comes out slightly above the applicable minimum, which is where real
compliant units sit. The DOE efficiency table itself is not reproduced here;
``tests/test_passive.py`` checks internal consistency and the loss ratios,
not compliance, because a compliance claim needs the current rule text in
front of it.

**On the conductor table.** The resistance and reactance values track the
NEC Chapter 9 Table 9 column for three single conductors in PVC conduit at
75 C and 60 Hz, and the ampacities track Table 310.16 at 75 C with three
current-carrying conductors in a raceway. They are marked representative and
should be checked against the edition in force for design work. Note also
the limitation recorded on :class:`~plant.sku.records.ConductorSKU`: these
ampacities do not govern the MV collection circuit, which is utility work
under the NESC and rates well above the NEC table for the same conductor.

References
----------
10 CFR 431 subpart K, *Energy Conservation Program: Energy Conservation
Standards for Distribution Transformers*.

IEEE C57.12.00-2021, *Standard for General Requirements for Liquid-Immersed
Distribution, Power, and Regulating Transformers*.

IEEE C57.12.90-2021, *Standard Test Code for Liquid-Immersed Distribution,
Power, and Regulating Transformers* (clause 9, loss temperature correction).

NFPA 70 (National Electrical Code), Chapter 9 Table 9 and Table 310.16.
"""

from __future__ import annotations

from datetime import date

from plant.sku.records import (
    ConductorSKU,
    Confidence,
    CostBand,
    Provenance,
    SKUClass,
    TransformerSKU,
)

__all__ = ["TRANSFORMERS", "CONDUCTORS", "transformer_records", "conductor_records"]

# The date these tables were assembled, which is what staleness is measured
# from. Written as a literal rather than read from the clock: a table that
# reports itself as fresh forever is a table nobody ever revisits.
_ASSEMBLED = date(2026, 12, 19)

_XFMR_PROVENANCE = Provenance(
    source="Representative liquid-immersed unit (10 CFR 431 subpart K, IEEE C57.12.00)",
    source_version="2026.1",
    listed=_ASSEMBLED,
    date_basis="listed",
    retrieved=_ASSEMBLED,
    representative=True,
    redistributable=True,
)

#: Budgetary pricing year and source for everything in this module. Separate
#: from the equipment provenance because the two decay at different rates: the
#: impedance of a 2500 kVA pad-mount is the number it was in 2015 and its price
#: is not.
_COST_SOURCE = (
    "order-of-magnitude budgetary pricing, 2024; representative, not quoted"
)

_WIRE_PROVENANCE = Provenance(
    source="Representative conductor (NEC Chapter 9 Table 9, Table 310.16)",
    source_version="2026.1",
    listed=_ASSEMBLED,
    date_basis="listed",
    retrieved=_ASSEMBLED,
    representative=True,
    redistributable=True,
)


def _xfmr(
    key: str,
    *,
    kva: float,
    usd_per_kva: float,
    lead_weeks: float,
    primary_kv: float,
    secondary_kv: float,
    pct_z: float,
    no_load_w: float,
    load_w: float,
    kva_forced: float = 0.0,
    cooling: str = "ONAN",
    vector_group: str = "Dyn1",
    bil_kv: float = 0.0,
    winding: str = "Cu",
) -> TransformerSKU:
    return TransformerSKU(
        key=key,
        sku_class=SKUClass.TRANSFORMER,
        provenance=_XFMR_PROVENANCE,
        manufacturer="",
        model=key,
        # A wider band than the switchgear: large-transformer pricing moved
        # by more than half between 2021 and 2024 and lead times roughly
        # tripled, so a 2024 midpoint carries more uncertainty than a
        # conventional budgetary tolerance admits.
        cost=CostBand.around(
            usd_per_kva,
            basis="per_kva",
            year=2024,
            source=_COST_SOURCE,
            confidence=Confidence.BUDGETARY,
            spread=0.35,
            lead_time_weeks=lead_weeks,
            lead_time_spread=0.35,
        ),
        kva=kva,
        kva_forced=kva_forced,
        primary_kv=primary_kv,
        secondary_kv=secondary_kv,
        pct_z=pct_z,
        no_load_loss_w=no_load_w,
        load_loss_w=load_w,
        stray_fraction=0.15,
        vector_group=vector_group,
        cooling=cooling,
        bil_kv=bil_kv,
        # Standard de-energized tap changer: +/- 2 x 2.5%.
        tap_range_pct=(-5.0, -2.5, 0.0, 2.5, 5.0),
        winding_material=winding,
    )


TRANSFORMERS: dict[str, TransformerSKU] = {
    # Pad-mount inverter-step-up units. 34.5 kV is the dominant US collection
    # voltage for utility-scale PV; the 600 V secondary matches the 1500 Vdc
    # central inverters these sit under.
    "pad-500-34.5-0.6": _xfmr(
        "pad-500-34.5-0.6",
        usd_per_kva=58, lead_weeks=36,
        kva=500, primary_kv=34.5, secondary_kv=0.6,
        pct_z=5.75, no_load_w=550, load_w=3800, bil_kv=150,
    ),
    "pad-1000-34.5-0.6": _xfmr(
        "pad-1000-34.5-0.6",
        usd_per_kva=48, lead_weeks=38,
        kva=1000, primary_kv=34.5, secondary_kv=0.6,
        pct_z=5.75, no_load_w=950, load_w=6800, bil_kv=150,
    ),
    "pad-1500-34.5-0.6": _xfmr(
        "pad-1500-34.5-0.6",
        usd_per_kva=44, lead_weeks=40,
        kva=1500, primary_kv=34.5, secondary_kv=0.6,
        pct_z=5.75, no_load_w=1350, load_w=9800, bil_kv=150,
    ),
    "pad-2000-34.5-0.6": _xfmr(
        "pad-2000-34.5-0.6",
        usd_per_kva=41, lead_weeks=42,
        kva=2000, primary_kv=34.5, secondary_kv=0.6,
        pct_z=5.75, no_load_w=1700, load_w=12600, bil_kv=150,
    ),
    "pad-2500-34.5-0.6": _xfmr(
        "pad-2500-34.5-0.6",
        usd_per_kva=39, lead_weeks=44,
        kva=2500, primary_kv=34.5, secondary_kv=0.6,
        pct_z=5.75, no_load_w=2050, load_w=15300, bil_kv=150,
    ),
    "pad-3000-34.5-0.6": _xfmr(
        "pad-3000-34.5-0.6",
        usd_per_kva=38, lead_weeks=46,
        kva=3000, primary_kv=34.5, secondary_kv=0.6,
        pct_z=6.0, no_load_w=2400, load_w=18000, bil_kv=150,
    ),
    # Generator step-up units at the POI. Impedance is much higher, which is
    # deliberate: it is what limits fault contribution at the point of
    # interconnection, and it is the term the short-circuit screen turns on.
    "gsu-20000-115-34.5": _xfmr(
        "gsu-20000-115-34.5",
        usd_per_kva=30, lead_weeks=80,
        kva=20000, kva_forced=26600, primary_kv=115, secondary_kv=34.5,
        pct_z=8.5, no_load_w=13000, load_w=62000,
        cooling="ONAN/ONAF", vector_group="YNd1", bil_kv=550,
    ),
    "gsu-50000-230-34.5": _xfmr(
        "gsu-50000-230-34.5",
        usd_per_kva=23, lead_weeks=100,
        kva=50000, kva_forced=66500, primary_kv=230, secondary_kv=34.5,
        pct_z=9.0, no_load_w=26000, load_w=135000,
        cooling="ONAN/ONAF", vector_group="YNd1", bil_kv=900,
    ),
    # A 100 MW plant needs one of these, and the impedance keeps climbing
    # with rating for the same reason: a stiffer step-up at a larger plant
    # would put more fault current into the transmission system than the
    # interconnecting utility will accept.
    "gsu-100000-230-34.5": _xfmr(
        "gsu-100000-230-34.5",
        usd_per_kva=19, lead_weeks=120,
        kva=100000, kva_forced=133000, primary_kv=230, secondary_kv=34.5,
        pct_z=10.0, no_load_w=48000, load_w=265000,
        cooling="ONAN/ONAF", vector_group="YNd1", bil_kv=900,
    ),
    "gsu-150000-345-34.5": _xfmr(
        "gsu-150000-345-34.5",
        usd_per_kva=18, lead_weeks=130,
        kva=150000, kva_forced=200000, primary_kv=345, secondary_kv=34.5,
        pct_z=11.0, no_load_w=65000, load_w=400000,
        cooling="ONAN/ONAF", vector_group="YNd1", bil_kv=1300,
    ),
}


def _wire(
    size: str,
    material: str,
    *,
    r_per_km: float,
    x_per_km: float,
    ampacity: float,
    kcmil: float,
    voltage_class_kv: float = 0.6,
    insulation: str = "XHHW-2",
    install_method: str = "3 conductors in raceway, 75 C",
    raceway: str = "PVC conduit",
    r_ref_temp_c: float = 75.0,
    ampacity_basis: str = "NEC Table 310.16",
) -> ConductorSKU:
    """Build a conductor record, pricing it from area and metal.

    Cable price tracks conductor area almost linearly, with copper running
    roughly three times aluminium per unit area at 2024 metal prices. That
    relation is used rather than a per-size table because it is the relation
    that actually holds, and because a table of twenty prices invites twenty
    separate staleness problems.
    """
    key = f"{size}-{material.lower()}-{voltage_class_kv:g}kv"
    metal_factor = 3.1 if material.upper().startswith("CU") else 1.0
    usd_per_m = 0.055 * kcmil * metal_factor + 3.0
    return ConductorSKU(
        key=key,
        cost=CostBand.around(
            usd_per_m,
            basis="per_m",
            year=2024,
            source=_COST_SOURCE,
            confidence=Confidence.BUDGETARY,
            # Cable price tracks the metal, which is a traded commodity, so
            # the band is really the copper or aluminium forward curve.
            spread=0.30,
            lead_time_weeks=10.0,
        ),
        sku_class=SKUClass.CONDUCTOR,
        provenance=_WIRE_PROVENANCE,
        model=f"{size} {material}",
        size=size,
        material=material,
        insulation=insulation,
        voltage_class_kv=voltage_class_kv,
        r_ohm_per_km=r_per_km,
        x_ohm_per_km=x_per_km,
        r_ref_temp_c=r_ref_temp_c,
        ampacity_a=ampacity,
        install_method=f"{install_method} [{ampacity_basis}]",
        raceway=raceway,
        area_kcmil=kcmil,
        cost_usd_per_m=usd_per_m,
    )


# Per km at 75 C, 60 Hz. The source table is in ohms per 1000 ft; the
# conversion factor is 3.28084 and is applied here rather than at use, so
# that nothing downstream has to remember which unit a resistance is in.
CONDUCTORS: dict[str, ConductorSKU] = {
    c.key: c
    for c in [
        _wire("2 AWG", "Cu", r_per_km=0.623, x_per_km=0.148, ampacity=115, kcmil=66.36),
        _wire("1/0", "Cu", r_per_km=0.394, x_per_km=0.144, ampacity=150, kcmil=105.6),
        _wire("2/0", "Cu", r_per_km=0.328, x_per_km=0.141, ampacity=175, kcmil=133.1),
        _wire("4/0", "Cu", r_per_km=0.203, x_per_km=0.135, ampacity=230, kcmil=211.6),
        _wire("250", "Cu", r_per_km=0.171, x_per_km=0.135, ampacity=255, kcmil=250.0),
        _wire("350", "Cu", r_per_km=0.125, x_per_km=0.131, ampacity=310, kcmil=350.0),
        _wire("500", "Cu", r_per_km=0.0886, x_per_km=0.128, ampacity=380, kcmil=500.0),
        _wire("750", "Cu", r_per_km=0.0623, x_per_km=0.125, ampacity=475, kcmil=750.0),
        _wire("2 AWG", "Al", r_per_km=1.050, x_per_km=0.148, ampacity=90, kcmil=66.36),
        _wire("1/0", "Al", r_per_km=0.656, x_per_km=0.144, ampacity=120, kcmil=105.6),
        _wire("2/0", "Al", r_per_km=0.525, x_per_km=0.141, ampacity=135, kcmil=133.1),
        _wire("4/0", "Al", r_per_km=0.328, x_per_km=0.135, ampacity=180, kcmil=211.6),
        _wire("250", "Al", r_per_km=0.279, x_per_km=0.135, ampacity=205, kcmil=250.0),
        _wire("350", "Al", r_per_km=0.200, x_per_km=0.131, ampacity=250, kcmil=350.0),
        _wire("500", "Al", r_per_km=0.141, x_per_km=0.128, ampacity=310, kcmil=500.0),
        _wire("750", "Al", r_per_km=0.0951, x_per_km=0.125, ampacity=385, kcmil=750.0),
        _wire("1000", "Al", r_per_km=0.0755, x_per_km=0.121, ampacity=445, kcmil=1000.0),
        # -- photovoltaic DC, 2 kV -----------------------------------------
        #
        # **The same defect as the medium-voltage one, on the other side of
        # the inverter.** A modern string runs to 1,500 V and its open-circuit
        # voltage on a cold morning is higher still - 1,437 V on the reference
        # plant. Every conductor above is rated 600 V, and the sizing model
        # checked that cold voltage against the *inverter* and never against
        # the cable carrying it.
        #
        # PV Wire is a distinct article from building wire: 2,000 V rated,
        # sunlight-resistant, 90 C wet and dry, and sized under NEC Article
        # 690 rather than 310 alone. Ampacities here are the 90 C column for
        # three current-carrying conductors in a raceway, before the
        # temperature and conduit-fill derates that Article 690 then applies -
        # which is why ``choose_parallel_sets`` takes a factor rather than
        # assuming one.
        _wire(
            "10 AWG", "Cu", r_per_km=3.950, x_per_km=0.190, ampacity=40,
            kcmil=10.38, voltage_class_kv=2.0, insulation="PV Wire XLPO",
            install_method="3 conductors in raceway, 90 C",
            ampacity_basis="NEC Table 310.16, 90 C column",
        ),
        _wire(
            "8 AWG", "Cu", r_per_km=2.480, x_per_km=0.177, ampacity=55,
            kcmil=16.51, voltage_class_kv=2.0, insulation="PV Wire XLPO",
            install_method="3 conductors in raceway, 90 C",
            ampacity_basis="NEC Table 310.16, 90 C column",
        ),
        _wire(
            "6 AWG", "Cu", r_per_km=1.560, x_per_km=0.167, ampacity=75,
            kcmil=26.24, voltage_class_kv=2.0, insulation="PV Wire XLPO",
            install_method="3 conductors in raceway, 90 C",
            ampacity_basis="NEC Table 310.16, 90 C column",
        ),
        _wire(
            "4 AWG", "Cu", r_per_km=0.980, x_per_km=0.157, ampacity=95,
            kcmil=41.74, voltage_class_kv=2.0, insulation="PV Wire XLPO",
            install_method="3 conductors in raceway, 90 C",
            ampacity_basis="NEC Table 310.16, 90 C column",
        ),
        _wire(
            "2 AWG", "Cu", r_per_km=0.623, x_per_km=0.148, ampacity=130,
            kcmil=66.36, voltage_class_kv=2.0, insulation="PV Wire XLPO",
            install_method="3 conductors in raceway, 90 C",
            ampacity_basis="NEC Table 310.16, 90 C column",
        ),
        # Combiner-to-inverter runs, which carry a whole block.
        _wire(
            "4/0", "Al", r_per_km=0.328, x_per_km=0.135, ampacity=205,
            kcmil=211.6, voltage_class_kv=2.0, insulation="PV Wire XLPO",
            install_method="3 conductors in raceway, 90 C",
            ampacity_basis="NEC Table 310.16, 90 C column",
        ),
        _wire(
            "500", "Al", r_per_km=0.141, x_per_km=0.128, ampacity=350,
            kcmil=500.0, voltage_class_kv=2.0, insulation="PV Wire XLPO",
            install_method="3 conductors in raceway, 90 C",
            ampacity_basis="NEC Table 310.16, 90 C column",
        ),
        _wire(
            "750", "Al", r_per_km=0.0951, x_per_km=0.125, ampacity=435,
            kcmil=750.0, voltage_class_kv=2.0, insulation="PV Wire XLPO",
            install_method="3 conductors in raceway, 90 C",
            ampacity_basis="NEC Table 310.16, 90 C column",
        ),
        # -- medium voltage ------------------------------------------------
        #
        # **These did not exist and their absence was a real defect.** Every
        # conductor above is 0.6 kV class, and the reference plant was
        # running one of them on a 34.5 kV collection feeder - a 600 V cable
        # at 34,500 V, which is not a modelling approximation but an
        # impossible object. Nothing flagged it, because the loss model only
        # ever asked a conductor for resistance and the sizing model only
        # ever asked it for ampacity, and both of those are perfectly
        # well-defined on the wrong cable.
        #
        # Resistance is quoted at **90 C**, not 75, because that is the
        # continuous conductor temperature an EPR or XLPE-insulated MV cable
        # is rated to and the temperature a collection circuit actually runs
        # at. Using the 75 C value understates I2R by about 6%.
        #
        # The ampacities are direct-burial figures. They are **not** NEC
        # table values and should not be compared with the ones above: an
        # MV collection circuit is governed by IEEE 835 / Neher-McGrath,
        # where the answer depends on soil thermal resistivity, burial
        # depth, circuit spacing and load factor. The values here are
        # representative of 100% insulation level, 90 C conductor, 1 m
        # depth, 0.9 C-m/W soil, and they carry that basis in
        # ``install_method`` so a reader cannot mistake which rule produced
        # them. A real study replaces them; what it must not do is apply the
        # NEC table and move on.
        _wire(
            "1/0", "Al", r_per_km=0.700, x_per_km=0.145, ampacity=185,
            kcmil=105.6, voltage_class_kv=35.0, insulation="EPR 133%",
            install_method="direct buried, 1 m, 90 C conductor",
            raceway="direct burial", r_ref_temp_c=90.0,
            ampacity_basis="IEEE 835 representative",
        ),
        _wire(
            "4/0", "Al", r_per_km=0.350, x_per_km=0.130, ampacity=270,
            kcmil=211.6, voltage_class_kv=35.0, insulation="EPR 133%",
            install_method="direct buried, 1 m, 90 C conductor",
            raceway="direct burial", r_ref_temp_c=90.0,
            ampacity_basis="IEEE 835 representative",
        ),
        _wire(
            "350", "Al", r_per_km=0.197, x_per_km=0.122, ampacity=360,
            kcmil=350.0, voltage_class_kv=35.0, insulation="EPR 133%",
            install_method="direct buried, 1 m, 90 C conductor",
            raceway="direct burial", r_ref_temp_c=90.0,
            ampacity_basis="IEEE 835 representative",
        ),
        _wire(
            "500", "Al", r_per_km=0.138, x_per_km=0.118, ampacity=435,
            kcmil=500.0, voltage_class_kv=35.0, insulation="EPR 133%",
            install_method="direct buried, 1 m, 90 C conductor",
            raceway="direct burial", r_ref_temp_c=90.0,
            ampacity_basis="IEEE 835 representative",
        ),
        _wire(
            "750", "Al", r_per_km=0.092, x_per_km=0.112, ampacity=545,
            kcmil=750.0, voltage_class_kv=35.0, insulation="EPR 133%",
            install_method="direct buried, 1 m, 90 C conductor",
            raceway="direct burial", r_ref_temp_c=90.0,
            ampacity_basis="IEEE 835 representative",
        ),
        _wire(
            "1000", "Al", r_per_km=0.069, x_per_km=0.108, ampacity=625,
            kcmil=1000.0, voltage_class_kv=35.0, insulation="EPR 133%",
            install_method="direct buried, 1 m, 90 C conductor",
            raceway="direct burial", r_ref_temp_c=90.0,
            ampacity_basis="IEEE 835 representative",
        ),
    ]
}


def transformer_records() -> tuple[TransformerSKU, ...]:
    """The shipped transformer table, for loading into a catalog."""
    return tuple(TRANSFORMERS.values())


def conductor_records() -> tuple[ConductorSKU, ...]:
    """The shipped conductor table, for loading into a catalog."""
    return tuple(CONDUCTORS.values())

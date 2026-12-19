"""A reference plant, so that every result in the documentation has a subject.

The suite convention is that every number in the documentation is reproducible
by a script. A loss waterfall needs a plant to be the waterfall *of*, and a
plant described in prose is not reproducible. So the reference design is code:
one function, explicit arguments, and a docstring saying where each dimension
came from.

**It is a plausible plant, not a real one.** The layout is the arrangement a
utility-scale site in the US southwest converges on — 1,500 Vdc strings,
central inverters in pairs under a pad-mount, 34.5 kV collection on a
daisy-chained radial feeder, a 115 kV GSU — with lengths chosen so that the
collection system lands in the range the published literature reports. That
last point is the uncomfortable one and is worth stating plainly: the
conductor lengths are the free parameter, and choosing them so the answer
comes out in the expected range is curve-fitting unless the lengths are
themselves defensible. They are listed below with their reasoning so a reader
can disagree with them specifically.

The parts come from the caller, not from here. A reference design that fetched
its own module from the CEC list would need a network to construct, and the
tests would then be testing the network.
"""

from __future__ import annotations

import numpy as np

from plant.electrical.sizing import (
    choose_modules_per_string,
    choose_parallel_sets,
    choose_strings_per_block,
)
from plant.electrical.topology import (
    ArrayBlock,
    Feeder,
    FeederNode,
    FeederSegment,
    PadMount,
    PlantDesign,
    StringDesign,
    Substation,
)
from plant.sku.records import ConductorSKU, InverterSKU, ModuleSKU, TransformerSKU

__all__ = ["reference_plant"]

SQRT3 = float(np.sqrt(3.0))


def reference_plant(
    module: ModuleSKU,
    inverter: InverterSKU,
    pad_transformer: TransformerSKU,
    gsu: TransformerSKU,
    string_conductor: ConductorSKU,
    combiner_conductor: ConductorSKU,
    lv_conductor: ConductorSKU,
    mv_conductor: ConductorSKU,
    *,
    modules_per_string: int | None = None,
    strings_per_block: int | None = None,
    dc_ac_target: float = 1.30,
    design_temp_min_c: float = -10.0,
    design_temp_cell_max_c: float = 70.0,
    blocks_per_pad: int = 1,
    pads_per_feeder: int = 8,
    feeder_count: int = 5,
    name: str = "reference 100 MW",
    poi_limit_mw: float = 100.0,
    power_factor: float = 1.0,
    auxiliary_kw: float = 0.0,
    string_length_m: float = 90.0,
    combiner_length_m: float = 120.0,
    combiner_parallel_sets: int | None = None,
    lv_length_m: float = 15.0,
    lv_parallel_sets: int | None = None,
    span_length_m: float = 350.0,
    getaway_length_m: float = 600.0,
) -> PlantDesign:
    """Build the reference design from parts the caller supplies.

    Parameters
    ----------
    modules_per_string, strings_per_block, combiner_parallel_sets,
    lv_parallel_sets:
        ``None`` means **derive it**, which is the default and the point.
        A reference design with these hardcoded is a reference design for
        one module and one inverter; derived, it is a reference design for
        whatever parts the resolver returned.
        :func:`~plant.electrical.sizing.choose_modules_per_string` takes the
        longest string that clears the cold-voltage ceiling and the hot MPPT
        floor, :func:`~plant.electrical.sizing.choose_strings_per_block`
        hits the DC/AC target, and
        :func:`~plant.electrical.sizing.choose_parallel_sets` puts enough
        copper in to carry the code current. Pass a number to override any
        of them, which is how a deliberately bad design gets built for a
        test.
    dc_ac_target:
        1.30 is the modern US utility-scale norm. It has drifted up from
        1.15 over a decade as modules got cheaper relative to inverters, and
        it is the number the clipping loss in the waterfall is bought with.
    blocks_per_pad:
        One 2.5 MW inverter under one 3 MVA pad-mount, which is what a
        modern site with central inverters of that size builds. Two smaller
        inverters under one transformer is the other common arrangement and
        is what to pass 2 for; it halves the transformer count per megawatt
        and therefore the core loss, which the waterfall will show.
    pads_per_feeder, feeder_count:
        Eight pad-mounts per circuit across five circuits. Eight 2.5 MW
        inverters put about 20 MW on a 34.5 kV circuit, which is 340 A -
        inside the rating of 1000 kcmil aluminium with enough margin that
        the circuit is not the binding constraint. Ten would not be.
    Other Parameters
    ----------------
    string_length_m:
        90 m one-way. A tracker row is 80-100 m long and the home run goes
        from the far end of the row to a combiner near its centre, so this
        is a row half-length plus the run to the combiner.
    combiner_length_m:
        120 m from the combiner group to the inverter, which is roughly the
        half-diagonal of the area one 1.25 MW inverter serves at the ground
        coverage ratios these plants use.
    span_length_m:
        350 m between pad-mounts along the collection circuit. Each
        inverter block occupies 5-6 acres at typical ground coverage, so a
        2.5 MW pad-mount covers something like 12 acres, and 350 m is the
        spacing that implies.
    getaway_length_m:
        600 m from the first pad-mount on each circuit back to the
        substation. Four circuits radiating from a substation placed near
        the site centroid.

    Notes
    -----
    The lengths above are the model's free parameters and they move the
    collection loss roughly linearly. Doubling every length roughly doubles
    the ``I²R`` while leaving the transformer core loss untouched, which is
    itself a useful thing to be able to show — and is why
    ``benchmarks/collection_loss.py`` sweeps them rather than quoting one
    number.
    """
    if modules_per_string is None:
        modules_per_string = choose_modules_per_string(
            module,
            inverter,
            design_temp_min_c=design_temp_min_c,
            design_temp_cell_max_c=design_temp_cell_max_c,
        )
    if strings_per_block is None:
        strings_per_block = choose_strings_per_block(
            module, inverter, modules_per_string, dc_ac_target=dc_ac_target
        )
    if combiner_parallel_sets is None:
        # The combiner-to-inverter run carries the whole array, so it is
        # sized on array short-circuit current with the DC source-circuit
        # factor - not on the current the inverter will actually accept.
        combiner_parallel_sets = choose_parallel_sets(
            module.i_sc_ref * strings_per_block, combiner_conductor
        )
    if lv_parallel_sets is None:
        # An AC output circuit takes the continuous-load factor only.
        lv_current = inverter.paco_w / (SQRT3 * inverter.vac_v * abs(power_factor))
        lv_parallel_sets = choose_parallel_sets(lv_current, lv_conductor, factor=1.25)

    string = StringDesign(
        module=module,
        modules_per_string=modules_per_string,
        conductor=string_conductor,
        length_m=string_length_m,
    )
    block = ArrayBlock(
        string=string,
        strings_per_block=strings_per_block,
        inverter=inverter,
        combiner_conductor=combiner_conductor,
        combiner_length_m=combiner_length_m,
        combiner_parallel_sets=combiner_parallel_sets,
    )

    feeders = []
    for f in range(feeder_count):
        prefix = f"f{f + 1}"
        # The collection-bus end of the circuit. It carries no generation of
        # its own; it exists so that the getaway cable has two ends.
        nodes = [FeederNode(name=f"{prefix}-bus", parent=None, segment=None)]
        for p in range(pads_per_feeder):
            pad = PadMount(
                transformer=pad_transformer,
                blocks=tuple(block for _ in range(blocks_per_pad)),
                lv_conductor=lv_conductor,
                lv_length_m=lv_length_m,
                lv_parallel_sets=lv_parallel_sets,
            )
            nodes.append(
                FeederNode(
                    name=f"{prefix}-pad{p + 1}",
                    parent=f"{prefix}-bus" if p == 0 else f"{prefix}-pad{p}",
                    segment=FeederSegment(
                        conductor=mv_conductor,
                        # The first span is the getaway back to the
                        # substation; the rest are hops along the chain.
                        length_m=getaway_length_m if p == 0 else span_length_m,
                    ),
                    pad_mounts=(pad,),
                )
            )
        feeders.append(Feeder(name=f"feeder-{f + 1}", nodes=tuple(nodes)))

    return PlantDesign(
        name=name,
        feeders=tuple(feeders),
        substation=Substation(
            gsu=gsu,
            poi_limit_mw=poi_limit_mw,
            # Taken from the transformer rather than defaulted, so a design
            # cannot describe itself as interconnecting at 115 kV while
            # holding a 230 kV step-up.
            poi_kv=gsu.primary_kv,
        ),
        power_factor=power_factor,
        auxiliary_kw=auxiliary_kw,
    )

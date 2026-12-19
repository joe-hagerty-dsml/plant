"""Run a plant: weather in, a closed loss waterfall out.

This is the assembly. :mod:`plant.convert` turns irradiance and temperature
into module power, :mod:`plant.electrical.dc` turns module power into an
inverter's DC terminal conditions, :mod:`plant.electrical.network` moves AC
power up the collection circuit, and this module walks the single line from
one end to the other keeping the books.

**The books are kept by telescoping, not by addition.** Each loss is defined
as the difference between two adjacent points on the chain, so the categories
sum to the gap between the ends by construction rather than by luck. That is
why :meth:`~plant.electrical.losses.LossWaterfall.check` can assert closure to
a microwatt instead of to a percentage, and why it is called before this
function returns: a decomposition that does not close is a bug, and a bug that
reaches a report is one somebody will quote.

**Curtailment is solved for, not clipped off the end.** When the plant would
exceed its interconnection limit, the inverters back down — so the current in
every conductor upstream falls, and so do the ``I²R`` losses. Taking the
unconstrained answer and truncating it at the limit would report the losses of
a plant running flat out while reporting the energy of one that was not. Here
the DC is scaled by a factor solved for per interval, and the whole AC chain
re-evaluated at the reduced loading. The factor converges in three passes
because the losses it is chasing are a per cent of the quantity being scaled.

**What the simulation will not do is hide a violation.** Conductors over
ampacity, voltages outside the ANSI band, open-circuit voltage above the
inverter's absolute maximum: all are counted and reported, none silently
changes the physics. A model that curtails to respect a thermal rating is
reporting the output of a different plant from the one it was given.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from plant.convert import iam as iam_models
from plant.convert import thermal
from plant.convert.inverter import unclipped_ac_w
from plant.electrical.dc import BlockDC, solve_block
from plant.electrical.losses import LossWaterfall
from plant.electrical.network import FeederFlow, solve_feeder
from plant.electrical.topology import ArrayBlock, PadMount, PlantDesign
from plant.hazard.performance import Derates

__all__ = ["Weather", "PlantResult", "simulate"]

SQRT3 = float(np.sqrt(3.0))

#: Conductor temperatures used where the model does not solve for them.
#: The LV run is in air beside a hot inverter; the MV collection circuit is
#: direct-buried and thermally slow, so it sits near soil temperature for most
#: of the year rather than tracking the air.
LV_CONDUCTOR_TEMP_C = 60.0
MV_CONDUCTOR_TEMP_C = 50.0

#: Winding temperature used for the transformer loss correction. Transformers
#: are thermally slow and a PV plant's daily peak is short, so the windings
#: never reach the 85 C the loss is rated at.
WINDING_TEMP_C = 65.0


@dataclass(frozen=True)
class Weather:
    """The forcing a run needs, already in the plane of the array.

    Phase 3 is what produces these from a reanalysis and a site; until then
    they are an input. That split is deliberate rather than temporary — the
    electrical model should not know where its irradiance came from.

    Parameters
    ----------
    poa_global:
        Plane-of-array global irradiance, W/m2. Used for cell temperature,
        because reflected light still deposits its energy in the module as
        heat.
    temp_air, wind_speed:
        Ambient in C and wind at module height in m/s. Not at 10 m: see the
        note in :mod:`plant.convert.thermal`.
    aoi_deg:
        Angle of incidence, for the reflection correction. When given,
        effective irradiance is ``poa_global`` times the physical IAM; when
        ``None`` the two are equal and the 2-3% of annual energy that
        reflection costs is simply absent from the run. Stated rather than
        defaulted silently, because the difference is larger than most of
        the collection losses this package exists to resolve.
    interval_hours:
        Length of each step. 1.0 for hourly, 0.25 for 15-minute.
    mount:
        Which Sandia thermal fit to use. See
        :data:`plant.convert.thermal.SAPM_MOUNTS`.
    """

    poa_global: np.ndarray
    temp_air: np.ndarray
    wind_speed: np.ndarray
    aoi_deg: np.ndarray | None = None
    interval_hours: float = 1.0
    mount: str = "open_rack_glass_polymer"

    def __post_init__(self) -> None:
        shapes = {
            np.shape(self.poa_global),
            np.shape(self.temp_air),
            np.shape(self.wind_speed),
        }
        if len(shapes) != 1:
            raise ValueError(f"weather series have different shapes: {sorted(shapes)}")
        if self.interval_hours <= 0:
            raise ValueError("interval_hours must be positive")

    def __len__(self) -> int:
        return int(np.size(self.poa_global))

    @property
    def effective_irradiance(self) -> np.ndarray:
        """POA after reflection off the cover glass."""
        poa = np.asarray(self.poa_global, dtype=float)
        if self.aoi_deg is None:
            return poa
        return poa * iam_models.physical(np.asarray(self.aoi_deg, dtype=float))

    @property
    def temp_cell(self) -> np.ndarray:
        return thermal.sapm_cell(
            self.poa_global, self.temp_air, self.wind_speed, self.mount
        )


@dataclass(frozen=True)
class _SolvedBlock:
    """One inverter block's DC solution, with enough context to place it.

    The pad-mount is identified by where it sits rather than by object
    identity, because two pad-mounts with identical parts and lengths are
    equal frozen dataclasses and would otherwise collide in a dictionary -
    silently merging two transformers into one, which halves the core loss
    and is exactly the sort of error the waterfall's closure check cannot
    see, since it closes either way.
    """

    feeder: str
    node: str
    pad_id: tuple
    pad: PadMount
    block: ArrayBlock
    dc: BlockDC


@dataclass(frozen=True)
class PlantResult:
    """A solved year: the waterfall, the network state, and the violations.

    Parameters
    ----------
    waterfall:
        The closed loss decomposition. The headline.
    feeders:
        Solved flow per collection circuit, for voltage and loading.
    curtailment_factor:
        The fraction of available DC the plant was allowed to use, per
        interval. 1.0 whenever the POI limit was not binding.
    violations:
        Counts of the things a design review would ask about. Each is a
        count of intervals, except the voltage extremes.
    """

    waterfall: LossWaterfall
    feeders: dict[str, FeederFlow]
    curtailment_factor: np.ndarray
    violations: dict[str, float]
    design: PlantDesign

    def summary(self) -> str:
        parts = [
            self.design.describe(),
            "",
            self.waterfall.table(),
            "",
            "## Network and violations",
            "",
        ]
        for name, flow in self.feeders.items():
            node, value = flow.worst_node()
            parts.append(
                f"- feeder `{name}`: voltage {flow.min_voltage_pu:.4f}–"
                f"{flow.max_voltage_pu:.4f} pu (worst {value:.4f} at `{node}`), "
                f"peak conductor loading {100 * flow.max_loading:.1f}%"
            )
        for key, value in sorted(self.violations.items()):
            parts.append(f"- {key}: {value:,.0f}")
        return "\n".join(parts)


def _accumulate(total: np.ndarray | None, addition: np.ndarray) -> np.ndarray:
    return addition.copy() if total is None else total + addition


def simulate(
    design: PlantDesign,
    weather: Weather,
    *,
    derates: Derates | None = None,
    thermal_iterations: int = 2,
    curtailment_iterations: int = 3,
) -> PlantResult:
    """Walk the single line from the modules to the POI, keeping the books.

    Parameters
    ----------
    design:
        The plant. See :mod:`plant.electrical.topology`.
    weather:
        The forcing, already in the plane of the array.
    derates:
        Per-interval hazard derates from
        :func:`plant.hazard.performance.from_forcing`. ``None`` runs the
        plant with no hazard channel at all, which reproduces the phase 2
        numbers exactly. When given, its soiling series replaces
        ``design.soiling_derate`` — passing both is an error rather than a
        silent product, because two soiling numbers multiplied together is
        not a soiling number.
    thermal_iterations:
        Passes of the DC conductor-temperature fixed point.
    curtailment_iterations:
        Passes of the POI-limit fixed point. Each pass rescales the DC and
        re-evaluates the AC chain, so the losses reported during a curtailed
        interval are the losses of the curtailed plant.

    Returns
    -------
    PlantResult
        Whose waterfall has already passed
        :meth:`~plant.electrical.losses.LossWaterfall.check`.
    """
    ee = weather.effective_irradiance
    tc = weather.temp_cell
    ta = np.asarray(weather.temp_air, dtype=float)
    shape = np.shape(ee)
    zeros = np.zeros(shape)

    # ------------------------------------------------------------------
    # DC: one solve per inverter block, then the two assumed derates.
    # ------------------------------------------------------------------
    solved_blocks: list[_SolvedBlock] = []
    ideal = zeros.copy()
    dc_wiring = zeros.copy()
    dc_displacement = zeros.copy()
    dc_window = zeros.copy()
    dc_current_limit = zeros.copy()
    over_vdc_max_intervals = 0.0
    below_window_intervals = 0.0
    above_window_intervals = 0.0

    # Every block on a real plant is the same block, and the DC solve is
    # the expensive part of the run: two thermal passes, each with a
    # Lambert W curve solve and a golden-section search over 8,760 hours.
    # Solving it forty times for forty identical blocks is forty times the
    # work for one answer. The blocks are frozen dataclasses, so equality is
    # structural and the cache key is the block itself.
    cache: dict[ArrayBlock, BlockDC] = {}

    for feeder in design.feeders:
        for node in feeder.nodes:
            for pad_index, pad in enumerate(node.pad_mounts):
                for block in pad.blocks:
                    solved = cache.get(block)
                    if solved is None:
                        solved = solve_block(
                            block, ee, tc, ta, thermal_iterations=thermal_iterations
                        )
                        cache[block] = solved
                    solved_blocks.append(
                        _SolvedBlock(
                            feeder=feeder.name,
                            node=node.name,
                            pad_id=(feeder.name, node.name, pad_index),
                            pad=pad,
                            block=block,
                            dc=solved,
                        )
                    )
                    ideal += solved.ideal_w
                    dc_wiring += solved.wiring_w
                    dc_displacement += solved.displacement_w
                    dc_window += solved.window_w
                    dc_current_limit += solved.current_limit_w
                    over_vdc_max_intervals += float(np.sum(solved.hours_over_vdc_max))
                    below_window_intervals += float(np.sum(solved.hours_below_window))
                    above_window_intervals += float(np.sum(solved.hours_above_window))

    if not solved_blocks:
        raise ValueError("the design has no inverter blocks")

    # The four DC-side derates, applied in the order the physical effects
    # occur and each reported as its own category. Soiling, snow and stow
    # come from the weather when hazard forcing is supplied and are
    # assumptions otherwise; mismatch is always an assumption.
    #
    # Applying them to power rather than to irradiance is a documented
    # approximation: the two differ by the module's efficiency-versus-
    # irradiance curve, under a tenth of a per cent at realistic levels, and
    # doing it properly would cost a second single-diode solve over every
    # block and every hour.
    available = sum(entry.dc.p_dc_w for entry in solved_blocks)

    if derates is not None:
        if len(derates) != available.size:
            raise ValueError(
                f"derates cover {len(derates)} intervals and the weather covers "
                f"{available.size}"
            )
        if design.soiling_derate != 1.0:
            raise ValueError(
                "both a soiling series and PlantDesign.soiling_derate were "
                f"given ({design.soiling_derate}). Two soiling numbers "
                "multiplied together is not a soiling number: drop one."
            )
        soiling_keep = derates.soiling
        snow_keep = derates.snow
        stow_keep = derates.stow
        ac_derate = derates.inverter_ac
    else:
        soiling_keep = np.full(shape, design.soiling_derate)
        snow_keep = np.ones(shape)
        stow_keep = np.ones(shape)
        ac_derate = np.ones(shape)

    soiling = available * (1.0 - soiling_keep)
    after_soiling = available - soiling
    snow = after_soiling * (1.0 - snow_keep)
    after_snow = after_soiling - snow
    stow = after_snow * (1.0 - stow_keep)
    after_stow = after_snow - stow
    mismatch = after_stow * (1.0 - design.mismatch_derate)
    usable = after_stow - mismatch

    scale = np.where(available > 0.0, usable / np.where(available > 0.0, available, 1.0), 0.0)

    # ------------------------------------------------------------------
    # The AC chain, as a function of how much DC the plant is allowed to use.
    # ------------------------------------------------------------------
    pf = abs(design.power_factor)
    aux_w = design.auxiliary_kw * 1000.0
    # A buried collection circuit sits near soil temperature, so the model
    # assumes one value unless a hazard forcing series says otherwise.
    mv_temp = (
        MV_CONDUCTOR_TEMP_C
        if derates is None or derates.conductor_temp_c is None
        else derates.conductor_temp_c
    )

    def ac_chain(fraction: np.ndarray) -> dict[str, object]:
        """Inverter terminals to the POI, at a given DC utilisation."""
        totals = {
            name: zeros.copy()
            for name in (
                "inverter_conversion",
                "inverter_clipping",
                "inverter_tare",
                "inverter_below_start",
                "lv_cable",
                "pad_no_load",
                "pad_load",
            )
        }
        lv_overload = 0.0
        injection: dict[str, dict[str, np.ndarray]] = {f.name: {} for f in design.feeders}

        by_pad: dict[tuple, list[_SolvedBlock]] = {}
        for entry in solved_blocks:
            by_pad.setdefault(entry.pad_id, []).append(entry)

        for entries in by_pad.values():
            pad = entries[0].pad
            pad_ac = zeros.copy()

            for entry in entries:
                inverter = entry.block.inverter
                p_dc = entry.dc.p_dc_w * scale * fraction
                v_dc = entry.dc.v_dc_v

                # Below its starting power the unit is a load, not a source.
                # The DC present at that moment is lost and the tare is drawn,
                # and both are their own categories so a night hour is
                # legible rather than a small negative number.
                operating = p_dc >= inverter.pso_w
                unclipped = unclipped_ac_w(inverter, p_dc, v_dc)
                # The ambient derate lowers the *rating*, not the power, so
                # it costs energy only in the intervals that were clipping
                # anyway. A hot afternoon under thin cloud costs nothing.
                rating = inverter.paco_w * ac_derate
                clipped = np.minimum(unclipped, rating)

                totals["inverter_conversion"] += np.where(operating, p_dc - unclipped, 0.0)
                totals["inverter_clipping"] += np.where(
                    operating, np.maximum(unclipped - clipped, 0.0), 0.0
                )
                totals["inverter_below_start"] += np.where(operating, 0.0, p_dc)
                totals["inverter_tare"] += np.where(operating, 0.0, abs(inverter.pnt_w))
                p_ac = np.where(operating, clipped, -abs(inverter.pnt_w))

                # The LV run is three-phase, so the per-phase resistance is
                # used directly. Night tare still draws current through it and
                # still dissipates, which is why the magnitude sets the
                # current and the loss is subtracted in both directions.
                r_lv = pad.lv_resistance_ohm(LV_CONDUCTOR_TEMP_C)
                current = np.abs(p_ac) / (SQRT3 * inverter.vac_v * pf)
                loss = 3.0 * current**2 * r_lv
                totals["lv_cable"] += loss
                lv_overload += float(np.sum(current > pad.lv_ampacity_a))
                pad_ac += p_ac - loss

            transformer = pad.transformer
            loading = np.abs(pad_ac) / (pf * transformer.kva * 1000.0)
            no_load = np.full(shape, transformer.no_load_loss_w)
            load_at_rating = (
                transformer.losses_w(1.0, winding_temp_c=WINDING_TEMP_C)
                - transformer.no_load_loss_w
            )
            load = load_at_rating * loading**2
            totals["pad_no_load"] += no_load
            totals["pad_load"] += load

            delivered = pad_ac - no_load - load
            bucket = injection[entries[0].feeder]
            node_name = entries[0].node
            bucket[node_name] = bucket.get(node_name, zeros.copy()) + delivered

        flows = {
            f.name: solve_feeder(
                f,
                injection[f.name],
                power_factor=design.power_factor,
                conductor_temp_c=mv_temp,
            )
            for f in design.feeders
        }
        mv_loss = sum(flow.loss_w for flow in flows.values())
        at_bus = sum(flow.delivered_w for flow in flows.values())

        gsu = design.substation.gsu
        gsu_loading = np.abs(at_bus) / (pf * gsu.kva * 1000.0)
        gsu_no_load = np.full(shape, gsu.no_load_loss_w)
        gsu_load_at_rating = (
            gsu.losses_w(1.0, winding_temp_c=WINDING_TEMP_C) - gsu.no_load_loss_w
        )
        gsu_load = gsu_load_at_rating * gsu_loading**2

        return {
            **totals,
            "mv_feeder": mv_loss,
            "gsu_no_load": gsu_no_load,
            "gsu_load": gsu_load,
            "auxiliary": np.full(shape, aux_w),
            "net": at_bus - gsu_no_load - gsu_load - aux_w,
            "flows": flows,
            "lv_overload": lv_overload,
        }

    # ------------------------------------------------------------------
    # Solve the curtailment factor, then take the chain at that factor.
    # ------------------------------------------------------------------
    limit_w = design.substation.poi_limit_mw * 1e6
    fraction = np.ones(shape)
    chain = ac_chain(fraction)

    for _ in range(max(0, curtailment_iterations)):
        net = chain["net"]
        over = net > limit_w
        if not np.any(over):
            break
        with np.errstate(divide="ignore", invalid="ignore"):
            adjust = np.where(over, limit_w / np.where(net > 0, net, 1.0), 1.0)
        fraction = np.clip(fraction * adjust, 0.0, 1.0)
        chain = ac_chain(fraction)

    curtailment = usable * (1.0 - fraction)

    waterfall = LossWaterfall(
        ideal_dc_w=ideal,
        net_poi_w=chain["net"],
        soiling_w=soiling,
        snow_w=snow,
        stow_w=stow,
        mismatch_w=mismatch,
        dc_wiring_w=dc_wiring,
        dc_displacement_w=dc_displacement,
        dc_window_w=dc_window,
        dc_current_limit_w=dc_current_limit,
        curtailment_w=curtailment,
        inverter_below_start_w=chain["inverter_below_start"],
        inverter_conversion_w=chain["inverter_conversion"],
        inverter_clipping_w=chain["inverter_clipping"],
        inverter_tare_w=chain["inverter_tare"],
        lv_cable_w=chain["lv_cable"],
        pad_no_load_w=chain["pad_no_load"],
        pad_load_w=chain["pad_load"],
        mv_feeder_w=chain["mv_feeder"],
        gsu_no_load_w=chain["gsu_no_load"],
        gsu_load_w=chain["gsu_load"],
        auxiliary_w=chain["auxiliary"],
        interval_hours=weather.interval_hours,
        notes=_notes(design, derates),
    )
    waterfall.check()

    flows: dict[str, FeederFlow] = chain["flows"]
    violations = {
        "intervals with Voc above the inverter maximum": over_vdc_max_intervals,
        "intervals below the MPPT window": below_window_intervals,
        "intervals above the MPPT window": above_window_intervals,
        "intervals with an LV run over ampacity": chain["lv_overload"],
        "intervals curtailed at the POI limit": float(np.sum(fraction < 1.0)),
        "MV segments over ampacity at some interval": float(
            sum(
                int(np.any(segment.loading > 1.0))
                for flow in flows.values()
                for segment in flow.segments
            )
        ),
        "worst feeder voltage, pu": max(flow.max_voltage_pu for flow in flows.values()),
    }

    return PlantResult(
        waterfall=waterfall,
        feeders=flows,
        curtailment_factor=fraction,
        violations=violations,
        design=design,
    )


def _notes(design: PlantDesign, derates: Derates | None = None) -> tuple[str, ...]:
    notes = [
        "Balanced three-phase; phase unbalance needs the unbalanced solver in "
        "phase 4 and is not estimated here.",
        "Module mismatch and row-to-row shading are not modelled from geometry; "
        "see `mismatch_derate`.",
    ]
    if derates is None and design.soiling_derate == 1.0:
        notes.append(
            "No hazard forcing and `soiling_derate = 1.0`: soiling, snow and "
            "stow are all absent, so the result is a clean-array upper bound."
        )
    if derates is not None and derates.assumed:
        notes.append(
            "Hazard derates computed from the weather, with assumed rates for: "
            + ", ".join(derates.assumed)
            + "."
        )
    representative = any(
        p.transformer.provenance.representative for p in design.pad_mounts
    )
    if representative:
        notes.append(
            "Transformer and conductor data are representative values for the "
            "class, not quotes for specific parts."
        )
    return tuple(notes)

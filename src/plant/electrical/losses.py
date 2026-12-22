"""The loss waterfall: where the energy went, by cause.

A collection system is conventionally given as a derate. This gives it as a
list, and the list has a property that a derate cannot have: it adds up. Every category is
watts of *ideal DC foregone*, measured against the same ceiling, so

.. code-block:: text

    ideal DC  −  Σ losses  =  net at the point of interconnection

holds to float precision rather than to a tolerance. That identity is what
makes the waterfall worth reading: if it did not close, any individual
category could be wrong by the amount of the gap and nobody would know which.

**Net energy can be negative, and that is the point.** Transformer core loss
and inverter night tare run through the dark hours. A plant exports negative
power at 3 a.m., and a model built on multiplicative derates — which can only
scale a positive number down — structurally cannot say so. Here those hours
fall straight out of the arithmetic.

**Two categories are assumptions, not parts, and they are labelled.**
Soiling and mismatch are carried as explicit multiplicative derates on
:class:`~plant.electrical.topology.PlantDesign`, default 1.0 meaning absent.
:meth:`LossWaterfall.assumption_share` reports how much of the total loss came
from them, so a reader can see at a glance whether a result is mostly physics
or mostly a pair of numbers somebody typed.
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields

import numpy as np

__all__ = ["LossWaterfall", "LOSS_LABELS", "ASSUMED_CATEGORIES"]

#: Reading order for the waterfall: the order energy actually meets each loss
#: walking the single line from the module to the point of interconnection.
LOSS_LABELS: dict[str, str] = {
    "soiling_w": "soiling",
    "snow_w": "snow cover",
    "stow_w": "tracker stow",
    "mismatch_w": "module mismatch (assumed derate)",
    "dc_wiring_w": "DC wiring I2R",
    "dc_displacement_w": "MPP displacement by wiring",
    "dc_window_w": "outside the MPPT window",
    "dc_current_limit_w": "inverter DC current limit",
    "curtailment_w": "curtailed at the POI limit",
    "inverter_below_start_w": "DC below inverter starting power",
    "inverter_conversion_w": "inverter conversion",
    "inverter_clipping_w": "inverter AC clipping",
    "inverter_tare_w": "inverter night tare",
    "lv_cable_w": "LV cable I2R",
    "pad_no_load_w": "pad-mount core loss",
    "pad_load_w": "pad-mount winding loss",
    "mv_feeder_w": "MV collection I2R",
    "gsu_no_load_w": "GSU core loss",
    "gsu_load_w": "GSU winding loss",
    "auxiliary_w": "site auxiliary load",
}

#: The categories that come from a typed-in factor rather than from a part or
#: from the weather. ``soiling_w``, ``snow_w`` and ``stow_w`` are *not* here:
#: with hazard forcing they are computed from precipitation, snowfall and wind
#: - though the rates they are computed with are assumptions in their own
#: right, which :attr:`plant.hazard.performance.Derates.assumed` tracks
#: separately. Without forcing, soiling falls back to the scalar derate on
#: PlantDesign and is an assumption; the simulation adds it to this set for
#: that run rather than leaving the label wrong.
ASSUMED_CATEGORIES = frozenset({"mismatch_w", "auxiliary_w"})


@dataclass(frozen=True)
class LossWaterfall:
    """Every loss category as a time series in watts, plus the two endpoints.

    All loss fields are non-negative. ``ideal_dc_w`` and ``net_poi_w`` are the
    ceiling and the result; everything between them is a loss.
    """

    ideal_dc_w: np.ndarray
    net_poi_w: np.ndarray

    soiling_w: np.ndarray
    snow_w: np.ndarray
    stow_w: np.ndarray
    mismatch_w: np.ndarray
    dc_wiring_w: np.ndarray
    dc_displacement_w: np.ndarray
    dc_window_w: np.ndarray
    dc_current_limit_w: np.ndarray
    curtailment_w: np.ndarray
    inverter_below_start_w: np.ndarray
    inverter_conversion_w: np.ndarray
    inverter_clipping_w: np.ndarray
    inverter_tare_w: np.ndarray
    lv_cable_w: np.ndarray
    pad_no_load_w: np.ndarray
    pad_load_w: np.ndarray
    mv_feeder_w: np.ndarray
    gsu_no_load_w: np.ndarray
    gsu_load_w: np.ndarray
    auxiliary_w: np.ndarray

    interval_hours: float = 1.0
    notes: tuple[str, ...] = field(default_factory=tuple)

    # ------------------------------------------------------------------
    # The identity
    # ------------------------------------------------------------------

    def categories(self) -> tuple[str, ...]:
        """Loss field names, in the order energy meets them."""
        return tuple(LOSS_LABELS)

    def loss_array(self, name: str) -> np.ndarray:
        return getattr(self, name)

    def total_loss_w(self) -> np.ndarray:
        """Every category summed, per interval."""
        return sum(self.loss_array(n) for n in self.categories())

    def residual_w(self) -> np.ndarray:
        """``ideal − Σ losses − net``. Zero, to float precision.

        Not approximately zero: the categories are defined as differences
        along one chain, so they telescope. A non-zero residual means a term
        was computed from something other than the chain, which is a bug and
        not a modelling choice.
        """
        return self.ideal_dc_w - self.total_loss_w() - self.net_poi_w

    def check(self, atol_w: float = 1e-6) -> None:
        """Raise if the waterfall does not close, or if a loss went negative.

        Called by :func:`plant.electrical.simulate.simulate` before it
        returns, so a broken decomposition cannot reach a report.
        """
        worst = float(np.max(np.abs(self.residual_w())))
        if worst > atol_w:
            raise AssertionError(
                f"the loss waterfall does not close: worst residual {worst:.6g} W. "
                "Every category is defined as a step along one chain, so this is a "
                "bug in the chain rather than a tolerance to widen."
            )
        for name in self.categories():
            low = float(np.min(self.loss_array(name)))
            if low < -atol_w:
                raise AssertionError(
                    f"loss category {name!r} went negative ({low:.6g} W). A negative "
                    "loss is energy created; the usual cause is an empirical fit "
                    "evaluated outside the range it was fitted on."
                )

    # ------------------------------------------------------------------
    # Energy
    # ------------------------------------------------------------------

    def energy_mwh(self, name: str) -> float:
        """One category's energy over the whole series, in MWh."""
        return float(np.sum(self.loss_array(name))) * self.interval_hours / 1e6

    @property
    def ideal_mwh(self) -> float:
        return float(np.sum(self.ideal_dc_w)) * self.interval_hours / 1e6

    @property
    def net_mwh(self) -> float:
        return float(np.sum(self.net_poi_w)) * self.interval_hours / 1e6

    @property
    def performance_ratio(self) -> float:
        """Net at the POI over ideal DC.

        Not the industry's performance ratio, which is measured against
        nameplate times plane-of-array insolation and therefore folds the
        module's own temperature and irradiance behaviour into the number.
        This one is measured against what the modules actually produced at
        their own maximum power points, so it isolates everything *after*
        the module — which is the part of the plant this package models.
        """
        return self.net_mwh / self.ideal_mwh if self.ideal_mwh else float("nan")

    def share(self, name: str, where: np.ndarray | None = None) -> float:
        """One category as a fraction of ideal DC energy.

        ``where`` restricts both the numerator and the denominator to a
        subset of intervals. The use for it is the difference between a
        design-point figure and an energy-weighted one: ``I²R`` grows with
        the square of loading, so a loss that is 1% of output at the annual
        peak is a much smaller fraction of annual energy. Published loss
        allowances are usually the first kind and are usually applied as if
        they were the second, which is a mistake worth being able to
        measure rather than assert.
        """
        loss = self.loss_array(name)
        ideal = self.ideal_dc_w
        if where is not None:
            loss, ideal = loss[where], ideal[where]
        total = float(np.sum(ideal))
        return float(np.sum(loss)) / total if total else float("nan")

    def peak_mask(self, quantile: float = 0.99) -> np.ndarray:
        """The intervals above a quantile of ideal DC output.

        The design-point view. ``0.99`` is the top 1% of generating hours,
        which for a clear-sky year is the clear noons the conductor was
        sized for.
        """
        generating = self.ideal_dc_w > 0.0
        if not np.any(generating):
            return generating
        threshold = float(np.quantile(self.ideal_dc_w[generating], quantile))
        return self.ideal_dc_w >= threshold

    COLLECTION_CATEGORIES = (
        "lv_cable_w",
        "pad_no_load_w",
        "pad_load_w",
        "mv_feeder_w",
        "gsu_no_load_w",
        "gsu_load_w",
    )

    def collection_share_where(self, where: np.ndarray | None = None) -> float:
        """The collection subtotal over a subset of intervals."""
        return sum(self.share(n, where) for n in self.COLLECTION_CATEGORIES)

    @property
    def collection_share(self) -> float:
        """Everything between the inverter's AC terminals and the POI.

        This is the number the 2-4% validation gate in ``docs/ROADMAP.md``
        applies to: LV cable, both transformers, and the MV collection
        circuit. Curtailment and inverter losses are excluded because
        neither is a collection loss — the first is a contract and the
        second is a conversion.
        """
        return self.collection_share_where(None)

    @property
    def assumption_share(self) -> float:
        """The fraction of total loss that came from a typed-in factor.

        A result where this is large is mostly a restatement of its own
        inputs. Reported rather than hidden so a reader can tell.
        """
        total = sum(self.energy_mwh(n) for n in self.categories())
        if not total:
            return 0.0
        return sum(self.energy_mwh(n) for n in ASSUMED_CATEGORIES) / total

    # ------------------------------------------------------------------
    # Reporting
    # ------------------------------------------------------------------

    def table(self, *, hide_zero: bool = True) -> str:
        """The waterfall as a markdown table, largest loss last.

        Printed in chain order rather than sorted by size, because the
        order is information: it says where in the plant the energy went,
        and a sorted list loses that.
        """
        rows = [
            "| step | MWh | % of ideal DC |",
            "|---|---:|---:|",
            f"| ideal DC at the module maximum power points | {self.ideal_mwh:,.0f} | 100.00% |",
        ]
        for name in self.categories():
            energy = self.energy_mwh(name)
            if hide_zero and abs(energy) < 1e-9:
                continue
            marker = " *" if name in ASSUMED_CATEGORIES else ""
            rows.append(
                f"| {LOSS_LABELS[name]}{marker} | −{energy:,.0f} | "
                f"−{100 * self.share(name):.2f}% |"
            )
        rows.append(
            f"| **net at the POI** | **{self.net_mwh:,.0f}** | "
            f"**{100 * self.performance_ratio:.2f}%** |"
        )
        rows.append("")
        rows.append("`*` assumed derate, not computed from a part.")
        rows.append(
            f"Collection system (LV cable to POI, excluding conversion and "
            f"curtailment): **{100 * self.collection_share:.2f}%**."
        )
        if self.notes:
            rows.append("")
            rows.extend(f"- {note}" for note in self.notes)
        return "\n".join(rows)

    def __len__(self) -> int:
        return int(np.size(self.ideal_dc_w))

    @staticmethod
    def field_names() -> tuple[str, ...]:
        return tuple(f.name for f in fields(LossWaterfall))

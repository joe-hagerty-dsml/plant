"""Battery storage, which the suite already models — so this is an adapter.

``pack`` has the cell chemistry, the pack topology, the open-circuit voltage
curves, the degradation models and the Sandia converter model. ``arb`` has the
dispatch, the degradation-aware cycle costing and the capture-rate backtests.
Writing battery physics here would be writing it a third time.

What is genuinely missing is the *plant-level* view: a battery as a block in
an electrical network, with an efficiency that depends on C-rate and cell
temperature the way every other technology in :mod:`plant.tech.storage`
depends on its own state, so that a plant holding a battery and a plant
holding a compressed-air cavern can be compared on the same terms.

So :class:`BatteryStore` implements the :class:`~plant.tech.base.Store`
interface and sources its numbers from ``pack`` when ``pack`` is installed,
and from explicit arguments when it is not. **Neither import happens at module
load.** A technology layer that could not be used without a battery library
would be the wrong shape, and ``pack`` and ``arb`` are optional extras.

**The C-rate dependence is the point.** A lithium pack's round-trip
efficiency is quoted at C/3 and is quoted as a constant. It is neither: the
loss is ``I²R`` in the cell, so it goes as the square of current, and at 1C a
pack that is 94% one-way at C/3 is nearer 90%. A four-hour asset cycling at
0.25C lives in a different place on that curve from a one-hour asset cycling
at 1C, and a model that uses one number for both will mis-rank them.

**And the temperature dependence runs the other way from intuition.** Cell
resistance falls as temperature rises, so a warm pack is *more* efficient —
and degrades faster. A plant model that only carries efficiency will conclude
that batteries should be run hot. :mod:`plant.hazard` is where the other half
of that trade lives, and ``pack``'s degradation models are where the cost of
being wrong about it is.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from plant.tech.base import Capability, Envelope, TechKind, Terminal
from plant.tech.storage import RoundTripStore

__all__ = ["BatteryStore", "CHEMISTRY_DEFAULTS"]


@dataclass(frozen=True)
class ChemistryDefaults:
    """Per-chemistry coefficients, for when ``pack`` is not installed.

    Parameters
    ----------
    converter_loss:
        Fractional loss in the power conversion system, roughly independent
        of rate. Around 0.02 for a modern grid-scale inverter.
    ohmic_loss_per_c:
        Fractional cell loss per unit of C-rate. This is the term that makes
        a one-hour asset and a four-hour asset different objects: the loss is
        ``I²R`` in the cell, so the *fractional* loss goes linearly with
        C-rate, and a pack that is 96% one-way at C/3 is nearer 92% at 1C.
        It is per chemistry because cell resistance is: lithium titanate's is
        a third of lithium iron phosphate's, which is exactly why LTO is the
        chemistry used for high-rate duty despite its poor energy density.
    temperature_coefficient:
        Fractional change in resistance per kelvin. Negative: a warm cell is
        a less resistive one.
    self_discharge_per_month:
        Fraction of stored energy lost standing. Small for every lithium
        chemistry and carried so the comparison with liquid air and
        flywheels is on the same footing.
    auxiliary_fraction:
        Thermal management and controls, as a fraction of rated power, drawn
        whenever the system is energized. For a liquid-cooled grid battery
        this is 1-2% of rating and it runs 8,760 hours a year — the same
        structural point as transformer core loss, and usually left out of a
        round-trip efficiency for the same reason.
    """

    converter_loss: float
    ohmic_loss_per_c: float
    temperature_coefficient: float
    self_discharge_per_month: float
    auxiliary_fraction: float


#: Representative values by chemistry. The names match ``pack.Chemistry``.
CHEMISTRY_DEFAULTS: dict[str, ChemistryDefaults] = {
    "LFP": ChemistryDefaults(
        converter_loss=0.020,
        ohmic_loss_per_c=0.055,
        temperature_coefficient=-0.012,
        self_discharge_per_month=0.02,
        auxiliary_fraction=0.0025,
    ),
    "NMC": ChemistryDefaults(
        converter_loss=0.020,
        ohmic_loss_per_c=0.045,
        temperature_coefficient=-0.013,
        self_discharge_per_month=0.03,
        auxiliary_fraction=0.0025,
    ),
    "LTO": ChemistryDefaults(
        # A third of LFP's cell resistance, which is what buys the rate
        # capability and the cycle life and costs the energy density.
        converter_loss=0.020,
        ohmic_loss_per_c=0.020,
        temperature_coefficient=-0.009,
        self_discharge_per_month=0.02,
        auxiliary_fraction=0.0035,
    ),
    "NCA": ChemistryDefaults(
        converter_loss=0.020,
        ohmic_loss_per_c=0.046,
        temperature_coefficient=-0.013,
        self_discharge_per_month=0.03,
        auxiliary_fraction=0.0025,
    ),
}


@dataclass
class BatteryStore(RoundTripStore):
    """A grid battery, with efficiency as a function of rate and temperature.

    Parameters
    ----------
    chemistry:
        Key into :data:`CHEMISTRY_DEFAULTS`, or whatever ``pack`` called it.
    cell_temperature_c:
        Default operating temperature, used when ``step`` is called without
        one. A thermally managed system holds 25-30 °C; an air-cooled one in
        Arizona does not.

    Notes
    -----
    The efficiency form is ``eta = 1 - converter_loss - ohmic_per_c * C``: a
    fixed converter term plus one linear in C-rate, because the loss is
    ``I²R`` in the cell and the *fractional* loss therefore goes as current.
    Splitting it that way matters — a single rate-scaled loss would make a
    high-rate chemistry look terrible at the rates it exists to serve, since
    its converter is no better than anyone else's while its cell resistance
    is a third of theirs.

    What this shape understates is the top of the range, where polarization
    and diffusion limits add to the pure ohmic term. ``pack``'s cell models
    carry those; this does not, and a 2C duty cycle is where the difference
    shows.
    """

    chemistry: str = "LFP"
    cell_temperature_c: float = 25.0
    reference_c_rate: float = 1.0 / 3.0
    _defaults: ChemistryDefaults | None = None

    def __post_init__(self) -> None:
        super().__post_init__()
        self._kind = TechKind.ELECTROCHEMICAL
        self._terminal = Terminal.AC_LV
        self._capabilities = frozenset(
            {
                Capability.DISPATCHABLE,
                Capability.INVERTER_BASED,
                Capability.FAST_FREQUENCY,
                Capability.GRID_FORMING,
            }
        )
        if self._defaults is None:
            key = str(self.chemistry).upper()
            if key not in CHEMISTRY_DEFAULTS:
                raise KeyError(
                    f"no defaults for chemistry {self.chemistry!r}; known: "
                    f"{sorted(CHEMISTRY_DEFAULTS)}. Pass _defaults explicitly, or "
                    "build from a pack SKU with from_pack_sku()."
                )
            self._defaults = CHEMISTRY_DEFAULTS[key]

    # ------------------------------------------------------------------
    @classmethod
    def from_pack_sku(
        cls,
        sku_key: str,
        *,
        power_w: float,
        energy_wh: float,
        label: str | None = None,
        **kwargs,
    ) -> BatteryStore:
        """Build from a ``pack`` battery SKU, importing ``pack`` on call.

        ``pack`` owns the cell data; this takes the chemistry and the
        topology from it and leaves the rest of the physics there. Raises a
        clear error rather than silently falling back when ``pack`` is
        absent, because a caller who named a SKU wanted that SKU.
        """
        try:
            from pack import get_sku  # noqa: PLC0415
        except ImportError as exc:  # pragma: no cover - depends on the install
            raise ImportError(
                "from_pack_sku() needs pack installed: pip install -e '.[storage]'. "
                "To model a battery without it, construct BatteryStore directly "
                "with a chemistry name."
            ) from exc

        sku = get_sku(sku_key)
        chemistry = str(getattr(sku.cell, "chemistry", "LFP"))
        return cls(
            label=label or f"BESS {sku_key}",
            power_w=power_w,
            energy_wh=energy_wh,
            chemistry=chemistry,
            **kwargs,
        )

    # ------------------------------------------------------------------
    @property
    def defaults(self) -> ChemistryDefaults:
        assert self._defaults is not None
        return self._defaults

    def c_rate(self, power_w: np.ndarray) -> np.ndarray:
        """Current as a multiple of the one-hour rate.

        Expressed in energy terms rather than amps, which is how a grid
        battery is specified and sized, and which avoids needing the pack
        voltage that ``pack`` would have to supply.
        """
        return np.abs(np.asarray(power_w, dtype=float)) / self.energy_wh

    def efficiency_at(
        self,
        power_w: np.ndarray,
        state_of_charge: np.ndarray,
        cell_temperature_c: float | np.ndarray | None = None,
        **conditions,
    ) -> np.ndarray:
        temperature = (
            self.cell_temperature_c
            if cell_temperature_c is None
            else np.asarray(cell_temperature_c, dtype=float)
        )
        rate = self.c_rate(power_w)
        defaults = self.defaults

        # Resistance falls as the cell warms, so a warm pack is the more
        # efficient one. The sign surprises people and is correct - and it
        # applies only to the ohmic term, not to the converter, which does
        # not care how warm the cells are.
        temperature_factor = np.maximum(
            1.0 + defaults.temperature_coefficient * (temperature - 25.0), 0.3
        )
        loss = defaults.converter_loss + (
            defaults.ohmic_loss_per_c * rate * temperature_factor
        )
        return np.clip(1.0 - loss, 1e-6, 1.0)

    def self_discharge_w(
        self, state_of_charge: np.ndarray, **conditions
    ) -> np.ndarray:
        """Cell self-discharge plus the auxiliary load, which is the larger.

        Thermal management runs whenever the system is energized, not only
        when it is cycling, so it belongs here alongside the cell's own
        leakage rather than in the conversion efficiency. For a four-hour
        system the auxiliary draw over a year is several times the
        self-discharge, and a round-trip efficiency quoted without it is
        quoting the pack rather than the plant.
        """
        soc = np.asarray(state_of_charge, dtype=float)
        defaults = self.defaults
        leakage = soc * self.energy_wh * defaults.self_discharge_per_month / (30.0 * 24.0)
        auxiliary = np.full(soc.shape, self.power_w * defaults.auxiliary_fraction)
        return leakage + auxiliary

    def envelope(self, state_of_charge: np.ndarray, **conditions) -> Envelope:
        """Full power across the whole window, which is the real advantage.

        Unlike every other technology here, a lithium system holds its
        rating from one end of its state-of-charge range to the other and
        reaches it in milliseconds. That is what it is for.
        """
        soc = np.asarray(state_of_charge, dtype=float)
        return Envelope(
            p_max_w=np.where(soc > self.soc_min, self.power_w, 0.0),
            p_min_w=np.where(soc < self.soc_max, -self.charge_limit_w, 0.0),
        )

    def decompose_loss(
        self, power_w: np.ndarray, state_of_charge: np.ndarray, gross_loss_w: np.ndarray
    ) -> dict[str, np.ndarray]:
        """Ohmic against converter, which are bought from different vendors."""
        rate = self.c_rate(power_w)
        defaults = self.defaults
        ohmic = defaults.ohmic_loss_per_c * rate
        converter_share = np.clip(
            defaults.converter_loss / np.maximum(defaults.converter_loss + ohmic, 1e-9),
            0.0,
            1.0,
        )
        return {
            f"{self.label}: converter": gross_loss_w * converter_share,
            f"{self.label}: cell resistance": gross_loss_w * (1.0 - converter_share),
        }

    def describe_against_pack(self) -> str:
        """What this model does and does not take from ``pack``.

        Written as a method rather than a docstring because it is the kind
        of thing a report should be able to print next to a result.
        """
        return (
            f"{self.label}: chemistry {self.chemistry}, "
            f"{self.power_w / 1e6:.1f} MW / {self.energy_wh / 1e6:.1f} MWh "
            f"({self.duration_h:.1f} h)\n"
            "  plant-level envelope and rate-dependent efficiency modelled here;\n"
            "  cell physics, degradation and converter detail belong to pack;\n"
            "  dispatch and cycle costing belong to arb."
        )

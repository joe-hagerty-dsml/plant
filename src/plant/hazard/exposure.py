"""Which perils reach which piece of a PV plant, and through which channel.

``hzrd``'s exposure mapping answers "which hazards does this asset care
about" for transmission and distribution equipment. A PV plant has different
equipment with different exposure, and the mapping below is that extension —
the table the plan asks for, with one correction to how the plan framed it.

**The plan listed asset classes against perils. The useful map needs a third
column: the channel.** A peril reaches an asset either by degrading its
*performance* — soiling cuts output every day and nothing breaks — or by
threatening its *survival* — a frost-heaved foundation is a repair. Those
need different mathematics and feed different places: performance goes
through :mod:`plant.hazard.performance` into the energy model, survival goes
through :mod:`plant.hazard.fragility` into ``rsk``. A single exposure table
with no channel column invites a soiling index to be fed to a fragility curve,
which is how a hazard study produces a capital number nobody can defend.

Some pairs are both, and they are listed twice on purpose. Wind loading on a
tracker is a stow event when it is moderate — countable lost generation — and
a structural failure when it is extreme. Those are the same peril, the same
asset and two entirely different consequences.

**The map is a claim, and claims can be wrong.** Each entry carries a short
reason, so that a reviewer who disagrees can disagree with something specific
rather than with a matrix.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

from plant.hazard.perils import Peril

__all__ = ["AssetClass", "Channel", "Exposure", "EXPOSURE", "perils_for", "assets_for"]


class AssetClass(StrEnum):
    """The parts of a PV plant with distinct hazard exposure.

    Split by what the weather does to them rather than by where they sit in
    the single line: a pad-mount transformer and a GSU are one class here,
    because a flooded tank is a flooded tank, while a tracker and its
    foundation are two, because wind takes the first and frost takes the
    second.
    """

    MODULE = "module"
    TRACKER = "tracker"
    TRACKER_FOUNDATION = "tracker_foundation"
    DC_CONDUCTOR = "dc_conductor"
    COLLECTION_CONDUCTOR = "collection_conductor"
    INVERTER_ENCLOSURE = "inverter_enclosure"
    TRANSFORMER = "transformer"
    SWITCHGEAR = "switchgear"
    SUBSTATION_CIVIL = "substation_civil"


class Channel(StrEnum):
    """How a peril reaches an asset."""

    PERFORMANCE = "performance"
    """Output falls while nothing breaks. Goes to the energy model, and is
    the channel that is usually an input rather than a modelled result."""

    SURVIVAL = "survival"
    """The asset can fail and need repair. Goes to a fragility curve and on
    to ``rsk``."""


@dataclass(frozen=True)
class Exposure:
    """One (asset, peril, channel) claim, with the reason it is made."""

    asset: AssetClass
    peril: Peril
    channel: Channel
    why: str


def _e(asset: AssetClass, peril: Peril, channel: Channel, why: str) -> Exposure:
    return Exposure(asset, peril, channel, why)


#: The exposure map. Read it as a list of claims rather than a matrix: each
#: row is something that can be argued with.
EXPOSURE: tuple[Exposure, ...] = (
    # ---- modules -----------------------------------------------------
    _e(
        AssetClass.MODULE, Peril.DROUGHT, Channel.PERFORMANCE,
        "dry spells let soiling accumulate; the loss is the integral of the "
        "dry period, not of the drought index",
    ),
    _e(
        AssetClass.MODULE, Peril.SNOW, Channel.PERFORMANCE,
        "snow covering the glass takes output to nothing until it sheds",
    ),
    _e(
        AssetClass.MODULE, Peril.SNOW_SHEDDING, Channel.PERFORMANCE,
        "when it sheds decides how much of a snowy week was lost",
    ),
    _e(
        AssetClass.MODULE, Peril.THERMAL_HEAT, Channel.PERFORMANCE,
        "cell temperature costs roughly 0.35%/K, which is already in the "
        "single-diode model - the hazard channel is the extreme-heat tail "
        "the design temperature did not anticipate",
    ),
    _e(
        AssetClass.MODULE, Peril.CORROSION, Channel.SURVIVAL,
        "time of wetness drives junction-box and frame corrosion and, with a "
        "voltage gradient, potential-induced degradation",
    ),
    _e(
        AssetClass.MODULE, Peril.WIND, Channel.SURVIVAL,
        "glass breakage and clamp pull-through under extreme pressure",
    ),
    # ---- trackers ----------------------------------------------------
    _e(
        AssetClass.TRACKER, Peril.WIND, Channel.PERFORMANCE,
        "above the stow threshold the tracker goes flat and the array stops "
        "tracking: countable, attributable lost generation, and the clearest "
        "example of a hazard that costs energy without breaking anything",
    ),
    _e(
        AssetClass.TRACKER, Peril.WIND, Channel.SURVIVAL,
        "torsional galloping and drive failure in extreme wind, which is a "
        "different event from a stow and needs its own curve",
    ),
    _e(
        AssetClass.TRACKER, Peril.ICE, Channel.PERFORMANCE,
        "ice on the torque tube and bearings can prevent rotation entirely",
    ),
    _e(
        AssetClass.TRACKER, Peril.SNOW, Channel.SURVIVAL,
        "accreted snow load on a shallow-tilt tracker in stow",
    ),
    # ---- tracker foundations ------------------------------------------
    _e(
        AssetClass.TRACKER_FOUNDATION, Peril.FROST_HEAVE, Channel.SURVIVAL,
        "a driven pile in frost-susceptible soil heaves and takes the row "
        "out of alignment, which is a survival event for the tracker above it",
    ),
    _e(
        AssetClass.TRACKER_FOUNDATION, Peril.WET_DRY, Channel.SURVIVAL,
        "wetting and drying cycles in expansive clay work a pile loose",
    ),
    _e(
        AssetClass.TRACKER_FOUNDATION, Peril.SOIL, Channel.SURVIVAL,
        "saturation surplus cuts the soil's skin friction and so the pile's "
        "uplift capacity, which is what resists wind",
    ),
    _e(
        AssetClass.TRACKER_FOUNDATION, Peril.DROUGHT, Channel.SURVIVAL,
        "shrinkage in a dry clay is the other half of the same cycle",
    ),
    # ---- conductors ----------------------------------------------------
    _e(
        AssetClass.DC_CONDUCTOR, Peril.THERMAL_HEAT, Channel.PERFORMANCE,
        "resistance rises about 0.4%/K, so a hot day costs I2R directly - "
        "the channel plant.electrical already solves for, fed from here",
    ),
    _e(
        AssetClass.COLLECTION_CONDUCTOR, Peril.THERMAL_HEAT, Channel.PERFORMANCE,
        "the same, plus the soil temperature that sets a buried circuit's "
        "ampacity",
    ),
    _e(
        AssetClass.COLLECTION_CONDUCTOR, Peril.THERMAL_SAG, Channel.SURVIVAL,
        "only where the collection circuit is overhead; a buried one has no "
        "sag, and most utility-scale PV collection is buried",
    ),
    _e(
        AssetClass.COLLECTION_CONDUCTOR, Peril.ICE, Channel.SURVIVAL,
        "ice load on an overhead section",
    ),
    _e(
        AssetClass.COLLECTION_CONDUCTOR, Peril.GALLOPING, Channel.SURVIVAL,
        "galloping onset, overhead sections only",
    ),
    _e(
        AssetClass.COLLECTION_CONDUCTOR, Peril.WIND_FATIGUE, Channel.SURVIVAL,
        "aeolian vibration fatigue at the terminations",
    ),
    _e(
        AssetClass.COLLECTION_CONDUCTOR, Peril.FLOOD, Channel.SURVIVAL,
        "a buried circuit in a flooded trench loses its thermal rating long "
        "before it loses its insulation",
    ),
    # ---- enclosures and transformers ------------------------------------
    _e(
        AssetClass.INVERTER_ENCLOSURE, Peril.THERMAL_HEAT, Channel.PERFORMANCE,
        "a central inverter derates above an ambient threshold, which is a "
        "generation loss at exactly the hours of highest irradiance",
    ),
    _e(
        AssetClass.INVERTER_ENCLOSURE, Peril.CORROSION, Channel.SURVIVAL,
        "time of wetness on cabinet seals and filters",
    ),
    _e(
        AssetClass.INVERTER_ENCLOSURE, Peril.FLOOD, Channel.SURVIVAL,
        "a skid-mounted inverter is a total loss once water reaches the "
        "power stage",
    ),
    _e(
        AssetClass.TRANSFORMER, Peril.THERMAL_HEAT, Channel.PERFORMANCE,
        "winding temperature raises the I2R share of load loss, which the "
        "transformer loss model already takes as an argument",
    ),
    _e(
        AssetClass.TRANSFORMER, Peril.FLOOD, Channel.SURVIVAL,
        "water in the tank is a rebuild, and a pad-mount sits low",
    ),
    _e(
        AssetClass.TRANSFORMER, Peril.CORROSION, Channel.SURVIVAL,
        "tank and radiator corrosion, accelerated near the coast",
    ),
    _e(
        AssetClass.TRANSFORMER, Peril.SALT_SPRAY, Channel.SURVIVAL,
        "bushing flashover from salt deposition, coastal sites only",
    ),
    _e(
        AssetClass.SWITCHGEAR, Peril.CORROSION, Channel.SURVIVAL,
        "contact and mechanism corrosion, which shows up as a failure to "
        "operate rather than as a visible fault",
    ),
    _e(
        AssetClass.SWITCHGEAR, Peril.FLOOD, Channel.SURVIVAL,
        "submerged gear is replaced, not dried out",
    ),
    _e(
        AssetClass.SWITCHGEAR, Peril.SALT_SPRAY, Channel.SURVIVAL,
        "insulator contamination and flashover",
    ),
    # ---- civil ----------------------------------------------------------
    _e(
        AssetClass.SUBSTATION_CIVIL, Peril.FLOOD, Channel.SURVIVAL,
        "the substation pad is the single point whose loss stops the whole "
        "plant, which makes its exposure worth more than its cost suggests",
    ),
    _e(
        AssetClass.SUBSTATION_CIVIL, Peril.TROPICAL_CYCLONE, Channel.SURVIVAL,
        "the compound event - wind, rain and surge together - which is why it "
        "is a peril in its own right rather than the sum of three",
    ),
)


def perils_for(
    asset: AssetClass, channel: Channel | None = None
) -> tuple[Exposure, ...]:
    """Everything that reaches one asset class, optionally by one channel."""
    return tuple(
        e
        for e in EXPOSURE
        if e.asset is asset and (channel is None or e.channel is channel)
    )


def assets_for(peril: Peril, channel: Channel | None = None) -> tuple[Exposure, ...]:
    """Everything one peril reaches, optionally by one channel."""
    return tuple(
        e
        for e in EXPOSURE
        if e.peril is peril and (channel is None or e.channel is channel)
    )

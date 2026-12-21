"""What a plant actually captures, which is not the average price.

Two quantities live here and they are the revenue side of phase 6.

**Value factor** — a generator's captured price divided by the simple average
price over the same hours. A solar plant in a solar-heavy market captures well
below the average, because its output is concentrated in exactly the hours its
own fleet depresses the price. This is price cannibalization, it is the
dominant revenue risk for a merchant renewable, and a model using the annual
average price overstates revenue by 10 to 50%.

The direction is worth stating plainly: **the value factor is a property of the
fleet, not of the plant.** A perfectly built solar plant in a market at 40%
solar penetration captures less than a mediocre one at 5%. Nothing about the
plant changes that, which is why it belongs in the economics layer rather than
the conversion layer.

**Arbitrage value** — what a storage resource earns buying low and selling
high, computed as a linear program with perfect foresight.

Perfect foresight is an **upper bound and is labelled as one everywhere it
appears.** A real operator bidding into a day-ahead market with an imperfect
forecast typically captures 60 to 85% of the perfect-foresight value, and the
gap widens with volatility — exactly the markets where the headline number
looks best. A model that reports perfect-foresight arbitrage as expected
revenue is overstating it by a quarter to a half, and the error is invisible
because the optimization is correct.

Round-trip efficiency enters twice
----------------------------------
Once obviously, as the energy lost on the cycle. Once less obviously, as a
**spread threshold**: a resource at 85% round trip needs the sell price to
exceed the buy price by a factor of 1/0.85, or 18%, before a cycle is worth
doing at all. At a $30/MWh buy price that is a $5.30/MWh hurdle, and in a flat
market it eliminates most of the hours a naive model would cycle in. The LP
handles this automatically; the hurdle is reported anyway because it explains
why a low-efficiency long-duration resource can look arbitrage-worthless in a
market a lithium battery earns well in.

Degradation is not free either
------------------------------
Cycling costs cycle life. :func:`arbitrage_value` takes a ``cycle_cost`` in
dollars per MWh discharged, which is the standard way to internalize it, and
defaults it to **zero with a note** rather than to a plausible-looking number —
because the right value depends on the cell, the depth of discharge and the
replacement cost, and ``plant.tech.bess`` is where those live.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.optimize import linprog

__all__ = [
    "value_factor",
    "captured_price",
    "CannibalizationCurve",
    "cannibalization",
    "DispatchResult",
    "arbitrage_value",
    "spread_hurdle",
    "FORESIGHT_HAIRCUT",
]

#: Fraction of perfect-foresight arbitrage value a real operator captures.
#: 0.60 to 0.85 depending on forecast quality and market volatility; 0.75 is a
#: defensible midpoint and is applied nowhere automatically — it is here to be
#: multiplied in deliberately, because a haircut applied silently inside an
#: optimizer is indistinguishable from a bug.
FORESIGHT_HAIRCUT = 0.75


def captured_price(
    prices_usd_per_mwh: np.ndarray, generation_mwh: np.ndarray
) -> float:
    """Generation-weighted average price: what the plant is actually paid.

    Raises
    ------
    ValueError
        If the series differ in length, which is the error that produces a
        plausible wrong answer rather than a crash.
    """
    prices = np.asarray(prices_usd_per_mwh, dtype=float)
    generation = np.asarray(generation_mwh, dtype=float)
    if prices.shape != generation.shape:
        raise ValueError(
            f"price series has {prices.shape} and generation {generation.shape}. "
            "Misaligned series produce a plausible wrong captured price rather "
            "than an error, which is why this is checked."
        )
    total = float(np.sum(generation))
    if total <= 0:
        raise ValueError("a plant that generates nothing captures no price")
    return float(np.sum(prices * generation) / total)


def value_factor(
    prices_usd_per_mwh: np.ndarray, generation_mwh: np.ndarray
) -> float:
    """Captured price over simple average price.

    Below 1.0 means the plant generates when power is cheap. A solar plant in
    a lightly-penetrated market runs 1.0 to 1.2 because it generates into the
    afternoon peak; the same plant in a heavily-penetrated one runs 0.5 to
    0.8, and the difference is the fleet's doing rather than the plant's.
    """
    prices = np.asarray(prices_usd_per_mwh, dtype=float)
    average = float(np.mean(prices))
    if average == 0.0:
        raise ValueError(
            "the average price is zero, so a value factor is a ratio to "
            "nothing. Report the captured price instead."
        )
    return captured_price(prices, generation_mwh) / average


@dataclass(frozen=True)
class CannibalizationCurve:
    """How a technology's value factor falls as its penetration rises.

    Same shape as the capacity accreditation curves in
    :mod:`plant.econ.markets`, and for the same underlying reason: a resource
    saturates the hours it is good at. Capacity credit and value factor are
    two measures of the same saturation, which is why a plant that loses
    capacity accreditation is usually losing captured price at the same time —
    and why a revenue model that applies one and not the other is
    inconsistent rather than merely incomplete.
    """

    technology: str
    at_zero: float
    asymptote: float
    half_life_pu: float
    note: str = ""

    def factor(self, penetration_pu: float) -> float:
        if penetration_pu < 0.0:
            raise ValueError("penetration cannot be negative")
        decay = 0.5 ** (penetration_pu / self.half_life_pu)
        return float(self.asymptote + (self.at_zero - self.asymptote) * decay)


#: Value-factor curves. ``INDICATIVE`` in spirit — these reproduce the
#: direction and rough magnitude observed across CAISO, ERCOT and the European
#: markets, and are not a fit to any one of them.
cannibalization_curves: dict[str, CannibalizationCurve] = {
    "solar": CannibalizationCurve(
        technology="Solar",
        at_zero=1.15,
        asymptote=0.45,
        half_life_pu=0.18,
        note=(
            "Starts above 1.0 because solar generates into an afternoon peak, "
            "then falls furthest of any resource because its output is "
            "simultaneous across a whole region. The duck curve is this "
            "number drawn as a shape."
        ),
    ),
    "wind": CannibalizationCurve(
        technology="Wind",
        at_zero=0.95,
        asymptote=0.60,
        half_life_pu=0.30,
        note=(
            "Starts below 1.0 - wind is weakly anti-correlated with load in "
            "many regions - and falls more slowly, because it is less "
            "simultaneous: a thousand kilometres of wind fleet is not all "
            "generating at once in the way a thousand kilometres of solar is."
        ),
    ),
    "storage": CannibalizationCurve(
        technology="Storage",
        at_zero=1.80,
        asymptote=1.05,
        half_life_pu=0.08,
        note=(
            "Above 1.0 by construction: storage exists to sell in expensive "
            "hours. It cannibalizes itself fastest of all, because arbitrage "
            "flattens the very spread it earns from - and unlike solar it "
            "cannibalizes the spread rather than the level, so the asymptote "
            "is near 1.0 rather than well below it."
        ),
    ),
}


def cannibalization(technology: str, penetration_pu: float) -> float:
    """Value factor for a technology at a penetration, with a usable error."""
    if technology not in cannibalization_curves:
        raise KeyError(
            f"no cannibalization curve for {technology!r}. Known: "
            f"{sorted(cannibalization_curves)}"
        )
    return cannibalization_curves[technology].factor(penetration_pu)


def spread_hurdle(round_trip: float, buy_price_usd_per_mwh: float) -> float:
    """The price spread a cycle must beat before it is worth doing.

    ``buy / round_trip - buy``. At 85% round trip and a $30/MWh buy price the
    hurdle is $5.30/MWh; at 54% — a diabatic compressed air plant — it is
    $25.60/MWh, which in most markets eliminates most hours. This is the
    arithmetic behind why a low-efficiency long-duration resource can be
    arbitrage-worthless in a market a lithium battery earns well in, and it is
    exposed separately because the LP's answer does not explain itself.
    """
    if not 0.0 < round_trip <= 1.0:
        raise ValueError("round trip efficiency must be in (0, 1]")
    return buy_price_usd_per_mwh / round_trip - buy_price_usd_per_mwh


@dataclass(frozen=True)
class DispatchResult:
    """A storage dispatch, and what it is worth.

    ``gross_usd`` is the perfect-foresight optimum. ``expected_usd`` applies
    :data:`FORESIGHT_HAIRCUT`. Both are reported because the first is what an
    optimizer returns and the second is what a project earns, and presenting
    only one of them is the error this class is shaped to prevent.
    """

    charge_mwh: np.ndarray
    discharge_mwh: np.ndarray
    state_of_charge_mwh: np.ndarray
    gross_usd: float
    cycle_cost_usd: float
    round_trip: float
    haircut: float

    @property
    def net_usd(self) -> float:
        """Perfect-foresight value after cycle cost. Still an upper bound."""
        return self.gross_usd - self.cycle_cost_usd

    @property
    def expected_usd(self) -> float:
        """What a real operator with an imperfect forecast would earn."""
        return self.net_usd * self.haircut

    @property
    def cycles(self) -> float:
        """Equivalent full cycles over the horizon."""
        capacity = float(np.max(self.state_of_charge_mwh)) if len(
            self.state_of_charge_mwh
        ) else 0.0
        return float(np.sum(self.discharge_mwh) / capacity) if capacity > 0 else 0.0

    def describe(self) -> str:
        return (
            f"perfect foresight ${self.gross_usd:,.0f} gross, "
            f"${self.net_usd:,.0f} after cycle cost, "
            f"${self.expected_usd:,.0f} expected at a {self.haircut:.0%} "
            f"forecast haircut; {self.cycles:.1f} equivalent full cycles at "
            f"{self.round_trip:.0%} round trip"
        )


def arbitrage_value(
    prices_usd_per_mwh: np.ndarray,
    *,
    power_mw: float,
    energy_mwh: float,
    round_trip: float,
    initial_soc_mwh: float | None = None,
    final_soc_mwh: float | None = None,
    cycle_cost_usd_per_mwh: float = 0.0,
    haircut: float = FORESIGHT_HAIRCUT,
    hours_per_step: float = 1.0,
) -> DispatchResult:
    """Perfect-foresight arbitrage, as a linear program.

    Maximizes ``sum(price * discharge - price * charge)`` subject to power
    limits, energy limits, and the state-of-charge recursion

    ``soc[t] = soc[t-1] + sqrt(rt) * charge[t] - discharge[t] / sqrt(rt)``

    Parameters
    ----------
    round_trip:
        Split symmetrically across charge and discharge as ``sqrt(rt)`` each,
        which is the convention that makes the result independent of where the
        loss is attributed. Putting the whole loss on one side changes nothing
        about the energy balance but does change the apparent charge and
        discharge volumes, and therefore any per-MWh cost applied to them.
    initial_soc_mwh, final_soc_mwh:
        Opening and closing state of charge. **The closing state defaults to
        the opening one**, which makes the dispatch cycle-neutral, and that
        default is load-bearing: without it the optimizer discharges the
        opening inventory and books it as revenue it never paid for. On a
        flat price series — where arbitrage must earn exactly nothing — the
        first version of this function returned $742 on a 10 MW / 40 MWh
        unit, which is precisely the opening 20 MWh sold at the discharge
        efficiency. Over a year that artefact is small; over a week it is
        most of the answer.
    cycle_cost_usd_per_mwh:
        Dollars per MWh discharged, to internalize degradation. **Defaults to
        zero deliberately**, because the right value depends on the cell, the
        depth of discharge and the replacement cost — all of which live in
        ``plant.tech.bess`` — and a plausible-looking default would be used
        unexamined. Zero is obviously wrong, which is the point.

    Notes
    -----
    This is an upper bound. See the module docstring, and
    :attr:`DispatchResult.expected_usd`.

    State of charge is an explicit variable with a banded equality
    constraint, four non-zeros per row. The equivalent formulation — charge
    and discharge only, with state of charge as their cumulative sum — needs
    a dense lower-triangular matrix, which at hourly resolution over a year is
    17,520 by 17,520 and 2.5 GB. The first version of this function built
    exactly that and was killed by the kernel on a one-year run. The two are
    mathematically identical and one of them runs.

    No commitment, no ramp constraints and no market bid structure — a
    storage resource has no meaningful ramp limit at hourly resolution, and
    bid structure is a strategy question rather than a physics one.
    """
    prices = np.asarray(prices_usd_per_mwh, dtype=float)
    steps = len(prices)
    if steps == 0:
        raise ValueError("no prices given")
    if power_mw <= 0 or energy_mwh <= 0:
        raise ValueError("power and energy capacity must be positive")
    if not 0.0 < round_trip <= 1.0:
        raise ValueError("round trip efficiency must be in (0, 1]")

    efficiency = np.sqrt(round_trip)
    step_mwh = power_mw * hours_per_step
    start = energy_mwh * 0.5 if initial_soc_mwh is None else initial_soc_mwh
    if not 0.0 <= start <= energy_mwh:
        raise ValueError(
            f"initial state of charge {start} is outside [0, {energy_mwh}]"
        )
    # Cycle-neutral unless told otherwise: see the parameter documentation.
    end = start if final_soc_mwh is None else final_soc_mwh
    if not 0.0 <= end <= energy_mwh:
        raise ValueError(
            f"final state of charge {end} is outside [0, {energy_mwh}]"
        )

    # Variables: [charge_0..T-1, discharge_0..T-1, soc_0..T-1]. State of
    # charge is an explicit variable rather than a cumulative sum of the
    # others, which is the difference between a banded constraint matrix with
    # four non-zeros per row and a dense triangular one with T/2. At hourly
    # resolution over a year the dense form is a 17,520 by 17,520 matrix - 2.5
    # GB - and it is what the first version of this function built. The
    # formulations are mathematically identical; one of them runs.
    n = steps
    charge_cost = prices * hours_per_step
    discharge_value = -(prices - cycle_cost_usd_per_mwh) * hours_per_step
    objective = np.concatenate([charge_cost, discharge_value, np.zeros(n)])

    # soc[t] - soc[t-1] - eta*charge[t] + discharge[t]/eta = 0
    rows, cols, data = [], [], []
    for t in range(n):
        rows.extend([t, t, t])
        cols.extend([t, n + t, 2 * n + t])
        data.extend([-efficiency * hours_per_step, hours_per_step / efficiency, 1.0])
        if t > 0:
            rows.append(t)
            cols.append(2 * n + t - 1)
            data.append(-1.0)
    equality = sparse.csr_matrix(
        (data, (rows, cols)), shape=(n, 3 * n)
    )
    rhs = np.zeros(n)
    rhs[0] = start  # soc[0] = start + eta*c - d/eta

    bounds = (
        [(0.0, step_mwh)] * n
        + [(0.0, step_mwh)] * n
        + [(0.0, energy_mwh)] * (n - 1)
        + [(end, end)]
    )

    result = linprog(
        c=objective,
        A_eq=equality,
        b_eq=rhs,
        bounds=bounds,
        method="highs",
    )
    if not result.success:
        raise RuntimeError(f"dispatch LP did not solve: {result.message}")

    charge = result.x[:n]
    discharge = result.x[n : 2 * n]
    soc = result.x[2 * n :]

    gross = float(np.sum((discharge - charge) * prices * hours_per_step))
    cycle_cost = float(np.sum(discharge) * cycle_cost_usd_per_mwh * hours_per_step)

    return DispatchResult(
        charge_mwh=charge * hours_per_step,
        discharge_mwh=discharge * hours_per_step,
        state_of_charge_mwh=soc,
        gross_usd=gross,
        cycle_cost_usd=cycle_cost,
        round_trip=round_trip,
        haircut=haircut,
    )

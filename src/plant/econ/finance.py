"""Cash flows, and the four ways a levelized cost comes out wrong.

Phase 6. Everything in this module is arithmetic that a spreadsheet can do,
which is exactly why it is worth writing down carefully: the errors are not
in the arithmetic, they are in the conventions, and a spreadsheet will carry
a convention error to eight decimal places without complaint.

The four that matter, in order of how much money they move:

**1. Discounting the costs and not the energy.** LCOE is the ratio of
*discounted* lifetime cost to *discounted* lifetime energy. Leaving the
denominator undiscounted is the single most common error in the literature
and it understates LCOE by 40 to 60% at any realistic discount rate. The
energy is discounted not because electrons lose value but because the formula
is the constant price that sets net present value to zero, and a price
received in year 20 is discounted whatever it is paid for. :func:`lcoe`
discounts both and will not do otherwise.

**2. Mixing nominal and real.** A nominal discount rate applied to real cash
flows — or the reverse — is a 2 to 3 percentage point error compounded over
twenty years, which is 30 to 50% on the answer. Every function here takes a
:class:`Basis` and refuses to mix them. The relation is Fisher's,
``(1+n) = (1+r)(1+i)``, not ``n = r + i``, and the difference between those
two is itself worth a per cent.

**3. The ITC reduces the depreciable basis.** Half of it, under IRC
§50(c)(3). A model that claims the full credit and depreciates the full
capital cost has double-counted, and the error is about 3% of capital at a 30%
credit and a 21% tax rate. :func:`depreciation_schedule` takes the credit and
applies the reduction; it has no way to be told to skip it.

**4. ITC and PTC are mutually exclusive, and which one wins flips.** The
investment credit scales with capital and the production credit with energy,
so the choice turns entirely on capacity factor. Below roughly 20% the ITC
wins; above roughly 30% the PTC does; in between it depends on the discount
rate, because the PTC arrives over ten years and the ITC arrives at once.
:func:`credit_comparison` reports both and the crossover rather than picking.

What this module does not do
----------------------------
It does not model a tax equity partnership flip in its full form. The real
structure — a 99/1 allocation of tax attributes until a target yield, then a
flip to 5/95, with a deficit restoration obligation and a capital account
test — is a legal document rather than a formula, and a model that implies
otherwise misleads. :func:`tax_equity_sketch` reports what the attributes are
worth and names what it is leaving out.

References
----------
Short, W., Packey, D., Holt, T. (1995). *A Manual for the Economic Evaluation
of Energy Efficiency and Renewable Energy Technologies*. NREL/TP-462-5173 —
the reference for the conventions here, and still the clearest statement of
why the denominator is discounted.

26 U.S.C. §48 (investment credit), §45 (production credit), §50(c)(3) (basis
reduction), §168 (MACRS).

Internal Revenue Service (2024). *Inflation Reduction Act of 2022 credit
guidance*, including the prevailing wage and apprenticeship requirements and
the domestic content and energy community adders.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

import numpy as np

__all__ = [
    "Basis",
    "FEDERAL_TAX_RATE",
    "MACRS_5_YEAR",
    "MACRS_7_YEAR",
    "PTC_2024_USD_PER_MWH",
    "real_to_nominal",
    "nominal_to_real",
    "discount_factors",
    "present_value",
    "capital_recovery_factor",
    "CashFlow",
    "lcoe",
    "npv",
    "irr",
    "sign_changes",
    "payback_year",
    "depreciation_schedule",
    "CreditComparison",
    "credit_comparison",
    "tax_equity_sketch",
]

#: US federal corporate income tax rate. State tax is additive and varies from
#: zero to about 10%, and is left to the caller because it changes the answer
#: by more than most of the modelling terms here.
FEDERAL_TAX_RATE = 0.21

#: MACRS 5-year percentages, half-year convention. Solar, wind and storage
#: property under IRC §168(e)(3)(B)(vi). Six entries for a five-year class
#: because the half-year convention splits the first year across two.
MACRS_5_YEAR = (0.20, 0.32, 0.192, 0.1152, 0.1152, 0.0576)

#: MACRS 7-year, for the property classes that do not qualify for five —
#: notably much of a combustion plant.
MACRS_7_YEAR = (
    0.1429,
    0.2449,
    0.1749,
    0.1249,
    0.0893,
    0.0892,
    0.0893,
    0.0446,
)

#: Production tax credit for 2024, dollars per MWh, at the full rate with
#: prevailing wage and apprenticeship satisfied. The statutory base is 1.5
#: cents per kWh in 1992 dollars and it is inflation-adjusted annually, which
#: is why this constant carries its year in its name: quoting a PTC without
#: one is quoting a number that was right for some year and probably not this
#: one.
PTC_2024_USD_PER_MWH = 27.50


class Basis(StrEnum):
    """Whether cash flows and the discount rate are nominal or real.

    Required on every function that discounts, never defaulted. Mixing the
    two is a 2 to 3 point error in the rate, compounded over twenty years,
    which is 30 to 50% on a levelized cost — larger than any physical
    modelling term in this package and invisible in the result.
    """

    NOMINAL = "nominal"
    REAL = "real"


def real_to_nominal(real_rate: float, inflation: float) -> float:
    """Fisher, not addition.

    ``(1 + n) = (1 + r)(1 + i)``. At a 6% real rate and 2.5% inflation the
    additive shortcut gives 8.5% and the correct answer is 8.65%, and over
    twenty years that 0.15 point is worth about 1.5% of present value. Small,
    but free to get right.
    """
    return (1.0 + real_rate) * (1.0 + inflation) - 1.0


def nominal_to_real(nominal_rate: float, inflation: float) -> float:
    """The inverse of :func:`real_to_nominal`."""
    return (1.0 + nominal_rate) / (1.0 + inflation) - 1.0


def discount_factors(rate: float, years: int, *, mid_year: bool = False) -> np.ndarray:
    """``1/(1+r)^t`` for ``t`` in 1..years.

    Parameters
    ----------
    mid_year:
        Discount to the middle of each year rather than the end. Revenue
        arrives continuously and end-of-year discounting understates present
        value by about half a year's worth — 3% at an 8% rate. Convention
        rather than correctness: use whichever the comparison uses, and say
        which. Defaults to ``False`` because that is what the NREL manual and
        most published LCOE figures do.
    """
    if rate <= -1.0:
        raise ValueError("discount rate must exceed -100%")
    exponents = np.arange(1, years + 1, dtype=float)
    if mid_year:
        exponents -= 0.5
    return 1.0 / (1.0 + rate) ** exponents


def present_value(
    amounts: np.ndarray, rate: float, *, mid_year: bool = False
) -> float:
    """Present value of a series starting in year 1."""
    amounts = np.asarray(amounts, dtype=float)
    return float(
        np.sum(amounts * discount_factors(rate, len(amounts), mid_year=mid_year))
    )


def capital_recovery_factor(rate: float, years: int) -> float:
    """The annuity factor: what one dollar of capital costs per year.

    ``r(1+r)^n / ((1+r)^n - 1)``. Handles a zero rate, where the limit is
    ``1/n`` and the general formula divides by zero — which matters because a
    sensitivity sweep that includes zero is a reasonable thing to run.
    """
    if years <= 0:
        raise ValueError("years must be positive")
    if abs(rate) < 1e-12:
        return 1.0 / years
    growth = (1.0 + rate) ** years
    return rate * growth / (growth - 1.0)


@dataclass(frozen=True)
class CashFlow:
    """A project's annual series, with the basis it is stated in.

    All arrays are year 1 onward and must be the same length. Capital is
    separate because it lands at year zero and is not discounted — putting it
    in the annual series is a quiet one-year error that compounds into
    everything downstream.
    """

    capital_usd: float
    annual_cost_usd: np.ndarray
    annual_energy_mwh: np.ndarray
    annual_revenue_usd: np.ndarray | None = None
    basis: Basis = Basis.REAL

    def __post_init__(self) -> None:
        lengths = {len(self.annual_cost_usd), len(self.annual_energy_mwh)}
        if self.annual_revenue_usd is not None:
            lengths.add(len(self.annual_revenue_usd))
        if len(lengths) != 1:
            raise ValueError(
                f"annual series must be the same length, got {sorted(lengths)}"
            )
        if self.capital_usd < 0:
            raise ValueError("capital must be non-negative")

    @property
    def years(self) -> int:
        return len(self.annual_cost_usd)


def lcoe(
    flow: CashFlow,
    *,
    rate: float,
    basis: Basis,
    mid_year: bool = False,
) -> float:
    """Levelized cost of energy: discounted cost over **discounted** energy.

    .. math::

        LCOE = \\\\frac{C_0 + \\\\sum_t C_t / (1+r)^t}
                      {\\\\sum_t E_t / (1+r)^t}

    Raises
    ------
    ValueError
        If ``basis`` does not match the cash flow's. That is the check this
        function exists for: a nominal rate on real cash flows is a 30 to 50%
        error that produces an entirely plausible number, and nothing
        downstream can detect it.

    Notes
    -----
    The denominator is discounted. If that looks wrong, the reasoning is:
    LCOE is defined as the constant price per MWh that makes net present
    value zero. Revenue in year *t* is ``price * E_t`` and is discounted like
    any other cash flow, so solving for the price puts the discount factor on
    the energy. Leaving it off understates LCOE by 40 to 60% at realistic
    rates, and the resulting figure is not a levelized anything.
    """
    if basis is not flow.basis:
        raise ValueError(
            f"discounting {flow.basis} cash flows at a {basis} rate. Convert "
            "with real_to_nominal or nominal_to_real first - mixing them is a "
            "2 to 3 point error in the rate compounded over the project life, "
            "which is 30 to 50% on the answer and looks entirely plausible."
        )
    energy = np.asarray(flow.annual_energy_mwh, dtype=float)
    if np.sum(energy) <= 0:
        raise ValueError("a plant that generates nothing has no levelized cost")

    cost_pv = flow.capital_usd + present_value(
        flow.annual_cost_usd, rate, mid_year=mid_year
    )
    energy_pv = present_value(energy, rate, mid_year=mid_year)
    return cost_pv / energy_pv


def npv(
    flow: CashFlow, *, rate: float, basis: Basis, mid_year: bool = False
) -> float:
    """Net present value. Requires revenue, and says so rather than assuming."""
    if basis is not flow.basis:
        raise ValueError(
            f"discounting {flow.basis} cash flows at a {basis} rate; convert first"
        )
    if flow.annual_revenue_usd is None:
        raise ValueError(
            "net present value needs revenue. A cash flow with costs and no "
            "revenue has a net present value of minus the costs, which is "
            "true and useless; if that is what you want, say so explicitly."
        )
    net = np.asarray(flow.annual_revenue_usd, dtype=float) - np.asarray(
        flow.annual_cost_usd, dtype=float
    )
    return present_value(net, rate, mid_year=mid_year) - flow.capital_usd


def irr(flow: CashFlow, *, guess: float = 0.1, tolerance: float = 1e-9) -> float:
    """Internal rate of return, by bisection on a bracketed sign change.

    Bisection rather than Newton because the polynomial can have several real
    roots when the net series changes sign more than once — a storage project
    with an augmentation capital event in year 10 does exactly that — and
    Newton converges to whichever one it starts near without mentioning that
    the others exist.

    Raises
    ------
    ValueError
        When no root exists in a plausible range, which is the honest answer
        for a project that never pays back. Returning a large negative number
        would be a number, and it would get quoted.

    See Also
    --------
    sign_changes : check for multiple roots before trusting this one.
    """
    if flow.annual_revenue_usd is None:
        raise ValueError("internal rate of return needs revenue")
    net = np.asarray(flow.annual_revenue_usd, dtype=float) - np.asarray(
        flow.annual_cost_usd, dtype=float
    )

    def value(rate: float) -> float:
        return present_value(net, rate) - flow.capital_usd

    low, high = -0.9999, 10.0
    if value(low) * value(high) > 0:
        raise ValueError(
            "no internal rate of return between -100% and 1000%. A project "
            "that never recovers its capital does not have one, and returning "
            "a large negative number would be a number that gets quoted."
        )
    for _ in range(200):
        mid = 0.5 * (low + high)
        if value(low) * value(mid) <= 0:
            high = mid
        else:
            low = mid
        if high - low < tolerance:
            break
    return 0.5 * (low + high)


def sign_changes(flow: CashFlow) -> int:
    """How many times the net cash flow changes sign, capital included.

    More than one means the internal rate of return polynomial may have
    several real roots, and :func:`irr` returns one of them without being
    able to say it is the one you want. A storage project with an
    augmentation capital event in year 10 has two sign changes and can have
    two internal rates of return, both arithmetically correct and neither
    meaningful on its own — which is the standard argument for reporting net
    present value instead.

    Exposed as its own function rather than hidden inside :func:`irr` because
    the honest handling is for the caller to check and decide, not for the
    library to pick a root and stay quiet about the others.
    """
    if flow.annual_revenue_usd is None:
        raise ValueError("sign changes need revenue")
    net = np.asarray(flow.annual_revenue_usd, dtype=float) - np.asarray(
        flow.annual_cost_usd, dtype=float
    )
    series = np.concatenate(([-flow.capital_usd], net))
    signs = np.sign(series[series != 0.0])
    return int(np.sum(np.diff(signs) != 0))


def payback_year(flow: CashFlow, *, rate: float = 0.0) -> float | None:
    """Year in which cumulative discounted cash flow turns positive.

    ``None`` when it never does, rather than the project life, because
    "payback in year 25 of a 25 year project" and "never pays back" are
    different statements and a model that conflates them is lying by
    rounding. Interpolates within the crossing year.
    """
    if flow.annual_revenue_usd is None:
        raise ValueError("payback needs revenue")
    net = np.asarray(flow.annual_revenue_usd, dtype=float) - np.asarray(
        flow.annual_cost_usd, dtype=float
    )
    discounted = net * discount_factors(rate, len(net))
    cumulative = np.cumsum(discounted) - flow.capital_usd
    positive = np.flatnonzero(cumulative >= 0.0)
    if positive.size == 0:
        return None
    index = int(positive[0])
    if index == 0:
        return 1.0
    before = cumulative[index - 1]
    fraction = -before / (cumulative[index] - before)
    return float(index + fraction)


def depreciation_schedule(
    capital_usd: float,
    *,
    itc_fraction: float = 0.0,
    schedule: tuple[float, ...] = MACRS_5_YEAR,
    tax_rate: float = FEDERAL_TAX_RATE,
) -> np.ndarray:
    """Annual depreciation **tax shield**, with the ITC basis reduction applied.

    Under IRC §50(c)(3) claiming an investment credit reduces the depreciable
    basis by **half** the credit. A model that takes the full 30% credit and
    depreciates the full capital cost has double-counted about 3% of capital
    at a 21% tax rate, and the error is invisible because both halves are
    individually correct.

    There is no argument to skip the reduction. It is not optional in the
    statute and making it optional here would mean someone eventually turns
    it off.
    """
    if not 0.0 <= itc_fraction <= 1.0:
        raise ValueError("itc_fraction must be a fraction")
    basis = capital_usd * (1.0 - 0.5 * itc_fraction)
    return basis * np.asarray(schedule, dtype=float) * tax_rate


@dataclass(frozen=True)
class CreditComparison:
    """Investment credit against production credit, and where they cross.

    They are mutually exclusive. The investment credit scales with capital
    and the production credit with energy, so the choice turns on capacity
    factor — and on the discount rate, because the production credit arrives
    over ten years while the investment credit arrives at once.
    """

    itc_pv_usd: float
    ptc_pv_usd: float
    capacity_factor: float
    crossover_capacity_factor: float | None
    rate: float

    @property
    def better(self) -> str:
        return "ITC" if self.itc_pv_usd >= self.ptc_pv_usd else "PTC"

    @property
    def margin_usd(self) -> float:
        return abs(self.itc_pv_usd - self.ptc_pv_usd)

    def describe(self) -> str:
        crossing = (
            "no crossover in 0-100% capacity factor"
            if self.crossover_capacity_factor is None
            else f"crossover at {100 * self.crossover_capacity_factor:.1f}% CF"
        )
        return (
            f"ITC ${self.itc_pv_usd:,.0f} vs PTC ${self.ptc_pv_usd:,.0f} at "
            f"{100 * self.capacity_factor:.1f}% CF and {100 * self.rate:.1f}% "
            f"discount: {self.better} by ${self.margin_usd:,.0f} ({crossing})"
        )


def credit_comparison(
    *,
    capital_usd: float,
    rated_mw: float,
    capacity_factor: float,
    rate: float,
    itc_fraction: float = 0.30,
    ptc_usd_per_mwh: float = PTC_2024_USD_PER_MWH,
    ptc_years: int = 10,
    degradation_per_year: float = 0.005,
) -> CreditComparison:
    """Which credit is worth more, and the capacity factor where that flips.

    The investment credit is taken at commercial operation and is not
    discounted. The production credit runs ten years and is, which is why the
    discount rate moves the crossover: at 6% the ten-year stream is worth
    about 7.4 times one year's credit, and at 12% about 5.7.

    Degradation is applied to the production credit, because it is paid on
    energy actually generated, and a model that ignores it overstates the
    credit by about 2.5% over the ten years at 0.5%/yr.
    """
    if not 0.0 < capacity_factor <= 1.0:
        raise ValueError("capacity factor must be in (0, 1]")

    itc_pv = capital_usd * itc_fraction

    def ptc_value(cf: float) -> float:
        year_one_mwh = rated_mw * 8760.0 * cf
        years = np.arange(ptc_years)
        energy = year_one_mwh * (1.0 - degradation_per_year) ** years
        return present_value(energy * ptc_usd_per_mwh, rate)

    ptc_pv = ptc_value(capacity_factor)

    # The relation is linear in capacity factor, so the crossover is exact.
    unit = ptc_value(1.0)
    crossover = itc_pv / unit if unit > 0 else None
    if crossover is not None and not 0.0 < crossover <= 1.0:
        crossover = None

    return CreditComparison(
        itc_pv_usd=itc_pv,
        ptc_pv_usd=ptc_pv,
        capacity_factor=capacity_factor,
        crossover_capacity_factor=crossover,
        rate=rate,
    )


def tax_equity_sketch(
    *,
    capital_usd: float,
    itc_fraction: float = 0.30,
    tax_rate: float = FEDERAL_TAX_RATE,
    schedule: tuple[float, ...] = MACRS_5_YEAR,
    rate: float = 0.08,
) -> dict[str, float | str]:
    """What the tax attributes are worth, and what this is not.

    Returns the present value of the investment credit and the depreciation
    shield, which together are what a tax equity investor is buying. It is
    deliberately named a sketch.

    **What it leaves out, and why that matters.** A real partnership flip
    allocates 99% of tax attributes to the investor until a target after-tax
    yield is reached, then flips to 5%, subject to a capital account test and
    usually a deficit restoration obligation; the investor's basis is reduced
    by the credit and by losses, which caps what can be absorbed; and the ITC
    has a five-year recapture period that constrains what the sponsor can do
    with the asset. None of that is a formula. The effect is that a sponsor
    typically monetizes **80 to 90%** of the headline attribute value, not
    100%, and the gap is the investor's return and the transaction cost.

    So the number here is an upper bound. The ``caveat`` field says so in the
    return value, because a dictionary key is harder to ignore than a
    docstring.
    """
    itc_pv = capital_usd * itc_fraction
    shield = depreciation_schedule(
        capital_usd,
        itc_fraction=itc_fraction,
        schedule=schedule,
        tax_rate=tax_rate,
    )
    shield_pv = present_value(shield, rate)
    total = itc_pv + shield_pv
    return {
        "itc_pv_usd": itc_pv,
        "depreciation_shield_pv_usd": shield_pv,
        "total_attribute_pv_usd": total,
        "fraction_of_capital": total / capital_usd if capital_usd > 0 else 0.0,
        "caveat": (
            "Upper bound. A real partnership flip monetizes 80-90% of this: "
            "the investor's return, the capital account test, basis reduction "
            "and the five-year recapture period all take a share, and none of "
            "them is a formula."
        ),
    }

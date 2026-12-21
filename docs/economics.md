# Economics: four conventions that decide the answer

Phase 6. The arithmetic here is a spreadsheet's worth. The errors are not in
the arithmetic — they are in the conventions, and a spreadsheet will carry a
convention error to eight decimal places without complaint.

Each of the four below produces a **plausible number**. That is what makes
them dangerous and it is why each is refused or reported rather than left to
the caller.

## 1. Discounting the costs and not the energy

LCOE is the ratio of discounted lifetime cost to **discounted** lifetime
energy. Leaving the denominator undiscounted is the most common error in the
literature.

For the 100 MW tracking PV plant in `benchmarks/market_structure.py`, at a 6%
real discount rate over 30 years:

| | $/MWh |
|---|---:|
| discounted cost over discounted energy | **$63.52** |
| discounted cost over undiscounted energy | $29.75 |
| the denominator error | **53%** |

If discounting the energy looks wrong, the reasoning is: LCOE is defined as
the constant price per MWh that sets net present value to zero. Revenue in
year *t* is `price × E_t` and is discounted like any other cash flow, so
solving for the price puts the discount factor on the energy. A test checks
exactly that — it prices the plant at its own LCOE and asserts the resulting
NPV is zero, which is the test that catches a discount factor applied to one
side and not the other.

## 2. Mixing nominal and real

A nominal rate on real cash flows is a 2 to 3 point error in the rate,
compounded over twenty years, which is 30 to 50% on the answer. Every function
that discounts takes a `Basis` and refuses to mix them.

The relation is Fisher's, `(1+n) = (1+r)(1+i)`, not `n = r + i`. At 6% real
and 2.5% inflation the shortcut gives 8.5% and the answer is 8.65% — small,
and free to get right.

## 3. The investment credit reduces the depreciable basis

By half, under IRC §50(c)(3). A model claiming the full 30% credit and
depreciating the full capital cost has double-counted about **3% of capital**
at a 21% tax rate, and both halves are individually correct, which is why
nothing downstream catches it.

`depreciation_schedule` takes the credit and applies the reduction. There is
no argument to skip it — a test asserts the signature contains no such
parameter, because making it optional would mean someone eventually turns it
off.

## 4. ITC and PTC are mutually exclusive, and which wins flips

The investment credit scales with capital and the production credit with
energy, so the choice turns on capacity factor. It also turns on the discount
rate, because the PTC arrives over ten years and the ITC arrives at once.

For the same plant at 22.6% capacity factor and a 6% discount rate:

```
ITC $41,400,000 vs PTC $39,197,284 — ITC by $2.2M (crossover at 23.8% CF)
```

A test checks that a higher discount rate **raises** the crossover capacity
factor, which is the direction that confirms the ten-year stream is being
discounted and not just summed.

`credit_comparison` reports both and the crossover rather than picking, and
applies degradation to the production credit — worth about 2.5% over the ten
years at 0.5%/yr.

---

# Capacity accreditation is where the money is

A capacity market does not pay for nameplate megawatts. It pays for an
**effective load carrying capability**, and for weather-dependent and
energy-limited resources that number has been falling fast.

100 MW of tracking PV against PJM's historical capacity price range:

| penetration | credit | accredited | revenue | naive overstates by |
|---:|---:|---:|---:|---:|
| 0% | 65% | 65.0 MW | $2,847,000 | 1.5× |
| 5% | 45% | 45.3 MW | $1,985,302 | 2.2× |
| 15% | 26% | 26.2 MW | $1,145,655 | 3.8× |
| 30% | 17% | 17.5 MW | $766,034 | **5.7×** |

The decline is **structural, not regulatory**. The first solar plant on a
summer-peaking system shifts the net peak later and earns a good credit; the
hundredth has already pushed it past sunset. The same holds for storage
against the *duration* of the net peak: a four-hour battery on a system whose
net peak is five hours long cannot cover it, however much energy it has — and
each battery added makes the remaining peak longer and flatter, which is
exactly the shape a four-hour resource is worst at.

One pleasant consequence: single-axis tracking earns about **five points more
capacity credit** than fixed tilt at the same penetration, because it holds
output later into the afternoon. That is one of the few cases where a plant
design choice changes a capacity payment.

## And the two errors compound

The same saturation that takes the capacity credit takes the captured price.
Capacity accreditation and value factor are two measures of one phenomenon — a
resource saturating the hours it is good at — so a revenue model that applies
one and not the other is **inconsistent**, not merely incomplete.

| solar share | average price | captured price | value factor |
|---:|---:|---:|---:|
| 5% | $37.93 | $42.00 | 1.107 |
| 15% | $36.71 | $38.53 | 1.050 |
| 30% | $34.88 | $33.33 | 0.956 |
| 45% | $33.05 | $28.13 | 0.851 |

The plant does not change across those rows. The fleet does. The synthetic
price shape here is deliberately mild — observed solar value factors in CAISO
and South Australia have gone below 0.6, which is a 70% revenue error.

---

# The same plant, four market structures

197,584 MWh/yr at a captured price of $38.53/MWh, capacity accredited at 26%:

| market | structure | energy | capacity | total |
|---|---|---:|---:|---:|
| ERCOT | energy only | $7,613,028 | $0 | $7,613,028 |
| PJM | central capacity auction | $7,613,028 | $1,145,655 | $8,758,683 |
| CAISO | bilateral resource adequacy | $7,613,028 | $1,726,330 | $9,339,358 |
| NYISO | central capacity auction | $7,613,028 | $2,511,025 | $10,124,053 |

A **1.33×** spread in annual revenue for an identical plant generating
identical megawatt-hours — and that is already with capacity accredited down
to 26%. No physical modelling term in this package moves the answer that far:
the collection loss is 2.4%, soiling 5%, the snow and stow terms under 1%.

ERCOT's zero is the **design**, not an omission: resource adequacy is priced
into energy through the operating reserve demand curve, up to a $5,000/MWh
system-wide cap (reduced from $9,000 by Texas SB3 after February 2021). A
plant's entire adequacy value arrives in a few hundred hours a year and is
invisible in an average price — which is why `revenue_stack` emits a note
saying so rather than silently returning a smaller number.

## Who pays for the wires

A $20M network upgrade, by structure:

| structure | generator funds | PV cost at 6% |
|---|---:|---:|
| energy only | $20.0M | $3.2M |
| central capacity auction | $20.0M | $3.2M |
| bilateral resource adequacy | $20.0M | $3.2M |
| vertically integrated | $0.0M | $0.0M |

**The upgrade costs $20.0M in every row. What changes is who bears it.** A
fully credited upgrade still costs the generator $3.2M in present value,
because the credit is repaid over five years without interest — and reporting
the undiscounted net cost of zero would be the error. `net_cost_usd` is
deliberately the less prominent property; `present_value_usd` is the one to
use.

The vertically integrated row is not free either. It is rate-based and
recovered from load, which is a **regulatory determination rather than a
tariff formula** and is the single largest uncertainty in an interconnection
cost estimate in those territories.

---

# Storage: perfect foresight is an upper bound

Arbitrage is a linear program with perfect foresight, and that is labelled as
an upper bound everywhere it appears. A real operator bidding into a day-ahead
market with an imperfect forecast captures 60 to 85% of it, and the gap widens
with volatility — exactly the markets where the headline looks best.
`FORESIGHT_HAIRCUT` is 0.75 and is applied nowhere automatically, because a
haircut applied silently inside an optimizer is indistinguishable from a bug.

Round-trip efficiency enters twice. Once as energy lost, and once as a
**spread hurdle**: a resource at 86% round trip needs the sell price to exceed
the buy price by 16% before a cycle is worth doing. At a $30/MWh buy price
that is $4.88/MWh for lithium and **$25.56/MWh for diabatic compressed air**,
which in most markets eliminates most hours — and is the arithmetic behind why
a low-efficiency long-duration resource can be arbitrage-worthless in a market
a lithium battery earns well in.

Degradation is not free either:

| cycle cost | cycles/yr | expected value |
|---:|---:|---:|
| $0/MWh | 559.7 | $4,521,387 |
| $5/MWh | 439.9 | $3,779,866 |
| $15/MWh | 347.4 | $2,634,854 |
| $30/MWh | 247.8 | $1,227,049 |

560 equivalent full cycles a year is perfect foresight with **free cycling**,
which is not a thing. Pricing degradation is what stops the optimizer taking
every spread above the efficiency hurdle, and the default of zero is
deliberately wrong so that it gets set.

On this synthetic year, arbitrage alone returns 3.9% of a 4-hour battery's
capital — which is why storage is a capacity and ancillary asset first and an
arbitrage asset second.

## Two implementation notes worth recording

**The LP formulation decides whether it runs.** State of charge is an explicit
variable with a banded equality constraint, four non-zeros per row. The
equivalent formulation — charge and discharge only, with state of charge as
their cumulative sum — needs a dense lower-triangular matrix, which at hourly
resolution over a year is 17,520 × 17,520 and 2.5 GB. The first version built
exactly that and was killed by the kernel on a one-year run. The two are
mathematically identical; one of them solves a year in 0.2 s.

**The dispatch is cycle-neutral by default.** Closing state of charge defaults
to the opening one, and that default is load-bearing: without it the optimizer
discharges the opening inventory and books it as revenue it never paid for. On
a flat price series — where arbitrage must earn exactly nothing — the first
version returned $742 on a 10 MW / 40 MWh unit, which is precisely the opening
20 MWh sold at the discharge efficiency. A test now asserts a flat series earns
zero.

---

# What is not modelled, and said so

`tax_equity_sketch` reports what the tax attributes are worth and returns a
`caveat` field saying it is an upper bound. A real partnership flip allocates
99% of attributes to the investor until a target yield then flips to 5%,
subject to a capital account test and usually a deficit restoration
obligation; the investor's basis is reduced by the credit and by losses, which
caps what can be absorbed; and the ITC has a five-year recapture period. None
of that is a formula. A sponsor typically monetizes **80 to 90%** of the
headline value, and the gap is the investor's return and the transaction cost.

The caveat is a dictionary key rather than a docstring line because a key is
harder to ignore.

Also absent: unit commitment, ramp constraints and bid strategy (a storage
resource has no meaningful ramp limit at hourly resolution, and bid structure
is strategy rather than physics); state income tax (additive, zero to about
10%, and it moves the answer by more than most modelling terms here); and
variable O&M, which is a dispatch input and belongs with the market model.

Regenerate with `python benchmarks/market_structure.py`.

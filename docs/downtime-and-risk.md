# Outage duration is a procurement fact

Phase 7. The finding is one sentence: **a generator step-up transformer costs
about $1.9M and has a 78 to 162 week lead time**, so a plant that loses one
without a spare is out for well over a year and the lost revenue is several
times the equipment cost.

Nobody models this, and the reason is structural rather than negligent. The
lead time lives in a procurement system, the generation profile in a
performance model, and the price in a market model — three different
departments. This package has all three, so it can say the thing that follows
from having them.

## The reference case

100 MW plant, 197,584 MWh/yr at a captured price of $38.53/MWh, $8.76M of
annual revenue. An hour of full outage costs **$869**.

Transformer `gsu-100000-230-34.5`: 100 MVA, $1.9M, lead time 78–162 weeks
(from the shipped `CostBand`, not a constant).

| strategy | weeks down | lost revenue | vs the transformer |
|---|---:|---:|---:|
| field repair | 4 | $584,004 | 0.3× |
| replace from spare | 4 | $584,004 | 0.3× |
| mobile substitute | 3 | $438,003 | 0.2× |
| **replace from market** | **88** | **$12,848,092** | **6.8×** |

**The mobile-substitute row is a trap.** Mobile substations are real and
frequently overlooked at distribution voltages, and essentially unavailable
above about 138 kV — which is exactly where the lead times are worst. The
mitigation is available where the exposure is not.

## The blend, and why reporting either endpoint is wrong

30% of transformer failures are a field repair of a few weeks; the rest wait
for a new unit. The expected duration blends them, which is why it is much
shorter than the lead time and much longer than the repair time. A model
quoting the repair time understates the loss by 20×; one quoting the raw lead
time overstates it by 1.8×.

The blend fraction is **the least certain number in the model** and it moves
the answer by a factor of four:

| field-repairable | weeks down | lost revenue |
|---:|---:|---:|
| 10% | 112 | $16,352,117 |
| **30%** (shipped) | **88** | **$12,848,092** |
| 50% | 64 | $9,344,067 |
| 80% | 28 | $4,088,029 |

So it is swept in the benchmark rather than asserted in a table.

## Is a $1.9M spare worth it?

| failure rate | avoided PV | net PV | verdict |
|---:|---:|---:|---|
| 0.2%/yr | $313,552 | −$1,586,448 | no |
| 0.5%/yr | $783,881 | −$1,116,119 | no |
| 1.0%/yr | $1,567,762 | −$332,238 | no |
| 2.0%/yr | $3,135,524 | +$1,235,524 | yes |

**Breaks even at 1.21%/yr**, above the plausible range for a GSU. On expected
value the answer is no — which is the opposite of this module's first guess,
and is worth recording as such.

**And utilities hold one anyway, correctly.** A single loss is $12.8M against
$8.76M of annual revenue — **1.5× a year's revenue**. That is a financing
event, not a cost event: it breaches debt service coverage and can cost the
equity the project whatever the insurance recovery eventually does. Averaging
a project-ending loss against twenty-five years of not having it answers a
different question from the one the lender is asking.

`SpareValue.worth_it` exists and `breakeven_failure_rate` is the property to
read, because the breakeven rate is the thing to argue about and the verdict
is not.

---

# The bad year, not the average year

200,000 simulated years of the reference plant's five exposures:

```
  average annual loss  $       113,854
  analytic check       $       112,740
  loss-free years                95.9%

   return period             VaR            TVaR
  ----------------------------------------------
            10 yr  $            0  $    1,138,543
            25 yr  $       92,991  $    2,845,273
           100 yr  $    1,800,000  $    9,271,066
           250 yr  $   14,748,092  $   14,950,481
```

**96% of years have no loss at all**, so the $114k average annual loss
describes almost no actual year. The 1-in-100 TVaR is $9.3M — 1.06× annual
revenue. Those are different questions with answers two orders of magnitude
apart, and a lender is asking the second one.

The Monte Carlo average is checked against the closed-form one on every run.
It is the cheapest possible way to find out the simulation is wrong, and it
is reported in the output rather than buried in a test.

## The tail concentrates more than the average does

| exposure | share of average | share of 1-in-100 tail |
|---|---:|---:|
| transformer / hail | 65% | **75%** |
| module / hail | — | 17% |
| inverter_enclosure / flood | — | 8% |
| tracker / wind | — | 0.6% |

Tail risk concentrates on the lead-time-driven asset — which is the one a
replacement-cost schedule makes look cheapest. A property schedule listing a
transformer at $1.9M is not wrong about the transformer; it is wrong about the
loss.

## Two bugs worth recording

**The tail measure was defined by threshold and collapsed.** `TVaR_α` as "the
average of losses at or above `VaR_α`" degenerates whenever the quantile lands
in a point mass — and for a plant portfolio it always does, because 96% of
years are at zero. A 1-in-10 VaR of zero selects *every* year and the tail
measure collapses to the average annual loss. It is now defined by **rank**:
the mean of the worst `n/return_period` years. The bug surfaced in a
clustering sweep where the 1-in-100 TVaR came back at **2%** of its
independent value instead of above it.

**The Poisson severity scatter indexed past the end of the array.**
`np.add.reduceat` over cumulative count edges reads past the samples whenever
the final years draw zero events, which for a 0.4%/yr exposure is almost
always. Replaced with `np.bincount` over repeated year indices.

---

# What belongs to `rsk`

The correlated aggregation. Failures are not independent — many units failing
in the same storm is structural, not incidental — and this module assumes they
are. `correlated_tail_penalty` reclumps events to show the effect is real:

```
  Clustering events two-to-one raises the 1-in-100 TVaR from
  $9,271,066 to $10,052,878 (1.08x) at an unchanged average annual loss.
```

**Read that as a floor, not an estimate.** The function clumps events *within*
an exposure, which is the weaker half of the problem. The stronger half is
correlation *across* exposures: one hailstorm takes modules, trackers and
inverter enclosures at once, and no amount of reclumping a single exposure
reproduces that. Episode resampling — drawing a weather episode and letting
every exposed asset respond to the same one — is what does, and it is `rsk`'s
job.

The hand-off is a **data contract rather than an import**, for the same reason
the `hzrd` bridge is: `rsk`'s kernels reach a foundation layer that imports
`pyspark`, and a loss aggregation should not install Spark.
`to_rsk_portfolio` carries this module's own independent 1-in-100 TVaR so a
correlated result coming back *below* it would indicate an error on one side —
and carries the sample count behind that figure, because a cross-check is only
as good as its own precision. (The first version simulated 20,000 years and
came out 9% high, which is more than the difference the check is meant to
detect.)

## What is not modelled

**Shared spares.** A developer with eleven plants on the same GSU design needs
fewer than eleven spares, and how many fewer is a queueing problem with a
non-trivial answer. `spare_value` prices one spare for one plant and says so;
the portfolio version belongs with `rsk`, which already thinks in portfolios.

Regenerate with `python benchmarks/downtime.py`.

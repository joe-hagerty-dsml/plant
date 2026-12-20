# Cost data: what exists, what does not, and what this package does about it

## The short answer

**There is no SKU-level price database for power plant equipment.** Not for
solar, and not for anything else. If you are looking for "the CEC module list
but with prices", it does not exist, and this document explains why, what
does exist, and how `plant` is structured around the gap.

SAM ships fourteen equipment library CSVs:

| Library | Rows | Prices? | Read by `plant` |
| --- | ---: | --- | --- |
| CEC Modules | 21,677 | no | `plant.sku.cec` |
| CEC Inverters | 2,343 | no | `plant.sku.cec` |
| Sandia Modules | 190 | no | superseded by the CEC model |
| Wind Turbines | 296 | no | `plant.sku.libraries` |
| SRCC Collectors | 437 | no | `plant.sku.libraries` |
| Physical Trough Collectors | 10 | no | `plant.sku.libraries` |
| Physical Trough Receivers | 7 | no | `plant.sku.libraries` |
| Empirical Trough HCEs / SCAs | 2 files | no | superseded by the physical models |
| Empirical Trough Power Cycles | 1 file | no | CSP power block, not yet modelled |
| Trough Parasitics | 1 file | no | CSP auxiliary loads, not yet modelled |
| Wave Energy Converters | 3 | no | power matrix, different shape |
| Tidal Energy Converters | 1 | no | one device, same shape |
| TOD Schedules and Factors | — | n/a | price multipliers, not equipment |

Fourteen CSVs, verified against the GitHub contents API rather than recalled.
The directory also holds two subdirectories of model defaults —
`BatteryStateful` and `GETEMDefaults` — which are parameter sets rather than
parts lists, and are the reason anyone counting entries gets sixteen.

Twenty-four thousand parts, specified to four decimal places, and **not one
dollar figure among them**.

That is not an oversight. A module price is a contract term; it moves 20% in
a quarter; it depends on volume, delivery date, domestic-content status and
tariff classification. A public library carrying one would be wrong more
often than right, and wrong in a way that is invisible to whoever reads it
next. SAM's own cost inputs are entered by the user, at the system level, as
$/W — which is exactly the tier-2 structure described below.

## What does exist

Prices exist at **technology level**, published as ranges:

- **NREL Annual Technology Baseline** (<https://atb.nrel.gov>) — capital and
  operating cost by technology and year, in three cases named
  conservative/moderate/advanced. The closest thing to an authoritative
  source, updated annually, and the primary input to this package's tier 2.
- **NREL cost benchmark reports** — bottom-up builds of a photovoltaic or
  storage system's cost, broken into modules, inverters, racking, labour and
  soft cost. Not SKU-level, but closer than anything else: these are the
  reports that say what fraction of a utility plant's cost is the module.
- **Lazard LCOE+** — annual, covers technologies the ATB does not, and is
  the usual source for a figure somebody quotes with no citation.
- **PNNL grid storage cost assessment** — the source for mechanical and flow
  storage, which the ATB covers thinly.
- **Vendor quotes** — SKU-level and genuinely precise, and confidential,
  non-transferable, and stale within a quarter.

## The two tiers

`plant` keeps prices at two tiers and keeps them apart deliberately.

### Tier 1 — part-level bands

`plant.sku.passive`, `plant.sku.switching`, `plant.sku.machinery`. A few
dozen representative transformers, conductors and switchgear, each carrying
a `CostBand` with a low, mid and high.

These exist because **the interconnection bill of materials has to price
specific parts**. "Does this plant need a ring bus or a single breaker" is a
two-breaker question worth several million dollars on a 100 MW plant, and no
$/kW benchmark can answer it. `plant.interconnect.equipment` resolves actual
parts against actual constraints and returns a bill, so those parts need
prices.

The bands are wide — generally ±25% to ±35% — and labelled `BENCHMARK` or
`BUDGETARY`, never `QUOTED`. A test sweeps the shipped tables and fails if
anything claims a vendor quote it does not have.

### Tier 2 — technology-level bands

`plant.sku.benchmarks`. Twenty-six technologies with overnight capital cost,
fixed O&M, and for storage a **split between $/kW and $/kWh**.

The split is the load-bearing design decision. A table carrying only $/kW
makes hundred-hour storage look absurd; a table carrying only $/kWh makes a
flywheel look free. Carrying both lets the same table answer "what does a
4-hour LFP system cost" and "what does a 100-hour iron-air system cost"
without a second set of numbers.

Confidence is honest and mostly low:

| Confidence | Default band | What it means |
| --- | --- | --- |
| `QUOTED` | ±5% | A vendor quote. Nothing in this package carries one. |
| `BUDGETARY` | ±25% | A vendor's non-binding number, or a near equivalent. |
| `BENCHMARK` | ±30% | A published range with real procurement behind it. |
| `INDICATIVE` | ±50% | A target, a projection, or a handful of projects. |

Utility PV, land-based wind and four-hour lithium are `BENCHMARK`. Iron-air,
gravity storage and floating offshore wind are `INDICATIVE` with bands of
±50% or worse, because the public figures are vendor targets rather than
delivered costs and a ±15% band around a target is a fiction dressed as an
estimate.

### Adding them up

A plant estimate is tier 2 **plus** tier 1, and `total_plant_capex` does the
sum in one place so the convention cannot drift:

```python
from plant.sku.benchmarks import total_plant_capex

total_plant_capex(
    "pv_utility_tracking",
    power_mw=100.0,
    interconnection_usd=bill.total_at(0.5),
)
```

Every tier-2 band **excludes interconnection**, which is stated on the module
and tested. Double-counting it — once inside a $/kW benchmark that already
included it, once from the bill of materials — is a common and expensive
mistake. The share is material: a $12M interconnection is 9% of a 100 MW
plant and over 50% of a 10 MW one, which is the whole reason the bottom-up
tier exists.

## What the bands change

Carrying ranges rather than point estimates is not bookkeeping. Two findings
came straight out of it.

**The flow battery crossover is gone.** The received wisdom is that vanadium
flow beats lithium past 8-10 hours because its energy cost is lower. On the
published figures that is no longer true — lithium's energy cost fell below
vanadium's — and on these bands flow never crosses lithium at any duration.
`benchmarks/duration_crossover.py` demonstrates it; a test pins it so the
note and the numbers cannot drift apart. A crossover claim sourced from
before about 2021 describes a market that no longer exists.

**A capital ranking is not a ranking.** The same script shows compressed air
cheapest per kW at every duration from 8 hours up, then shows that its 54%
round-trip efficiency costs $1,084/kW in charging energy over twenty years
against a $650/kW capital advantage. And that its low energy band is a
solution-mined salt cavern, which is a site cost rather than a technology
cost. Both caveats print alongside the table rather than in a footnote.

## Reading a report from this package

Every capital number comes with a band and a confidence. A bill of materials
prints:

```
mid $3,215,500 / band $2,435,375 to $3,995,625 / ±32%
```

and reports its **weakest** constituent confidence rather than an average,
because averaging lets nine quoted items launder one guess.

Two different "how wide" figures exist and are easy to confuse:
`half_width` is the ±35% a source quotes; `spread` is `high/low - 1`, which
for the same band is 108%. Reports print `half_width`. An earlier version
printed `spread` under a ± label and claimed a ±35% transformer price was
±108%.

## What is still missing

- Installation labour as a separate tier. Currently folded into the
  `installed` scope of tier 2, which is where published benchmarks put it,
  but it is the line item that varies most by region.
- An escalation index. `CostBand.escalate` requires one and refuses to guess,
  which is correct and also means nothing in this package can currently move
  a band between years. The producer price index for power transformers is
  the one that matters most.
- Operating cost beyond fixed O&M. Variable O&M is a dispatch input and
  belongs with the market model.

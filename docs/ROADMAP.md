# Roadmap

The claim is **the interconnection and equipment detail that plant models
omit, priced — across whatever is actually being interconnected.**

## The scope changed, and why

The first version of this document fixed scope at utility-scale PV plus
storage and argued that breadth was not reproducible. That was the wrong call
and it has been reversed.

The reason it was wrong: **the depth is in the shared layer, not in the
conversion physics.** Phases 1 to 3 built a single-diode model, an electrical
network, a loss waterfall and a hazard bridge, and only the first of those
knew it was PV. A pumped-hydro scheme and a hydrogen cogeneration plant need
the same collection network, the same two-term transformer losses, the same
short-circuit screen and the same capital stack — so the marginal cost of a
tenth technology is one envelope and one set of conversion curves, against a
shared layer that is already written. Narrowness bought nothing.

What it did buy was an architecture built around one technology's internals,
which is the usual reason a plant model stays narrow. :mod:`plant.tech` is the
correction: every technology is a **generator**, a **store** or a **fuel
converter**, the plant layers talk to those interfaces, and the interesting
plants are more than one at once.

## Technology coverage

| technology | state | notes |
|---|---|---|
| photovoltaic | **done** | cross-checked against `pvlib` over the whole CEC library |
| lithium battery, 4 chemistries | **done** | adapter onto `pack` and `arb` |
| iron-air | **done** | 100 h, 50% round trip, hydrogen evolution near full |
| pumped hydro | **done** | head and part-load dependence |
| compressed air, diabatic + adiabatic | **done** | pressure, throttling, fuel |
| liquid air | **done** | liquefaction and boil-off |
| flywheel | **done** | flat efficiency, 18%/day standing loss |
| gravity | **done** | the control case |
| thermal store | **done** | contains a Rankine efficiency, flagged |
| solar thermal: trough, tower, linear Fresnel, dish | **parts and prices only** | 438 SRCC collectors, 12 trough collectors and 8 receivers ingested with their efficiency and IAM fits, plus two CSP cost bands. The receiver, the field and the power block are not modelled. |
| hydrogen: electrolyzer, fuel cell, turbine, cogeneration | **parts and prices only** | three electrolyzers and two fuel cells as SKUs, and five cost bands including peaker and baseload duty. No dispatch model. |
| wind | **parts and prices only** | 287 turbines with measured power curves, `power_at()` interpolation and cut-in read off the curve; three cost bands. No wake model and no plant model — `firm` has the generation quantiles already. |
| PV arrangements: single-axis, dual-axis, bifacial, floating, agrivoltaic | **single-axis done** | `plant.resource.tracking` does single-axis with backtracking and cross-axis tilt, exact against pvlib over 48 configurations. Dual-axis, bifacial, floating and agrivoltaic are not started. |
| geothermal, biomass, marine | not started | named so the omission is explicit. SAM's wave and tidal libraries are a power *matrix* rather than a power curve, which is a different shape and is documented in `SAM_LIBRARIES` rather than silently skipped. |

## Interconnection — the part the whole thing is for

Expanded well beyond the original phase 5, because this is what the package
claims and the claim is about equipment, not screens. Three interconnection
paths, each implying different equipment and a different economic model:

**Direct site interconnection.** Behind a single customer's meter or at a
dedicated substation. No network upgrade, a station transformer, and the
economics of avoided retail rate rather than a market price.

**Transmission interconnection.** The FERC large-generator path, or the
equivalent state process. Implies a POI switchyard, line terminals, breaker
positions in the right configuration (ring bus, breaker-and-a-half), relaying,
communications to the control centre, metering to settlement standard, and
whatever network upgrades the study assigns. Economics follow the ISO: energy
and ancillary co-optimization where there is a market, an avoided-cost tariff
where there is not.

**Distribution interconnection.** FERC fast-track or Rule 21 and their state
equivalents, with the 15%-of-peak-load screen, the 10× line-section screen and
the rest of the ladder. Implies reclosers, direct transfer trip where
anti-islanding cannot be demonstrated, a dedicated transformer, possibly a
line extension, and voltage regulation equipment the hosting-capacity analysis
calls for.

What has to be modelled for each, and is not yet:

- **The equipment the requirement implies, as parts.** A direct transfer trip
  scheme is a cost and a lead time; so is a breaker position; so is a
  second relaying path. The SKU layer is where those belong and it already
  holds transformers and conductor.
- **The screens, with margins.** Pass/fail is useless; "fails screen 2 by 3%"
  is a different project from "fails by 60%".
- **Short-circuit contribution by technology.** This is where
  `Capability.INVERTER_BASED` earns its place: a current-limited resource
  contributes 1.1-1.5 pu and a synchronous machine 5-7, so a PV plant and a
  pumped-hydro scheme of the same rating are not the same interconnection
  problem at all.
- **Inertia and weak-grid screens.** Short-circuit ratio at the POI, and who
  provides inertia — which the capability flags already answer.
- **The economic model per market.** Energy and ancillary co-optimization,
  capacity accreditation (which turns on *duration*, and differs by ISO),
  interconnection cost allocation, and the generation stack the resource is
  displacing.

## Phases

| phase | scope | state |
|---|---|---|
| 0 | SKU database + resolver + cost bands | **done** |
| 1 | Conversion physics + pvlib cross-check | **done** |
| 2 | Plant electrical network | **done** |
| 3 | Resource + `hzrd` bridge: forcing, exposure, performance derates | **done** |
| 4 | OpenDSS + QSTS | **done** |
| 5 | Interconnection: screens, implied equipment, market economics | **partly done** |
| 6 | Economics | **done** |
| 7 | `rsk` coupling | **done** |
| 8 | The Panel | **done** |
| T | Technology layer: generators, stores, fuel converters | **partly done** |

The ordering is a dependency chain, not a preference. Phase 0 came first
because every loss and every dollar downstream resolves to a part, and
phase 2 could not start before the resolver returned real transformer
impedances — and phase 2's own output then showed that those transformers,
not the cable, are what the collection loss is mostly made of.

### Phase 0 — the SKU database — **done**, and wider than specified

The plan asked for CEC module and inverter ingestion plus a resolver. What
got built covers six of SAM's fourteen libraries — adding 296 wind turbines,
437 SRCC collectors and the physical trough collectors and receivers — for
**24,796 parts across 19 classes**, with all fourteen libraries documented in
`SAM_LIBRARIES` whether read or not.

The part the plan did not anticipate: **none of those libraries carries a
price.** Twenty-four thousand parts specified to four decimal places and not
one dollar figure, because a module price is a contract term that moves 20% in
a quarter. So the cost layer became two tiers rather than one — part-level
bands for the things the interconnection bill has to price individually, and
`plant.sku.benchmarks` with 26 technology-level bands from the NREL ATB, the
NREL cost benchmarks, PNNL and Lazard for everything above the switchyard
fence. Point estimates are not representable: `CostBand` is the primitive and
`.mid` is derived from it. [`docs/cost-data.md`](cost-data.md) is the account.

What that bought, beyond honesty: `benchmarks/duration_crossover.py` found
that the flow-battery crossover against lithium **no longer exists at any
duration** — the 8-to-10-hour figure was formed against 2018 lithium prices —
and that compressed air's apparent win on capital at every duration above 8
hours is erased by its 54% round-trip efficiency and conditional on salt-cavern
geology besides. Neither finding is visible to a model carrying point prices.

### Phase 2 — the plant electrical network — **done**

```
module → string → combiner → DC bus → inverter
       → LV winding → pad-mount xfmr → MV feeder
       → collection bus → GSU → POI
```

Built with real impedances throughout, producing the things SAM gives as a
single derate: `I²R` in every conductor at the solved conductor temperature,
transformer no-load and load loss separately, clipping computed against real
MPPT windows, voltage at every tap on every collection circuit, and
curtailment solved for rather than clipped off the end.

Three pieces turned out to be worth more than expected:

- **The array is solved as one circuit.** Wiring resistance adds exactly onto
  the series resistance of the series-parallel composite, so the maximum
  power point is found *with the wiring in the circuit* rather than found
  without it and then derated. That splits the DC wiring loss into the `I²R`
  the copper takes and the smaller displacement term from holding the modules
  off their own maxima — a decomposition that subtracting `I²R` from the ideal
  cannot produce.
- **The waterfall closes exactly.** Every category is a difference between two
  adjacent points on one chain, so they telescope to the gap between ideal DC
  and net at the POI to float precision. `LossWaterfall.check()` runs before
  any result is returned.
- **The dimensions are derived, not assumed.** `choose_modules_per_string`
  takes the longest string clearing both the cold-voltage ceiling and the hot
  MPPT floor, and refuses outright when no count clears both — which is the
  answer for a surprising number of real module and inverter pairings.

**The validation gate did not come out as written**, and
`docs/collection-loss.md` says so at length rather than tuning the cable
lengths until it did. The short version: the subtotal from the inverter AC
terminals to the POI is 1.21% of ideal DC energy, below the 2–4% range; adding
DC wiring and site auxiliary load — which several published loss stacks fold
into the same line — gives 2.41%, inside it. The gate does not discriminate
because the published range does not state its own scope. What would
discriminate is measured plant data.

Two findings from the run that were not anticipated:

- The subtotal is dominated by the **transformers**, not the cable: 1.00%
  against the MV circuit's 0.12%, and that ordering survives every layout in
  the sensitivity sweep including one with 2.5 km spans.
- Taken over the top 1% of generating intervals the same subtotal is **0.95%**
  — *lower* than the energy-weighted figure. Transformer core loss is a fixed
  number of watts, so its share is largest when output is smallest. A
  rule-of-thumb derate quoted at the design point and applied to annual energy
  has its sign of error backwards for this plant.

What phase 2 does **not** do, deferred with reasons:

- **Phase unbalance.** The solve is positive-sequence. Quantifying unbalance
  needs an unbalanced three-phase solver, which is phase 4.
- **Module mismatch and row-to-row shading.** Carried as an explicit
  `mismatch_derate` assumption rather than modelled, because the parameter
  spread is not in the CEC list and the shading needs the geometry phase 3
  brings.
- **Protection.** No fault current, no coordination. Phase 5.
- **Conductor tapering.** Every span on a circuit uses one conductor size.

### Phase 3 — resource and the `hzrd` bridge — **done**

**Done: the contract, the exposure map, the performance channel, and the
fragility hand-off.** `plant.hazard` carries all four and they are exercised
end to end — `docs/hazard-channel.md` runs the reference plant with the hazard
derates on and compares the result against phase 2's collection system.

**Also done: the resource chain**, which was the larger half and is what turns
this from a model of a plant into a model of a plant *at a place*.
`plant.resource` composes solar position, clear-sky modelling, decomposition,
three transposition models and single-axis tracking with backtracking, and
every one of them is checked against pvlib in `docs/pvlib-crosscheck.md`.

The agreement falls into three groups and the grouping is the point. **Air
mass, clear-sky irradiance and tracker rotation are exact** to floating-point
round-off — and the tracker figure covers 48 configurations, which is the most
valuable number in that table because the geometry is short and its sign
conventions are a minefield. **Solar position differs by 0.012°**, which is
the published accuracy of the Michalsky method and is deliberate: it
propagates to under 0.3% of plane-of-array irradiance at an 80° incidence
angle, two orders of magnitude below the decomposition term.
**Transposition lands within 0.03%** of pvlib on annual energy, which is the
check that verified the Perez coefficient table — 48 numbers that cannot be
validated by reading them.

Two things the cross-check found rather than inspection. The backtracking
correction had a sign error visible *only* on cross-tilted ground, where the
projection goes negative and clipping it instead of taking its magnitude
points the tracker at the ground. And the relative-difference floors did not
cover the new quantities, so a 4 W/m² difference reported as a relative error
of 3×10⁹.

**One disagreement is published rather than resolved.** The Ineichen
clear-sky model's `exp(0.01 m^1.8)` enhancement term is in the published
formulation, and pvlib made it opt-in after finding it misbehaves at high air
mass. Both positions are defensible. This package defaults to applying it —
following the paper it cites — makes it a parameter, and reports that it is
worth **3.2% of annual clear-sky GHI**.

What the resource chain still does not do, each named with what it is worth:
horizon shading from terrain; the row-to-row shading that remains *after*
backtracking; spectral correction; bifacial rear-side gain; and the ERA5
downscaling onto DEM terrain that `hzrd` already has and this does not yet
call.

#### The bridge is a contract, not an import

The first thing the build established, and it changed the design. `hzrd`'s
hazard kernels are pure numpy — which looked like an invitation to import
them — but they reach a foundation layer whose schemas import `pyspark`. So a
soiling calculation that imported `hzrd` would install Spark. What crosses the
boundary instead is data in a documented shape: daily rows for one H3 cell,
with the column names in `plant.hazard.perils` transcribed from `hzrd`'s own
schema files and a test that checks they have not drifted.

That test earned its keep immediately. The first version of the peril table
gave `snow_shedding` an index column that does not exist — it is a *support*
model publishing a `shedding_probability` in a forecast window, not a hazard
family publishing an index.

#### The exposure map needed a third column

The plan listed asset classes against perils. The useful map needs the
**channel**: a peril reaches an asset either by degrading its performance —
soiling costs output and nothing breaks — or by threatening its survival. The
two need different mathematics and feed different places, and a table without
the distinction invites a soiling index to be handed to a fragility curve.
Some pairs are both, and are listed twice: wind on a tracker is a stow event
when it is moderate and a structural failure when it is extreme.

#### What the performance channel is worth

The headline from `docs/hazard-channel.md`: at Kimber's mid-range soiling rate
of 0.15%/day, soiling costs **5.14%** of ideal DC energy against the **1.21%**
the entire collection system loses — a factor of 4.2. Across Kimber's
published range the figure moves from 0.74% to 6.88%, a factor of nine, which
is the honest framing: the rate is the answer and no amount of electrical
modelling closes a gap that size. What the model adds over a typed-in monthly
percentage is the *timing* — the loss peaks just before the monsoon breaks and
resets in an afternoon — which is what couples to a price series.

A second, unanticipated result from the same run: the **inverter ambient
derate costs nothing at this site, and not because it is small**. Of the 681
hours above 40 °C, *zero* were hours the plant was clipping. The diurnal
temperature peak lags solar noon by three hours, so by the time the ceiling
comes down the output has already left it. The published generalisation that
ambient derating costs a fraction of a per cent is right here for a reason
unrelated to the derate's magnitude, and would stop being right at a site
whose temperature and irradiance peaks coincided.

#### The fragility layer refuses to answer

`plant.hazard.fragility` is written around the mistake recorded below: a
lognormal with a default median of 0.6 against a *normalized* index produced
\$64 bn of capital with no spread in it. So a `Fragility` has no median until
`calibrate()` has solved one against an observed annual failure rate, it will
not calibrate without a traceable source for that rate, and `probability()`
raises while the median is `None`. None of the shipped priors carries a
median; shipping one would ship the mistake. When no median reproduces the
observed rate, that is reported as the finding — the intensity measure or the
dispersion is wrong — rather than as an error.

The consequence model prices a failure against a *simulated year* rather than
a capacity factor, so a transformer that floods in June costs more than one
that floods in December. `to_rsk_records` shapes frequency, severity and
provenance for the hand-off, and deliberately collapses the within-storm
dependence that `rsk`'s episode resample exists to restore.

#### Still to do in this phase

- **Terrain downscaling.** ERA5 lapse-corrected onto DEM terrain and `hzrd`'s
  wind kernels for roughness and topographic position. `plant.resource` takes
  a site and measurements; what it does not yet do is take them from `hzrd`'s
  downscaled fields, where the Austria run put the terrain correction at 8 °C
  in alpine terrain.
- **The stow channel made exact.** Now possible: `stow_derate` needed two
  irradiance series and refused to invent one, and the tracker geometry can
  now produce the stowed series directly.
- **A real gold export** to replace the written-down rainfall pattern in
  `benchmarks/synthetic_year.py`, which should be deleted rather than kept as
  a fallback once there is one. The clear-sky generator in the same file is
  already superseded by `plant.resource` and should go first.

#### The exposure table

| asset class | models that reach it |
|---|---|
| PV module / tracker | wind loading, wet snow accretion, snow shedding, ice load, time of wetness, soil saturation surplus |
| tracker foundation | frost heave, wet-dry cycling, soil saturation surplus, water deficit |
| collection conductor | wind loading, ice load, galloping onset, conductor heating, wind fatigue |
| MV transformer / switchgear | wind loading, time of wetness, rain-on-snow, soil saturation surplus |
| inverter enclosure | conductor heating (thermal derate), time of wetness, icing opportunity |

`plant.hazard.exposure.EXPOSURE` is the machine-readable form, with a channel
and a reason on every row.

#### Three lessons carried across

Expensive to learn and all three now encoded rather than remembered:

- Calibrate the fragility median against an observed failure rate. The
  library default of 0.6 against a normalized index produced \$64 bn of
  capital with no spread in it. `Fragility.calibrate` is now mandatory.
- A simulated year must be a draw of **weather**, shared across perils, or
  the dependence you measure is the independence you manufactured.
- A global multiplier gives dependence with no structure. The episode
  resample gives the right **signs**; verify with the counterfactual — run
  the shock alone with the day pattern off, and if it reproduces the result
  the weather contributed nothing.

### Phase 4 — OpenDSS and QSTS — **done**

Via `dss-python` / `opendssdirect.py`: cross-platform, no Windows COM. Export
the plant and host feeder to a `.dss` circuit; host feeders are IEEE 13 / 34 /
123 / 8500-node plus a real distribution circuit where obtainable.

**The performance problem is the design problem.** 8,760 hours of sub-hourly
unbalanced three-phase is slow. The mitigations — snapshot reuse,
representative-day reduction inside optimization loops, full QSTS only for a
final certification run — have to be decided before the architecture settles
around them.

Before trusting it on an 8,500-node feeder, check it against a hand-calculated
voltage drop on a trivial radial one.

### Phase 5 — interconnection — **partly done**

**Done: fault contribution, the screens, and the equipment the requirements
imply.** **Not done: the market economics**, which is the remaining third and
is where the ISO, the regulator and the generation stack enter.

#### Fault contribution is where the technology layer pays off

A 50 MW synchronous machine contributes **3.8 times** the fault current a
50 MW inverter-based plant does — 3.80 kA against 1.00 kA at a 34.5 kV point.
The same megawatts, and almost everything an interconnecting utility cares
about turns on the difference. `plant.interconnect.fault` dispatches on
`Capability.INVERTER_BASED`, carries the decay (an inverter's contribution
does not decay and a machine's does, which is itself worth seeing in a table),
and **refuses to guess** for a technology that declares neither capability.

It also records the *basis*, because the two are different kinds of claim: an
inverter's current limit is a firmware setting that can be changed and a
machine's sub-transient reactance is a property of the iron that cannot.

A check that fell out of the build: the peak asymmetry factor computed from
the point's X/R approaches 2.6 at a transmission X/R, which is exactly the
ratio the shipped breaker records use between their close-and-latch and
interrupting ratings. The two halves of the model agree without having been
made to.

#### The screens report margins, and the numbering is deliberately absent

FERC's SGIP, Rule 21, New York's SIR and every other analogue test
substantially the same things in a different order with different numbers,
and the numbering has changed between revisions of each. So the screens are
named for *what they test*, every threshold is a parameter, and
`Jurisdiction` carries the sets that differ. A library that hardcoded
"Screen 2" would be wrong somewhere immediately and silently.

Implemented: penetration against line-section peak load; fault contribution;
line-section stiffness; steady-state voltage rise (which binds at *minimum*
load — the case the penetration screen does not look at, and which the
penetration screen is a crude proxy for); voltage step on trip; transformer
grounding; network secondary; and system strength. Every one reports its
margin and its consequence, and `run_screens` runs them all even after one
fails, because a plant failing only penetration gets resized and one failing
three is at the wrong point on the system.

Two details worth recording. The grounding screen is a *consequence* rather
than a margin: an ungrounded plant source on an effectively grounded circuit
puts about 1.73 pu on the unfaulted phases when the utility breaker opens,
against insulation rated for about 1.25, and equipment fails along the whole
feeder rather than at the plant. And system strength is reported as **not
applicable** to a synchronous resource rather than as a number, because a
machine contributes to the very strength the metric measures.

#### Failed screens buy equipment, and that is the mechanism

`plant.interconnect.equipment` turns requirements into parts, and every line
item carries **what required it** so a reviewer can argue with the
requirement rather than with a total. A failed grounding screen buys a
grounding transformer; a failed voltage-rise screen buys regulation, and
absorbing vars to fix it costs energy every hour the plant runs — which shows
up in `plant.electrical` as extra `I²R`; a failed system-strength screen buys
a synchronous condenser, flagged conditional because it depends on a
judgement the model cannot make.

The three paths are different projects rather than different sizes, and
`docs/interconnection.md` prices the same 50 MW plant through each:

| path | items | equipment cost | $/kW | sets the schedule |
|---|---:|---:|---:|---|
| direct site | 3 | \$72,200 | \$1.44 | main breaker, 32 weeks |
| distribution | 9 | \$442,300 | \$8.85 | utility switchgear allowance, 60 weeks |
| transmission | 9 | \$2,945,500 | \$58.91 | step-up transformer, 100 weeks |

Transmission costs forty times what a direct site connection does for the
same plant, and the gap is not the breaker — it is the switchyard, the
redundant protection, the telemetry and the two communications paths, none of
which a behind-the-meter connection needs at all.

**Lead time is rolled up separately from cost** because for the high-voltage
items it is the binding constraint: a 100 MVA step-up at 100 weeks and a
245 kV breaker at 78 decide a schedule in a way their prices do not, and
missing an in-service date usually means losing a queue position. The cost
ranking and the schedule ranking are different orderings, which is the reason
both are reported.

Three errors the build made and the tests caught. A ranking objective passed
where a constraint was expected silently resolved to no part, pricing the
step-up transformer at zero. The step-up was then sized against its ONAN
rating rather than its forced-cooling rating, rejecting the 100/133 MVA unit
the industry would actually use. And the utility screens leaked into the
direct-site path, putting a utility switchgear allowance on a behind-the-meter
connection that is not subject to those screens at all.

#### Still to do in this phase

- **The economic model per market.** Energy and ancillary co-optimization
  where there is a market and an avoided-cost tariff where there is not;
  capacity accreditation, which turns on *duration* and differs by ISO;
  interconnection cost allocation; and the generation stack the resource
  displaces. `arb`, `mkt` and `nodal` supply most of the machinery.
- **Protection coordination against the utility's actual devices.** The curve
  machinery exists in `plant.sku.protection` and is not yet wired to the
  interconnection path, so a plant's relay and the utility's recloser are
  not yet checked against each other automatically.
- **Network upgrades**, which are deliberately not modelled: they are a
  property of the system rather than of the plant, and no amount of plant
  data predicts them.

### Phase 6 — economics — **done**

MACRS 5-year plus bonus; ITC/PTC with the IRA adders — domestic content,
energy community, prevailing wage and apprenticeship — as **toggles with
eligibility tests**, not assumptions; partnership flip, sale-leaseback, cash,
merchant.

**DSCR-sized debt**, with the debt sized off the P90 of the simulated revenue
distribution rather than a rule-of-thumb haircut. That is where `rsk`'s tail
work pays: the sizing is read off a distribution.

Revenue from `arb` + `mkt` + `nodal`: real nodal prices with a real dispatch,
scored against a perfect-foresight denominator.

### Phase 7 — `rsk` coupling — **done**

`plant` supplies the fragility curves per equipment class and the consequence
model — MWh not generated × price from `mkt`. `rsk` does the rest of the
chain: hazard index → fragility → Poisson frequency → compound-Poisson
severity → TVaR → Euler allocation.

### Phase 8 — the Panel — **done**

A `plat.Panel`, the same host the CAISO dispatch explorer uses. Sliders for
GCR, DC/AC ratio, tracker versus fixed, transformer kVA, conductor size and
POI limit; re-runs an 8,760-hour energy model in the browser and reports
losses **by cause** rather than as one derate. Figures from the existing kit:
loss waterfall, voltage profile, hosting capacity curve, exceedance curve for
annual energy, Lorenz for capital concentration across equipment, 3-D surface
for the resource × price copula. A `plat.Map` panel for siting, with H3 hazard
cells and the collection network as real geometry.

**Validate the browser model against the Python**, one-sided and stated, the
way the DP was validated against `arb`'s LP. That check is what caught the
inverter-limit bug — a grid-side versus storage-side cap, and a quiet η
derate.

## Deferred inside the completed phases

Named here rather than left implicit, because an omission nobody wrote down
reads later as an oversight.

- ~~**Tracker geometry and backtracking.**~~ **Done in phase 3.**
  `plant.resource.tracking` implements single-axis rotation, backtracking and
  cross-axis tilt, checked exactly against pvlib over 48 configurations —
  which is where the backtracking sign error surfaced. `SKUClass.TRACKER`
  carries four records with rotation limits, GCR range, stow wind and slope
  tolerance. The reference plant is still fixed-tilt, which is now a choice
  rather than a limitation.
- ~~**Transposition and solar position.**~~ **Done in phase 3.**
  `plant.resource` has Michalsky solar position, Ineichen clear sky, Erbs and
  DISC decomposition, and isotropic, Hay-Davies and Perez transposition.
  `plant.convert` still *accepts* plane-of-array irradiance directly, which is
  deliberate: it keeps the conversion physics testable without a resource
  chain attached to it.
- **The NOCT cell temperature model.** The CEC `T_NOCT` column is carried on
  every `ModuleSKU` and nothing uses it. SAM's NOCT model needs an iterative
  solve coupled to module efficiency, and approximating it would be worse
  than not having it.
- **Diffuse IAM.** `plant.convert.iam` is the beam modifier. The sky-dome
  integral for diffuse and ground-reflected irradiance is a separate number
  per surface geometry and is not implemented.
- **Spectral correction and soiling.** Both belong with the resource layer.
- ~~**MV ampacity.**~~ **Partly closed, and the gap was worse than this note
  said.** It described a wrong *rating basis*; what was actually happening is
  that the catalogue had **no medium-voltage conductors at all**, so the
  reference plant ran a 600 V cable on a 34.5 kV feeder for the whole of
  phase 2. Nothing flagged it, because the loss model only ever asks a
  conductor for resistance and the sizing model only ever asks it for
  ampacity, and both are perfectly well defined on the wrong cable.
  `plant.sku.passive` now ships six 35 kV class records quoted at 90 C with
  IEEE 835 direct-burial ampacities, and `Feeder.__post_init__` refuses a
  conductor rated below its circuit voltage. The ampacities are
  *representative* rather than computed — a real study solves Neher-McGrath
  for its own soil resistivity, burial depth, spacing and load factor — and
  they carry that basis in `install_method` so the two tables cannot be
  compared by accident.
- **The DC side had the same defect and it was found by looking for it.** A
  string reaches 1,437 V open-circuit on a cold morning and the sizing model
  checked that against the inverter, never against the cable — which was
  600 V building wire. Eight 2 kV PV Wire records ship and `check_block` has
  two new voltage-class checks. The consequence was a *design* change rather
  than a reporting one: PV Wire's 90 C ampacity column means the combiner run
  needs 12 parallel sets rather than 13, which is $63,720 of aluminium not
  bought against 0.03 points of extra DC wiring loss.
- **Switchgear, relays, combiners, foundations, SCADA.** The `SKUClass`
  members exist; the tables do not. Relay TCC curves are a phase 5
  dependency.

## Honest cautions

- **This is a multi-month build and the technology list makes it longer.**
  The shared layer is what makes each additional technology cheap, but
  "cheap" is still an envelope, a set of conversion curves, a validation
  document and a test file each.
- **The SKU database is data curation, not coding**, and it decays. Phase 0
  shipped the ingestion and the staleness policy rather than a table, which is
  the right shape — but the curation itself is a standing cost, and the first
  thing the ingestion found was that the CEC does not date its parts.
- **QSTS is slow.** Decide the time-step strategy before the architecture is
  fixed around it.
- **Most of the credibility sits in the validation**, not in the feature list.
  Phase 1 published its disagreements with `pvlib` and the CEC fit's own
  residual against its own nameplate; every later phase needs the equivalent.

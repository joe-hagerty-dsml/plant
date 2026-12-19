# Roadmap

The claim is not "a better SAM". It is **the interconnection and equipment
detail SAM omits, priced**. That is measurable, it is not being done
elsewhere, and it is where a power-systems background is the differentiator.

Scope is fixed at the start and deliberately narrow: **utility-scale PV plus
storage**. No CSP, no geothermal, no marine, no biomass. One host feeder, one
point of interconnection. Narrow and deep is the opposite of SAM's breadth and
it is the only version of this that gets finished.

## Phases

| phase | scope | state |
|---|---|---|
| 0 | SKU database + resolver | **done** |
| 1 | Conversion physics + pvlib cross-check | **done** |
| 2 | Plant electrical network | **done** |
| 3 | `hzrd` bridge: forcing, exposure, performance derates | not started |
| 4 | OpenDSS + QSTS | not started |
| 5 | Interconnection screens | not started |
| 6 | Economics | not started |
| 7 | `rsk` coupling | not started |
| 8 | The Panel | not started |

The ordering is a dependency chain, not a preference. Phase 0 came first
because every loss and every dollar downstream resolves to a part, and
phase 2 could not start before the resolver returned real transformer
impedances — and phase 2's own output then showed that those transformers,
not the cable, are what the collection loss is mostly made of.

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

### Phase 3 — the `hzrd` bridge

The richest integration in the plan, because `hzrd`'s seventeen models reach
plant equipment through *different* exposure sets.

| asset class | models that reach it |
|---|---|
| PV module / tracker | wind loading, wet snow accretion, snow shedding, ice load, time of wetness, soil saturation surplus |
| tracker foundation | frost heave, wet-dry cycling, soil saturation surplus, water deficit |
| collection conductor | wind loading, ice load, galloping onset, conductor heating, wind fatigue |
| MV transformer / switchgear | wind loading, time of wetness, rain-on-snow, soil saturation surplus |
| inverter enclosure | conductor heating (thermal derate), time of wetness, icing opportunity |

Resource forcing reuses `hzrd`'s downscaling directly — ERA5 lapse-corrected
onto DEM terrain, wind kernels for roughness, slope and topographic position
— so a plant on a ridge and a plant in the valley below it get genuinely
different resource. The Austria run put that correction at 8 °C in alpine
terrain.

The part with no SAM equivalent is **hazard to performance rather than to
failure**: soiling accumulation between rain events, snow cover and shedding
against tilt and stow state, thermal derate on the collection system, tracker
stow events above the stow wind speed, and icing availability loss for wind.
Stow events in particular are countable, directly attributable generation
losses rather than an availability factor.

Three lessons from the hazard work carry across and were expensive to learn:

- Calibrate the fragility median against an observed failure rate. The
  library default of 0.6 against a normalized index produced \$64 bn of
  capital with no spread in it.
- A simulated year must be a draw of **weather**, shared across perils, or
  the dependence you measure is the independence you manufactured.
- A global multiplier gives dependence with no structure. The episode
  resample gives the right **signs**; verify with the counterfactual — run
  the shock alone with the day pattern off, and if it reproduces the result
  the weather contributed nothing.

### Phase 4 — OpenDSS and QSTS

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

### Phase 5 — interconnection screens

IEEE 1547-2018 ride-through and trip settings by category; FERC fast-track
(the 15%-of-peak-load screen, the 10× line-section screen, and the rest of the
ladder); Rule 21 and equivalent state processes; short-circuit contribution
and SCR at the POI; protection coordination from the SKU relay TCC data.

Output is screen-by-screen pass/fail **with the margin on each**, because
"fails screen 2 by 3%" is a different project from "fails by 60%". The
resolver's `NoMatch` diagnostics already follow the same convention.

The short-circuit screen is where the equipment detail earns its keep: an
inverter-based resource is current-limited, which changes the fault
contribution calculation fundamentally relative to a synchronous machine.

### Phase 6 — economics

MACRS 5-year plus bonus; ITC/PTC with the IRA adders — domestic content,
energy community, prevailing wage and apprenticeship — as **toggles with
eligibility tests**, not assumptions; partnership flip, sale-leaseback, cash,
merchant.

**DSCR-sized debt**, with the debt sized off the P90 of the simulated revenue
distribution rather than a rule-of-thumb haircut. That is where `rsk`'s tail
work pays: the sizing is read off a distribution.

Revenue from `arb` + `mkt` + `nodal`: real nodal prices with a real dispatch,
scored against a perfect-foresight denominator.

### Phase 7 — `rsk` coupling

`plant` supplies the fragility curves per equipment class and the consequence
model — MWh not generated × price from `mkt`. `rsk` does the rest of the
chain: hazard index → fragility → Poisson frequency → compound-Poisson
severity → TVaR → Euler allocation.

### Phase 8 — the Panel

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

- **Tracker geometry and backtracking.** `SKUClass.TRACKER` exists and has no
  records. Single-axis rotation, backtracking, cross-axis tilt and slope
  belong with the transposition model in phase 3. The reference plant is
  fixed-tilt for that reason.
- **Transposition and solar position.** `plant.convert` takes plane-of-array
  irradiance and cell temperature as given. Getting POA from GHI/DNI/DHI is
  phase 3 work and is where `hzrd`'s forcing arrives.
  `benchmarks/synthetic_year.py` has a clear-sky chain — Cooper, Haurwitz,
  Erbs, isotropic transposition — so the phase 2 validation run has a
  resource, and it lives in `benchmarks/` precisely so it is not mistaken for
  that work.
- **The NOCT cell temperature model.** The CEC `T_NOCT` column is carried on
  every `ModuleSKU` and nothing uses it. SAM's NOCT model needs an iterative
  solve coupled to module efficiency, and approximating it would be worse
  than not having it.
- **Diffuse IAM.** `plant.convert.iam` is the beam modifier. The sky-dome
  integral for diffuse and ground-reflected irradiance is a separate number
  per surface geometry and is not implemented.
- **Spectral correction and soiling.** Both belong with the resource layer.
- **MV ampacity.** `ConductorSKU.ampacity_a` is the NEC value, which governs
  the DC side and not the MV collection circuit. The Neher-McGrath /
  IEEE 835 calculation that does govern it is not implemented, and phase 2
  must flag MV segments rather than silently applying the NEC table.
- **Switchgear, relays, combiners, foundations, SCADA.** The `SKUClass`
  members exist; the tables do not. Relay TCC curves are a phase 5
  dependency.

## Honest cautions

- **SAM is roughly two decades of NREL work on a C++ compute core.** "Deeper"
  is bigger, not smaller. The suite reuse is a genuine multiplier, but this is
  a multi-month build even scoped to PV plus storage.
- **The SKU database is data curation, not coding**, and it decays. Phase 0
  shipped the ingestion and the staleness policy rather than a table, which is
  the right shape — but the curation itself is a standing cost, and the first
  thing the ingestion found was that the CEC does not date its parts.
- **QSTS is slow.** Decide the time-step strategy before the architecture is
  fixed around it.
- **Most of the credibility sits in the validation**, not in the feature list.
  Phase 1 published its disagreements with `pvlib` and the CEC fit's own
  residual against its own nameplate; every later phase needs the equivalent.

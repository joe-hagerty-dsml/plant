# Changelog

All notable changes to `plant` are recorded here, following
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Changed

- **Prices are bands, not numbers.** `Cost` is replaced by `CostBand`
  throughout: a low, mid and high with a `Confidence` level that sets the
  default width — 5% for a quote, 25% budgetary, 30% benchmark, 50%
  indicative. A point estimate is no longer representable, because no
  SKU-level price database for power plant equipment exists and a point price
  is therefore always a fabrication. A bill of materials reports
  `mid / band / ±%` and takes its **weakest** constituent confidence rather
  than an average, since averaging lets nine quoted items launder one guess.
  `escalate()` still refuses to move a band across years without an index, and
  now downgrades a `QUOTED` band when it does, because a quote is precise by
  virtue of being dated.

- **Scope.** The package was fixed at utility-scale PV plus storage, on the
  argument that breadth was not reproducible. That was wrong and is reversed.
  The depth is in the shared layer, not in the conversion physics: phases 1 to
  3 built an electrical network, a loss waterfall and a hazard bridge, and only
  the single-diode model knew it was PV. `plant.tech` is the correction.

### Added

- **Phase 8, the Panel.** Two `plat.Panel` explorers, living in the site repo
  where the suite's panels live. The coordination explorer runs an
  interconnection protection study; the energy explorer re-runs 8,760 hours in
  the browser and reports **twelve loss terms by cause**, which is the only way
  transformer no-load loss is visible at all — a derate is a percentage, and at
  night the quantity it would multiply is zero.

  The roadmap asked for the browser model to be validated against the Python,
  one-sided and stated. It is both: never high, 0.03% low across five designs
  and twelve terms, with transformer no-load exact. It was not one-sided to
  begin with — the first version came out 0.23% **high**, and the fix was three
  accounting bugs the panel's own closure residual found: night tare counted as
  a loss but never drawn from the interconnection point (111 MWh), DC below the
  inverter's starting power never accounted because the tare branch
  short-circuited it (1.6 MWh), and night-time import clamped at zero so the
  plant paid its no-load loss from nowhere (45 kWh).

- **`plant.dss`: phase 4.** Export a plant to an OpenDSS circuit and solve it
  unbalanced, via `dss-python`. The justification is one number: the residual
  current the package's own balanced sweep reports as zero *by construction* is
  31.9 A on the reference plant with one phase carrying a 600 kW lateral, and
  64.1 A at 1.2 MW. Three QSTS modes decided at the call site, with the
  full-year one gated behind `confirm_full_year` and the representative one
  requiring weights. `validate_against_hand_calculation` is the gate the
  roadmap demanded and agrees to 4.3e-7, where the residual is exactly the
  `sourcebus` gap — so there is no unit error left in the exporter.

- `benchmarks/opendss.py` and `docs/opendss.md`.

- **`plant.risk`: phase 7.** `downtime` resolves outage duration from the SKU
  lead-time bands rather than from a repair estimate — a 100 MVA step-up
  transformer is $1.9M with a 78-162 week lead time, so losing one is $12.8M of
  lost revenue against $1.9M of equipment. `aggregate` turns the hazard layer's
  frequency/severity records into a distribution of annual loss with
  rank-defined tail measures, Euler-style tail contributions, and a
  `to_rsk_portfolio` data contract carrying its own cross-check and the sample
  count behind it.

- `benchmarks/downtime.py` and `docs/downtime-and-risk.md`. The spare question
  resolves against expected value and for tail risk, and the module says both.

- **`plant.econ`: phase 6.** `finance` (discounting that refuses a nominal/real
  mix, LCOE whose denominator is discounted and which is verified by pricing a
  plant at its own LCOE and asserting NPV zero, MACRS with the §50(c)(3) basis
  reduction and no way to skip it, the ITC/PTC crossover and how it moves with
  the discount rate, a tax equity sketch that returns its own caveat as a
  dictionary key); `markets` (four structures, six capacity markets with their
  own units kept on the record, and capacity accreditation curves — the largest
  error available in renewable revenue modelling is multiplying nameplate by a
  capacity price, worth 5.7× at 30% solar penetration); `dispatch` (captured
  price, cannibalization curves, and storage arbitrage as a linear program
  labelled an upper bound, with the round-trip spread hurdle exposed separately
  because the LP's answer does not explain itself).

- `benchmarks/market_structure.py` and `docs/economics.md`. The same plant is
  worth 1.33× more in NYISO than ERCOT for identical megawatt-hours, which is
  wider than any physical modelling term in this package.

- **`plant.interconnect.coordination`: what the plant does to protection that
  was already there.** The screens ask about the plant; nothing asked what the
  plant does to the feeder's existing protection. Infeed desensitization
  (derived by nodal analysis, with the inverter as the current source it
  physically is, and verified against an independent derivation in the tests),
  sympathetic tripping, and fuse saving. Reported in seconds rather than as a
  current ratio, because the same fractional reduction in relay current costs
  five times as much time near pickup as high on the curve. A 1 MW plant that
  passes all eight screens — fault contribution at 8% of that screen's
  threshold — still defeats a fuse-saving scheme at a 700 A lateral fault.

- `benchmarks/protection_coordination.py` and
  `docs/protection-coordination.md`.

- **`plant.sku.benchmarks`: technology-level cost bands.** 26 technologies —
  photovoltaic in four arrangements, wind in three, eight storage chemistries
  and shapes, two CSP configurations, electrolyzers, fuel cells and hydrogen
  turbines in peaking and baseload duty — with overnight capital, fixed O&M
  and, for storage, a split between $/kW and $/kWh. Sourced to the NREL ATB,
  the NREL cost benchmarks, PNNL's storage assessment and Lazard. Every band
  excludes interconnection, which is modelled bottom-up from parts, and
  `total_plant_capex` is the one place the two are added.

- **`plant.sku.libraries`: five more SAM libraries.** 296 wind turbines with
  measured power curves, 437 SRCC-certified solar thermal collectors, and the
  physical trough collectors and receivers — bringing the catalogue to 24,796
  parts across 19 classes. `SAM_LIBRARIES` documents all fourteen libraries
  SAM ships, with a row count and the reason for each one not read, verified
  against SAM's repository rather than recalled.

- `benchmarks/duration_crossover.py`: where each storage technology wins, as a
  region rather than a number.

- `docs/cost-data.md`: what price data exists for power plant equipment, what
  does not, and the two-tier structure that follows.

- `plant.resource`: the resource chain, and the larger half of phase 3. Solar
  position by Michalsky, clear sky by Ineichen, decomposition by Erbs and
  DISC, transposition by isotropic, Hay-Davies and Perez, and single-axis
  tracking with backtracking, cross-axis tilt and a travel limit. Every model
  cross-checked against pvlib; air mass, clear sky and tracker rotation agree
  to round-off, transposition to 0.03% of annual energy, and solar position to
  0.012 degrees, which is the published accuracy of the method.
- `plant.resource.site.plane_of_array`, which takes whatever irradiance is
  measured, models only the rest, and records the provenance of each component
  on the result - the decomposition being the largest term in the error budget
  at 10-20% scatter on an hourly value.
- `plant.interconnect`: fault contribution dispatched on whether the resource
  is inverter-based or synchronous (a factor of 3.8 at the same rating, and it
  refuses to guess for a technology declaring neither); eight screens, each
  reporting its margin and its consequence rather than a verdict, with the
  numbering deliberately absent because jurisdictions differ; and the
  equipment each of the three interconnection paths implies, with what
  required each item recorded on it and lead time rolled up separately from
  cost.
- `benchmarks/interconnection.py` and `docs/interconnection.md`: the same
  50 MW plant priced through direct, distribution and transmission connection,
  and as both an inverter-based and a synchronous resource.
- The SKU database, substantially deepened - the stated differentiator, and
  previously only modules, inverters and two representative tables. Now also
  breakers (interrupting rating and momentary withstand separately), reclosers
  (operation sequence and first dead time), fuses (as the two curves they
  actually have), relays (by ANSI element complement and curve library),
  instrument transformers (saturation factor, which splits metering from
  protection), trackers (rotation limit, GCR range, stow wind, slope
  tolerance), rotating machinery (efficiency curve, inertia constant and
  sub-transient reactance) and electrochemical stacks (specific energy,
  degradation per hour, turndown and ramp).
- `plant.sku.protection`: IEEE C37.112 and IEC 60255-151 inverse-time curves
  with their published constants, a two-curve fuse model, definite-time
  elements for IEEE 1547 settings, and coordination reported as a margin at
  every current with the band where it fails.
- `plant.sku.records.Cost`: dated, sourced, scoped prices with lead times, and
  an `escalate()` that refuses to move across years without being handed the
  index to use.
- `plant.tech`: the technology layer. Every technology is a generator, a store
  or a fuel converter, and the interesting plants are more than one at once.
  Implemented: lithium batteries in four chemistries as an adapter onto `pack`
  and `arb`, iron-air, pumped hydro, diabatic and adiabatic compressed air,
  liquid air, flywheel, gravity and two-tank thermal storage - each with the
  state-dependent physics that distinguishes it rather than a shared
  efficiency number.
- `Store.linearize()`, which produces the constant-efficiency triple
  `arb.dispatch` needs and reports the spread it is hiding, across both state
  of charge and load.
- `benchmarks/storage_comparison.py` and `docs/storage-comparison.md`: every
  technology measured on the same terms.

- `plant.sku`: the equipment database. Frozen, typed records for modules,
  inverters, transformers and conductor, each carrying `Provenance` - source,
  version, listing date, export stamp, digest, and whether the numbers are a
  quote or a representative value for the class.
- `plant.sku.cec`: ingestion of the CEC module and inverter lists as NREL SAM
  redistributes them, fetched through a date-keyed cache and parsed with full
  rejection accounting. Every row that does not parse is counted with a
  reason.
- `plant.sku.passive`: representative transformer and conductor tables for the
  part classes with no public list, assembled from the DOE efficiency rule,
  IEEE C57 and the NEC. `X/R` is derived from `%Z` and load loss rather than
  stored, so a record cannot contradict itself.
- `plant.sku.resolve`: a constraint-and-objective resolver from a design
  intent to an actual part, with deterministic tie-breaking and a `NoMatch`
  that reports how many records each constraint admits alone and cumulatively.
- `plant.convert`: the CEC single-diode model solved exactly through Lambert W
  with an overflow-safe log-domain branch, Sandia and Faiman cell temperature,
  the physical and ASHRAE incidence angle modifiers, and the Sandia inverter
  model with its MPPT window enforced rather than assumed.
- `benchmarks/pvlib_crosscheck.py` and `docs/pvlib-crosscheck.md`: the whole
  conversion stack compared against `pvlib` over the entire CEC library, with
  the differences published rather than summarized. Gated by
  `tests/test_pvlib.py`.
- `plant.electrical`: the plant electrical network, phase 2. Topology from
  string to point of interconnection; string sizing that derives the
  dimensions rather than checking guessed ones, and reports a margin on every
  check; the array solved as a single circuit so that wiring resistance moves
  the maximum power point instead of being subtracted from it; a
  backward-forward power flow on the radial collection system with voltage
  rise rather than drop; and a loss waterfall that telescopes to the gap
  between ideal DC and net at the POI exactly.
- `benchmarks/collection_loss.py`, `benchmarks/synthetic_year.py` and
  `docs/collection-loss.md`: the phase 2 validation gate on a clear-sky year,
  with a sensitivity sweep over the free parameters rather than a single
  tuned number.
- `plant.hazard`: the `hzrd` bridge, phase 3 apart from the resource forcing.
  The peril table with each index column transcribed from `hzrd`'s schemas and
  a test that checks for drift; an exposure map carrying a
  performance-or-survival channel and a reason on every row; a daily forcing
  contract that rejects gaps in its date axis; the performance channel —
  Kimber soiling, Marion-style snow cover, tracker stow, inverter ambient
  derate, buried-conductor temperature; and a fragility layer that refuses to
  produce a probability until its median has been calibrated against a
  traceable observed failure rate.
- `benchmarks/hazard_channel.py` and `docs/hazard-channel.md`: what the hazard
  channel is worth against the collection system it dwarfs.
- `docs/ROADMAP.md`: phases 3 through 8, and an explicit list of what is
  deferred inside the completed phases.

### Fixed

- **And the same defect on the DC side.** A string reaches 1,437 V
  open-circuit on a cold morning; the sizing model checked that against the
  inverter's 1,500 V maximum and never against the conductor, which was the
  same 600 V building wire. Eight 2 kV PV Wire records are added and
  `check_block` gains `Voc cold vs string cable rating` and
  `Voc cold vs combiner cable rating`. Unlike the MV case this changed a design
  output: PV Wire is rated on the 90 C ampacity column, so the combiner run
  needs 12 parallel sets rather than 13 — $63,720 of 750 kcmil aluminium not
  bought, against 0.03 points of extra DC wiring loss.

  Both cases share a shape: a conductor is asked for exactly one number by each
  model that touches it, and resistance and ampacity are both well defined on
  entirely the wrong cable. Only a check on the property neither model consults
  can catch it.

- **The reference plant ran a 600 V cable on a 34.5 kV feeder.** The conductor
  table had no medium-voltage records at all, and nothing noticed, because the
  loss model only ever asks a conductor for resistance and the sizing model
  only ever asks it for ampacity — both perfectly well defined on the wrong
  cable. Six 35 kV class records are added, quoted at 90 C with IEEE 835
  direct-burial ampacities, and `Feeder.__post_init__` now refuses a conductor
  rated below its circuit voltage. The check failed 48 tests on the first run,
  which is what it was for.

  The energy consequence was small — collection loss moves 1.21% to 1.20% —
  because the MV record's 90 C resistance is *lower* than the LV record's at
  75 C. The reported *loading* was not small: at 445 A against 625 A, a
  segment carrying 440 A reads 0.99 pu against the NEC table and 0.70 pu
  against IEEE 835. One of those is an overload alarm and the other is a
  comfortably loaded cable.

- `test_resistance_falls_with_area_and_reactance_barely_moves` sorted every
  aluminium conductor by area and asserted monotonic resistance, which held
  only while the table carried one voltage class. MV records are quoted at
  90 C, so interleaving them breaks monotonicity for a reason that has nothing
  to do with area. Now grouped by class.

- **The tail measure was defined by threshold and collapsed.** `TVaR` as "the
  average of losses at or above `VaR`" degenerates when the quantile lands in a
  point mass, and for a plant portfolio it always does: 96% of simulated years
  have no loss, so a 1-in-10 `VaR` of zero selects every year and the tail
  measure becomes the average annual loss. Now defined by rank. Surfaced in a
  clustering sweep where the 1-in-100 TVaR came back at 2% of its independent
  value instead of above it.

- **The Poisson severity scatter read past the end of its array.**
  `np.add.reduceat` over cumulative count edges indexes past the samples
  whenever the final simulated years draw zero events, which at a 0.4%/yr
  frequency is almost always. Replaced with `np.bincount` over repeated year
  indices.

- `to_rsk_portfolio` simulated its own cross-check at 20,000 years, where the
  1-in-100 TVaR came out 9% above the 200,000-year value — more than the
  difference the check exists to detect.

- **The arbitrage LP sold its opening inventory.** With no terminal
  state-of-charge condition the optimizer discharges the opening charge and
  books it as revenue it never paid for — $742 on a 10 MW / 40 MWh unit against
  a *flat* price series, where arbitrage must earn exactly nothing. Dispatch is
  now cycle-neutral by default and a test asserts the flat case earns zero.

- **The arbitrage LP was formulated as a dense triangular matrix** and was
  killed by the kernel on a one-year run: 17,520 by 17,520 is 2.5 GB. State of
  charge is now an explicit variable with a banded equality constraint, four
  non-zeros per row, and a year solves in 0.2 s. The formulations are
  mathematically identical.

- **`screen_fuse_saving` blamed the plant for a pre-existing condition.** Every
  fuse-saving scheme has a crossover current above which the fuse is faster
  than any recloser fast curve; at a feeder-end fault the shipped 100 K fuse
  melts in 4 ms and no fast curve beats it, plant or no plant. The function now
  evaluates the baseline and returns a note saying which case it is. Found by
  running the benchmark and reading a failure that was an artefact of the
  input rather than a finding.

- The first `infeed_effect` compared the relay's operating time against the
  time it would take at the *total* fault current, which is not a quantity any
  relay experiences, and carried a `without_plant_ka` field holding the total.
  Replaced by the current divider, derived rather than assumed.

- **`WindTurbineSKU.cut_in_ms` was fooled by measurement noise.** Defined as
  the lowest speed with non-zero power, it credited the Evance R-9000 — a
  5.5 m rotor — with a 0.59 m/s cut-in, because the library publishes 9 W at
  0.59 m/s and 5 W at 1.0 before returning to zero until a real start at 3.0.
  Now the start of the run that reaches rated without returning to zero.
  Deliberately *not* a threshold on a fraction of rated: Enercon publishes
  2 kW at 2 m/s for the 2.3 MW E70, which is 0.09% of rated and a published
  specification, and a 1%-of-rated rule would have overridden the manufacturer
  on 43 of 287 turbines.

- **The vanadium flow battery note contradicted the table it was attached
  to.** It repeated the received wisdom that flow crosses lithium past 8–10
  hours; the bands in the same module show flow's energy cost above lithium's
  at every duration, because lithium fell below vanadium after the thesis was
  formed. The note now says so and a test keeps the two agreeing.

- `SolarCollectorSKU.stagnation_delta_t_k` claimed a flat plate stagnates
  60–80 K above ambient. That is its *operating* difference; stagnation is
  150–200 K. Caught by ingesting the SRCC library and reading the numbers off
  it.

- `CostBand` accepted half a lead-time band, which reads as a point estimate
  to anything checking one end.

- A duplicated `## Phases` heading in the roadmap.

- The Sandia inverter model thresholded its night-tare condition on the
  voltage-corrected starting power `B` rather than on `Pso`. `B` goes negative
  inside the MPPT window for 8 of the 2,343 CEC inverters, which made the
  model report AC power from zero DC input for those units. Found by the
  `pvlib` cross-check.

### Notes on the resource chain

- Tracker rotation agrees with pvlib to floating-point round-off across 48
  configurations - four ground coverage ratios, backtracking on and off, both
  directions of cross-axis tilt - which is the comparison that found a
  backtracking sign error visible only on cross-tilted ground.
- The Perez transposition coefficient table is 48 numbers that cannot be
  validated by reading them; the 0.03% agreement on annual plane-of-array
  energy is what verifies it.
- The Ineichen enhancement term is a published disagreement rather than an
  error: this package applies it by default, following the paper, pvlib makes
  it opt-in, and it is worth 3.2% of annual clear-sky GHI.
- Turning backtracking off raises reported irradiance by about 5% and lowers
  real energy, because the shading it avoids is not modelled in the irradiance
  chain. Flagged on the geometry rather than left to be discovered.

### Notes on the interconnection build

- A 50 MW synchronous machine contributes 3.80 kA against an inverter-based
  plant's 1.00 kA at the same 34.5 kV point - a factor of 3.8 on identical
  megawatts.
- The peak asymmetry factor computed from the point's X/R approaches 2.6 at a
  transmission X/R, which is exactly the ratio the shipped breaker records use
  between close-and-latch and interrupting. The two halves of the model agree
  without having been made to.
- Transmission interconnection costs about forty times what a direct site
  connection does for the same plant, and the gap is the switchyard and the
  redundant protection rather than the breaker.
- Three build errors the tests caught: a ranking objective passed where a
  constraint was expected resolved to no part and priced the step-up at zero;
  the step-up was then sized against its ONAN rather than its forced-cooling
  rating, rejecting the unit the industry would use; and the utility screens
  leaked into the direct-site path, which is not subject to them.

### Notes on the technology layer

- The dimension that matters is not the same for every technology. Pumped
  hydro's round-trip efficiency moves 0.003 across its state of charge and
  0.145 across its load; a compressed-air cavern's moves 0.077 across state of
  charge. The first version of the storage docstring asserted the opposite for
  pumped hydro and `benchmarks/storage_comparison.py` corrected it.
- Standing loss ranks storage more usefully than round-trip efficiency does. A
  flywheel at 0.81 round trip loses 18% of its energy a day and gives back less
  than an iron-air cell at half the efficiency over a four-hour hold.
- `gravity` is the control case, flat in both spread dimensions and exactly
  zero standing loss, so the method can be seen not to be measuring itself.

### Notes on the phase 3 bridge

- At Kimber's mid-range soiling rate, soiling costs 5.14% of ideal DC energy
  against the collection system's 1.21% - a factor of 4.2. Across Kimber's
  published range it moves from 0.74% to 6.88%.
- The inverter ambient derate costs nothing at a desert site, and not because
  it is small: of 681 hours above 40 C, zero were hours the plant was
  clipping, because the temperature peak lags solar noon by three hours.
- `hzrd`'s `snow_shedding` family publishes a `shedding_probability` in a
  forecast window, not a hazard index. The first version of the peril table
  said otherwise and the schema check caught it.
- `hzrd`'s hazard kernels are pure numpy but reach a `pyspark`-importing
  foundation layer, so the bridge is a data contract rather than an import.

### Notes on the phase 2 validation

- The collection subtotal from the inverter AC terminals to the POI is 1.21%
  of ideal DC energy, below the 2-4% range the gate names; including DC
  wiring and site auxiliary load it is 2.41%, inside it. The gate turns on a
  scope the published range does not state.
- The subtotal is dominated by transformer loss (1.00%) rather than the MV
  circuit (0.12%), and that ordering holds across every layout swept.
- Over the top 1% of generating intervals the subtotal is 0.95% - *lower*
  than the energy-weighted figure, because core loss is constant.

### Notes on the source data

Recorded here because they are facts about the CEC lists rather than about
this package, and because a later reader will otherwise assume the handling
was arbitrary:

- The module list stamps all 21,677 rows with one `Date` and one `Version`,
  so it dates the export and not the parts. Detected at ingestion; those
  records are `UNDATED`.
- 1,017 of 2,343 inverter rows carry no parseable date (`NaN`, or a space).
- 36 module names appear twice with different single-diode fits. The first in
  file order is kept and the second is rejected with the parameters that
  differ.
- The CEC parameter set does not always reproduce its own `STC` column: 179 of
  21,640 modules are out by more than 2% and 37 by more than 5%. `pvlib`
  reproduces the same discrepancy, so it is the fit and not the
  implementation.

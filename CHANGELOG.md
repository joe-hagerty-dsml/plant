# Changelog

All notable changes to `plant` are recorded here, following
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Changed

- **Scope.** The package was fixed at utility-scale PV plus storage, on the
  argument that breadth was not reproducible. That was wrong and is reversed.
  The depth is in the shared layer, not in the conversion physics: phases 1 to
  3 built an electrical network, a loss waterfall and a hazard bridge, and only
  the single-diode model knew it was PV. `plant.tech` is the correction.

### Added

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

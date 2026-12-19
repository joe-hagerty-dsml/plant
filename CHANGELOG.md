# Changelog

All notable changes to `plant` are recorded here, following
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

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
- `docs/ROADMAP.md`: phases 2 through 8, and an explicit list of what is
  deferred inside the completed phases.

### Fixed

- The Sandia inverter model thresholded its night-tare condition on the
  voltage-corrected starting power `B` rather than on `Pso`. `B` goes negative
  inside the MPPT window for 8 of the 2,343 CEC inverters, which made the
  model report AC power from zero DC input for those units. Found by the
  `pvlib` cross-check.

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

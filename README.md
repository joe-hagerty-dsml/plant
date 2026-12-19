# plant

Utility-scale PV plant modelling from parts: the equipment, the electrical
network between the module and the point of interconnection, the
interconnection screens, and the risk attached to all of it.

**The claim is not "a better SAM".** It is the interconnection and equipment
detail SAM omits, priced. SAM is roughly two decades of NREL work on a C++
compute core and its breadth is not reproducible; what is reproducible is
depth in the places SAM is thin, which are the plant electrical network, the
parts that network is made of, and what the interconnecting utility is going
to say about it.

Scope is fixed and narrow on purpose: utility-scale PV plus storage, one host
feeder, one point of interconnection. See [`docs/ROADMAP.md`](docs/ROADMAP.md).

## Status

Phases 0, 1 and 2 of nine are built, and phase 3 is built apart from the
resource forcing. The rest is named, scoped and not written.

| | |
|---|---|
| `plant.sku` | **built** — CEC ingestion with provenance and staleness, representative transformer and conductor tables, a resolver that reports margins |
| `plant.convert` | **built** — CEC single-diode model, Sandia and Faiman cell temperature, incidence angle modifier, Sandia inverter model with the MPPT window enforced |
| `plant.electrical` | **built** — topology, string sizing with margins, the array solved as one circuit, backward-forward power flow on the collection system, and a loss waterfall that closes exactly |
| `plant.hazard` | **built** — the `hzrd` contract, the exposure map with its performance/survival channel, soiling, snow, stow and ambient derates, and a fragility layer that refuses to answer uncalibrated |
| `plant.resource` | resource forcing — not written, the remaining half of phase 3 |
| `plant.dss` | OpenDSS export and QSTS — not written |
| `plant.interconnect` | IEEE 1547, FERC fast-track, Rule 21, SCR — not written |
| `plant.econ`, `plant.risk` | capital stack, IRA adders, DSCR sizing, `rsk` coupling — not written |

The unwritten modules exist as importable docstrings stating what belongs in
them. That is a statement of intent, not of progress.

## Install

```bash
pip install -e ".[dev,check]"
```

`numpy` and `scipy` are the only runtime dependencies. `check` adds `pvlib`,
which is what the conversion stack is validated *against* and is deliberately
not a dependency — a check that shares code with the thing it checks is not a
check. The suite couplings (`hzrd`, `mkt`, `arb`, `nodal`) are extras.

## What it does today

```python
from datetime import date
from plant.sku import SKUClass, Near, Max, Between, default_catalog
from plant.sku.cec import load_modules, load_inverters
from plant.convert import single_diode, thermal, inverter

asof = date(2026, 12, 19)

catalog = default_catalog()                      # transformers and conductor
catalog.add(load_modules(on=asof).records)       # fetched and cached
catalog.add(load_inverters(on=asof).records)

module = catalog.resolve(
    SKUClass.MODULE, bifacial=True, stc_w=Between(550, 650),
    prefer=Max("efficiency_stc"),
)
unit = catalog.resolve(
    SKUClass.INVERTER, paco_w=Between(1e6, 2e6), prefer=Max("paco_w"),
)
xfmr = catalog.resolve(
    SKUClass.TRANSFORMER, primary_kv=34.5, prefer=Near("kva", 2500),
)

cell = thermal.sapm_cell(poa_global=950.0, temp_air=34.0, wind_speed=1.4)
point = single_diode.solve(module, effective_irradiance=935.0, temp_cell=cell)

# 2.05 kW of core loss runs 8,760 h/yr whether the plant generates or not.
xfmr.no_load_mwh_per_year()     # 17.96 MWh, per pad-mount, per year
xfmr.x_over_r                   # 9.34, derived from %Z and load loss
```

And then a plant made of those parts, run for a year:

```python
from plant.electrical import Weather, check_block, reference_plant, simulate

design = reference_plant(                  # string and conductor counts
    module=module, inverter=unit,          # are derived, not chosen
    pad_transformer=xfmr, gsu=..., mv_conductor=..., poi_limit_mw=100.0,
)
print(check_block(design.blocks[0]).report())    # sizing, with margins
result = simulate(design, Weather(poa, temp_air, wind_speed, aoi_deg=aoi))
print(result.waterfall.table())                  # losses by cause
```

```
| step                                        |     MWh | % of ideal DC |
| ideal DC at the module maximum power points | 287,621 |       100.00% |
| DC wiring I2R                               |  −1,259 |        −0.44% |
| inverter DC current limit                   |  −3,468 |        −1.21% |
| inverter conversion                         |  −7,589 |        −2.64% |
| inverter AC clipping                        |  −5,469 |        −1.90% |
| LV cable I2R                                |    −275 |        −0.10% |
| pad-mount core loss                         |    −841 |        −0.29% |
| pad-mount winding loss                      |  −1,055 |        −0.37% |
| MV collection I2R                           |    −346 |        −0.12% |
| GSU core loss                               |    −420 |        −0.15% |
| GSU winding loss                            |    −552 |        −0.19% |
| site auxiliary load *                       |  −2,190 |        −0.76% |
| net at the POI                              | 264,141 |        91.84% |
```

(abridged; the full table and the run that produced it are in
[`docs/collection-loss.md`](docs/collection-loss.md).)

Three design decisions run through all of it.

**Losses come from parts, not percentages.** `TransformerSKU` carries no-load
and load loss separately, because the first runs 8,760 hours a year and the
second scales with the square of loading — so for a PV plant, which spends
most of its generating hours well below rating, the constant term is the
larger of the two over most of the year. A flat "transformer efficiency 99%"
derate cannot say that, and cannot locate the roughly 359 MWh/yr that twenty
2500 kVA pad-mounts burn on a 100 MW plant before a single electron leaves
the array.

**Failure reports margins.** A lookup that matches nothing says how many parts
each constraint admits on its own and how many survive the constraints in
order:

```
no transformer matches, out of 8 in the catalog:
  primary_kv == 12.47: 0 of 8 alone, 0 cumulative
  kva in [2400, 2600]: 1 of 8 alone, 0 cumulative
  first constraint to empty the set: primary_kv == 12.47
```

"Nineteen parts match the voltage and none match the rating" is a different
problem from "no part matches the voltage", and a bare `KeyError`
distinguishes neither. String sizing reports the same way — every check with
its margin and the binding one named — and so will the interconnection screens
in phase 5, because "fails screen 2 by 3%" is a different project from "fails
by 60%".

**The waterfall closes, exactly.** Every loss category is the difference
between two adjacent points on one chain, so they telescope: ideal DC minus
the categories equals net at the POI to float precision, and `check()` runs
before any result is returned. That identity is what makes the list worth
reading — if it did not close, any one category could be wrong by the size of
the gap and nobody could say which. It also lets the plant export *negative*
power at 3 a.m., which a model built on multiplicative derates structurally
cannot say, because transformer core loss and inverter night tare run through
the dark hours.

## Validation

Everything downstream is built on the conversion physics, so it is validated
before anything is built on it. `benchmarks/pvlib_crosscheck.py` compares
every model against `pvlib` over the whole CEC library — 21,640 modules at 7
irradiances × 6 cell temperatures, and 2,343 inverters swept in power and
voltage — and writes [`docs/pvlib-crosscheck.md`](docs/pvlib-crosscheck.md).
`tests/test_pvlib.py` gates the published tolerances so a number in the
documentation cannot quietly stop being true.

The agreement is round-off: cell temperature and the ASHRAE modifier are
bit-identical, the physical IAM differs at 6e-16, the inverter model at zero
over 128,865 points, and the single-diode curve points at 6e-8 relative —
that last one being the maximum-power search tolerance rather than the
physics, since both implementations solve the diode equation exactly through
Lambert W and then search for the voltage that maximizes power.

The tests do not lean on that comparison, though. The strongest check needs no
reference implementation at all: a solved point must satisfy the equation it
was solved from, which `tests/test_single_diode.py` asserts directly to a part
in 10⁹ of the current flowing.

### What the cross-check found

A bug, which is the point of running one. The Sandia model's starting power
`B = Pso(1 + C2·Vr)` goes **negative** inside the MPPT window for 8 of the
2,343 CEC inverters — the Yaskawa Solectria XGI 1500 sits at `B = −36.7 W` at
the bottom of its 860 V window. Thresholding the night-tare condition on `B`
means zero DC power fails the test, the polynomial is evaluated instead, and
the model reports 36 W of AC power from no DC input at all. The threshold
belongs on the uncorrected `Pso`, which is what SAND2007-5036 specifies.
Fixed, and `tests/test_convert.py` now checks the whole MPPT window rather
than the fitting voltage, because the fitting voltage is exactly where the
problem does not appear.

### What the CEC data turned out to be

The SKU layer was specified as "ingestion pipelines, not a one-time scrape,
because the data decays". Three things the ingestion found, all of which
would have been invisible to a table copied in once:

**The module list does not date its parts.** All 21,677 rows carry the same
`Date` (`6/23/2026`) and the same `Version` (`2026.7.3`), so that column dates
the export and not the products. A staleness policy applied to it would report
every module in the list as current. The ingestion detects the condition —
same date on every row means a file stamp, differing dates mean part listings
— and the records come back `UNDATED` rather than flatteringly fresh. If the
CEC starts publishing per-part dates, the same code picks them up.

**43% of the inverter list is undated too.** 1,016 of 2,343 rows carry the
literal string `NaN` in `CEC_Date` and one more carries a single space. The
dated remainder spans 2018 to 2025: as of 2026-12-19, 515 are fresh, 530
aging and 281 stale.

**36 module names appear twice, with different parameter fits.** Same
nameplate, two separate single-diode fits — `a_ref` 1.536 against 1.491 for
one of the Hanwha Qcells rows, and eight other parameters along with it.
`Name` is the only identifier the list has, so both cannot be kept; the first
in file order wins and the second is rejected with the parameters that
differ. Plus one row (`Heliene 60M305`) with a blank cell count, which is
unusable. 37 rejections out of 21,677, each with a reason, counted and
reported — because a `try: except: continue` turns a change in the source's
formatting into a quietly smaller catalog.

**And the fit does not always reproduce its own nameplate.** Comparing `p_mp`
at STC against the list's own `STC` column over 21,640 modules: median
residual +0.04%, 95th percentile 0.71% — but 179 modules are out by more than
2% and 37 by more than 5%, the worst by 24%. On those rows the nameplate is
internally consistent (`V_mp × I_mp` equals `STC` to a tenth of a watt) and
the parameter set is what fails, so a design that resolves to one of them will
understate its own output by a fifth. `pvlib` reproduces the same discrepancy
to round-off, so this is the CEC's fit and not an implementation error. It is
also the floor on how well any model built from these parameters can agree
with the part it was handed, which makes any validation claiming tighter
agreement than that suspect.

### What the hazard channel is worth

Phase 3 wires `hzrd`'s daily weather record into the energy model as
per-interval derates — soiling, snow cover, tracker stow, inverter ambient —
each reported as its own line in the waterfall.
`benchmarks/hazard_channel.py` runs the reference plant with it on; the result
reorders the loss stack.

At Kimber's mid-range soiling rate of 0.15%/day, **soiling costs 5.14% of
ideal DC energy against the 1.21% the entire collection system loses** — a
factor of 4.2. Across Kimber's published range the figure moves from 0.74% to
6.88%, which is the honest framing: the rate is the answer, and no amount of
careful electrical modelling closes a gap of that size. What a model adds over
a typed-in monthly percentage is the *timing* — the loss peaks just before the
monsoon breaks and resets in an afternoon — which is what couples to a price
series and decides a merchant plant's capture rate.

A second result from the same run was not anticipated. **The inverter ambient
derate costs nothing at this site, and not because it is small.** Of the 681
hours above 40 °C, zero were hours the plant was clipping: the diurnal
temperature peak lags solar noon by three hours, so by the time the ceiling
comes down the output has already left it. An ambient derate lowers the
*rating*, not the power, so it can only cost energy in hours that were already
clipping — and at this site those sets do not intersect.

The fragility half of the bridge is written around a mistake the roadmap
records: a lognormal with a default median of 0.6 against a normalized hazard
index once produced \$64 bn of required capital with no spread in it. So a
`Fragility` has no median until `calibrate()` has solved one against an
observed failure rate, it will not calibrate without a traceable source for
that rate, and none of the shipped priors carries a median — shipping one
would ship the mistake.

### The phase 2 gate, and what it actually measured

`docs/ROADMAP.md` set the test for the electrical network before it was
written: total modelled collection loss must land in the 2–4% range the
literature reports, and if it does not, the network is wrong rather than the
benchmark. `benchmarks/collection_loss.py` runs it on a clear-sky year over
the reference design, with a sensitivity sweep across span length, conductor
size, inverters per transformer, DC/AC ratio and power factor — because the
conductor lengths are free parameters and tuning them until the answer lands
in the range would validate nothing.

It did not come out as written, and the document says so at length:

- From the inverter AC terminals to the POI: **1.21%** of ideal DC energy,
  below the range.
- Including DC wiring and site auxiliary load, which several published loss
  stacks fold into the same line: **2.41%**, inside it.

So the gate turns on a definition the published range never states. Two
things the run found that were not anticipated:

**The subtotal is the transformers, not the cable.** 1.00% against the MV
circuit's 0.12%, and that ordering survives every layout in the sweep,
including one with 2.5 km spans. The intuition that a collection system is
mostly cable loss is wrong for a modern plant with DOE-compliant
transformers.

**It behaves like a constant, not like an `I²R` allowance.** Over the top 1%
of generating intervals the same subtotal is **0.95%** — *lower* than the
energy-weighted figure, not higher. Core loss is a fixed number of watts, so
its share is largest when output is smallest. A rule-of-thumb derate quoted
at the design point and applied to annual energy has its sign of error
backwards for this plant.

## Conventions

Shared with the rest of the suite:

- **Every number in the documentation is reproducible** by a script in the
  repository. None are transcribed.
- **Caveats sit next to the result they qualify.** Where a method stops
  working, the documentation says so.
- **Tests assert properties** — signs, conservations, limits, identities —
  rather than numbers captured from a previous run. 261 of them, doctests
  included — the examples in the docstrings are executed, not trusted.

Specific to this package:

- **Representative is a flag, not a disclaimer in prose.** There is no public
  list for a 2500 kVA pad-mount and manufacturer datasheets are generally not
  redistributable, so `plant.sku.passive` ships values assembled from the
  governing standards with
  `Provenance.representative = True`. A report must be able to say that a
  number is a plausible value for the class rather than a quote, and every
  field is a constructor argument so a real factory acceptance test displaces
  it in one line.
- **Dates are arguments, never clock reads.** `staleness(asof)` is required
  rather than defaulted, because a study that gives a different answer
  depending on the day it was run is not reproducible.
- **Ties break on the key.** Two parts equally close to 2500 kVA resolve to
  the same one on every run and on every machine.

## Overlap worth naming

`pack.equipment` already implements the Sandia inverter model and a loader for
the CEC inverter CSV, including the CEC weighted efficiency that this package
does not have. The duplication is real. The reasons `plant` has its own are
that it needs module ingestion as well, which `pack` has none of; that it
needs per-row provenance, staleness and duplicate detection, which `pack`'s
loader does not carry; and that it enforces the MPPT window, which `pack` does
not. Consolidating the inverter half into one place is a live option and is
noted rather than quietly left as two implementations of one model.

## Layout

```
src/plant/
  sku/          records, CEC ingestion, standards tables, the resolver
  convert/      single-diode, thermal, IAM, inverter
  electrical/   topology, sizing, DC circuit, power flow, waterfall, simulate
  hazard/       perils, exposure map, forcing contract, performance, fragility
  resource/     not written - the rest of phase 3
  dss/          not written - phase 4
  interconnect/ not written - phase 5
  econ/         not written - phase 6
  risk/         not written - phase 7
benchmarks/     pvlib cross-check, collection-loss gate, hazard channel, clear-sky year
docs/           ROADMAP.md, pvlib-crosscheck.md, collection-loss.md, hazard-channel.md
tests/
```

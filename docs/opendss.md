# What the balanced solver reports as exactly zero

Phase 4. This package solves its collection system with a backward-forward
sweep on a radial tree — fast, correct for a balanced three-phase collection
system, and **unable to see phases at all**.

So one quantity it reports is zero by construction rather than by measurement:
the **residual current**, the vector sum of the three phases, which flows in
the neutral or the earth.

On the reference plant, with one phase of one feeder carrying a lateral:

| case | a | b | c | residual | imbalance |
|---|---:|---:|---:|---:|---:|
| balanced | 125.65 | 125.65 | 125.65 | **0.00** | 0.0% |
| one phase carrying 600 kW | 96.87 | 125.83 | 125.80 | **31.94** | 24.9% |
| the same at 1.2 MW | 70.86 | 126.02 | 125.96 | **64.14** | 51.3% |

Amperes in the earth, on a plant the balanced solver calls perfectly
symmetric. That number sets a ground-fault relay's pickup and decides whether a
50N element nuisance-trips. No amount of work on the sweep produces it, which
is the whole argument for exporting to OpenDSS rather than growing a second
solver inside this package.

## And what the sweep gets right, so the scope is clear

| case | losses kW | worst bus | change |
|---|---:|---:|---:|
| all six inverters | 157.8 | 0.9962 | — |
| one inverter out | 130.4 | 0.9974 | −17.4% |
| half the plant out | 82.5 | 1.0041 | −47.7% |

Losing whole three-phase inverters is a *balanced* event and the sweep models
it correctly — losses fall as I²R on less current. Nothing there needs
OpenDSS.

---

## The gate: a circuit small enough to check by hand

The roadmap's instruction was explicit: *before trusting it on an 8,500-node
feeder, check it against a hand-calculated voltage drop on a trivial radial
one.* One source, one line, one load:

| | per unit | off by |
|---|---:|---:|
| OpenDSS | 0.994627359 | — |
| the formula on paper | 0.994661903 | 3.5×10⁻⁵ |
| **the phasor fixed point** | 0.994627787 | **4.3×10⁻⁷** |
| and `sourcebus` sits at | 0.999999568 | a gap of 4.3×10⁻⁷ |

**The phasor residual and the source gap are the same number.** That is what
makes the gate sharp: every remaining difference is the source's own
impedance, so there is no unit error left in the exporter.

That matters because the failure mode here is not a crash. It is a factor of
1,000 or a square root of three somewhere in kW-against-W, kV-against-V,
line-to-line against line-to-neutral, ohms against ohms-per-km, percent against
per-unit. An 8,500-node feeder absorbs such an error without complaining. A
two-bus circuit does not.

### Why the formula everyone remembers is seventy times worse

`ΔV ≈ I(R cos φ + X sin φ)` is off by 3.5×10⁻⁵, and **not because of the
approximation it makes** — dropping the quadrature term is worth only 5×10⁻⁶
here.

The rest is the load model. A constant-power load draws *more* current as the
voltage it caused sags, and the paper formula uses the current at nominal
voltage. Iterating `I = conj(S/V)`, `V = V_source − IZ` to convergence takes
eight iterations and closes the gap.

One step in that is easy to miss and was missed here first: **the current's
angle is referenced to the load voltage, not to the source.** Treating both as
real gives 1.1×10⁻⁵ and looks close enough to accept.

---

## The performance problem is the design problem

The roadmap said the mitigation had to be decided before the architecture
settled around it rather than after. It is decided at the call site:

| mode | what it is for | cost |
|---|---|---|
| `SNAPSHOT` | one operating point; the only mode that belongs inside an optimization loop | ~10 ms |
| `REPRESENTATIVE` | a weighted subset summing to 8,760 hours | ~10 ms × intervals |
| `FULL_YEAR` | a certification run, not an inner loop | minutes to tens of minutes |

`timeseries` **refuses** a full year without `confirm_full_year=True`, because
the difference between a thirty-second call and a forty-minute one should be a
decision rather than a discovery. And `REPRESENTATIVE` requires weights: an
unweighted representative set is a subset presented as a year.

What representative-day reduction cannot do is see **sequence**. Anything with
memory — a tap changer hunting, a battery's state of charge — is outside what
it can answer, however many days it keeps. That is stated in the result's
notes rather than left in a docstring.

---

## What is approximated, and in which direction

Carried on every export as notes, because a reader of the number is not
necessarily a reader of the module.

- **Generation is a schedule, not a `PVSystem`.** A `PVSystem` element carries
  its own efficiency and temperature model; running it would put two
  conversion models in one answer, disagreeing quietly. One model, exported.
- **Generators are rated AC, not DC.** They sit on the pad-mount's low-voltage
  winding, downstream of the inverter, so exporting DC capacity would put the
  array's DC/AC ratio into the circuit as real power the inverter cannot pass.
- **Zero-sequence impedance is taken as 3× positive-sequence.** That is the
  conventional screening assumption for cable in a duct bank and is **wrong**
  for an overhead line with an earth return, where Carson can put r₀ at four to
  six times r₁. Unbalanced fault results on overhead sections should not be
  trusted without real sequence data.
- **Line capacitance is zero.** Small on a collection system of a few
  kilometres; not small on a long feeder, and it biases voltage rise
  *downward* — the optimistic direction.
- **Every block sees the same irradiance.** Generation is split across blocks
  in proportion to rating. A cloud edge crossing a large site is exactly the
  case this misses.

## What is not here

IEEE 13 / 34 / 123 / 8500-node host feeders. The exporter produces the plant
side; attaching it to a published test feeder is the next step and needs the
feeder definitions, which `dss-python` does not bundle.

Regenerate with `python benchmarks/opendss.py`.

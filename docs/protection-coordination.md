# A plant can pass every screen and still break the feeder

## The claim

The fast-track and Rule 21 screens ask whether the plant's fault contribution
exceeds a fraction of the circuit's duty, whether penetration exceeds a
fraction of line-section load, and six other things. They are necessary and
they are not sufficient, because **they all ask about the plant and none asks
what the plant does to the protection that was already there.**

On the feeder below, a **1 MW** plant passes all eight screens — its fault
contribution is 8% of the threshold that screen allows — and still converts a
momentary outage into a permanent one.

## The mechanism: infeed desensitization

For a fault downstream of the point of interconnection, the plant and the
utility source both feed it. The utility's substation relay measures only
*its own* contribution. So the current in the faulted section goes **up**
while the current the relay sees goes **down**, and a relay whose time dial
was set years ago against a study with no plant in it operates *slower* than
that study predicted. The damage curve it was protecting has not moved.

With the source behind `Zs`, the relay at the substation, `Z1` from relay to
plant, `Z2` from plant to fault, and the plant as a current source `Ip` —
which is the right model for an inverter, since it is current-limited and
holds that limit regardless of terminal voltage — nodal analysis at the plant
bus gives

```
I_relay = I_u0 − Ip · Z2 / (Zs + Z1 + Z2)
I_fault = I_u0 + Ip · (Zs + Z1) / (Zs + Z1 + Z2)
```

The two satisfy KCL at the plant bus by construction. The reduction in relay
current grows with the **plant-to-fault** impedance, which is the standard
reach-reduction result and is the opposite of what intuition suggests: a plant
sitting right at the fault feeds it locally and the relay never notices, while
a plant close to the substation offsets the source's contribution most
effectively.

A test derives this a second way, by nodal analysis from scratch, and checks
the implementation against that rather than against its own formula.

## What it costs, in milliseconds

12.47 kV feeder, 150 MVA at the bus, 1.30 Ω end to end (about 10 km of 500
kcmil aluminium). Utility relay: 600 A pickup, TD 1.0, IEEE very inverse.
Extra fault duration at a feeder-end fault:

| MW | 10% out | 25% out | 50% out | 75% out | 90% out |
|---:|---:|---:|---:|---:|---:|
| 1 | +15 ms | +12 ms | +8 ms | +4 ms | +2 ms |
| 2 | +30 ms | +25 ms | +16 ms | +8 ms | +3 ms |
| 5 | +78 ms | +64 ms | +42 ms | +21 ms | +8 ms |
| 10 | +169 ms | +137 ms | +87 ms | +42 ms | +16 ms |
| 20 | +401 ms | +315 ms | +191 ms | +87 ms | +33 ms |

**Milliseconds, not a current ratio.** That is deliberate: the same fractional
reduction in relay current costs wildly different amounts of time depending on
where it lands on the curve. A test pins it — the same 5 MW plant on the same
network, with the relay pickup moved so the fault sits near pickup rather than
well above it, produces an identical current reduction and more than five
times the extra time. Only reading the curve shows that, which is why this
module composes with `plant.sku.protection` rather than computing a ratio.

## Sympathetic tripping, and why the catalogue matters

For a fault on an *adjacent* feeder off the same bus, the plant feeds current
backwards through its own relay. A non-directional overcurrent element cannot
tell that from a forward fault and trips a healthy circuit.

The check is in two parts and both are necessary: does the reverse current
exceed pickup, and does the relay have the directional element (ANSI 67) that
resolves it. The second is where the SKU database earns its place —
`relay.missing(67)` is a fact about the firmware, not an assumption. On this
feeder a 1 MW plant cannot reach a 600 A pickup and the question is moot; a
30 MW plant can, and then it is a procurement decision rather than a setting.

## Fuse saving: where a 1 MW plant is enough

Fuse saving depends on the recloser operating fast enough to clear a temporary
fault before the downstream fuse begins to melt. Plant infeed raises the
current through the fuse without raising what the recloser sees — precisely
the direction that defeats the scheme.

Every fuse-saving scheme has a **crossover current** above which the fuse is
faster than any recloser fast curve. For the shipped 100 K fuse against a
50 ms fast curve that crossover is about **726 A**. A lateral fault just below
it is where the plant decides the outcome:

| lateral fault | plant | through fuse | fuse melts | verdict |
|---:|---:|---:|---:|---|
| 600 A | — | 600 A | 0.431 s | pass |
| 600 A | 5 MW | 878 A | 0.145 s | **fail** |
| 650 A | — | 650 A | 0.343 s | pass |
| 650 A | 2 MW | 761 A | 0.218 s | **fail** |
| 700 A | — | 700 A | 0.278 s | pass |
| 700 A | **1 MW** | 756 A | 0.223 s | **fail** |

A 1 MW plant is enough. The screens are written for plants large enough to
shift the circuit's fault duty; breaking a fuse-saving scheme takes a plant far
smaller than that, because the scheme turns on a few tens of amperes at a
crossover rather than on the duty.

**And the module does not blame the plant for a pre-existing condition.** The
first version of `screen_fuse_saving` could not tell a scheme the plant broke
from one that was already broken — at a feeder-end fault of several kA the
100 K fuse melts in 4 ms and the scheme cannot work with or without a plant.
The function now evaluates the baseline too and returns a note saying which
case it is. That distinction was found by running the benchmark and reading a
failure that was an artefact of the input.

## The case most plants are actually in

A plant whose only protection is its inverters' IEEE 1547 settings has no
inverse-time curve at all — 1547 trips are definite-time by construction, a
voltage or frequency outside a band for a stated duration. Against a flat
0.16 s trip the utility relay is slower everywhere below its instantaneous, so
the pair "coordinates" trivially.

That is the problem rather than the solution. The plant trips for every fault
on the feeder, including the ones it should have ridden through, and the
utility sees a generator that disconnects on any disturbance.

## What this module refuses to do

It does not return a verdict. Every function reports a **margin** — in
seconds, amperes, or multiples of pickup — because "miscoordinated from 4,524
A to 20,000 A" is actionable and "fails" is not. Same convention as
`plant.electrical.sizing` and `plant.sku.protection`, and the reason the three
compose.

It also refuses several things outright:

- A fault **upstream** of the plant, because there the plant contributes
  through the relay rather than around it. That is the opposite sign, and
  modelling it as though it were downstream would report desensitization where
  there is sensitization.
- A **feeder impedance** with no value. It has no default because the answer
  scales with it, and guessing the one input that decides the result is worse
  than refusing.
- A device pair that was not supplied is **noted as unchecked**, not passed. A
  coordination study with an unexamined pair is not a coordination study, and
  silence reads as a pass.

## Stated assumptions

Currents are added as magnitudes rather than phasors. The angle between an
inverter's current-limited contribution and a utility source's is typically
under 30°, which costs under 4% on the sum, and the error is conservative for
the fault current. A detailed study uses the complex network. The feeder-end
fault is the worst case for desensitization; a close-in fault is the worst
case for interrupting duty, and that is a different screen.

Regenerate with `python benchmarks/protection_coordination.py`.

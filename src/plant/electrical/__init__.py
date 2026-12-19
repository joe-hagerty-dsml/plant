"""The plant electrical network: DC strings to the point of interconnection.

Not implemented. Phase 2 of ``docs/ROADMAP.md``, and gated on the SKU
resolver returning real transformer impedances - which it now does, see
:mod:`plant.sku.passive`.

The outputs SAM gives as a single derate: voltage drop per segment per hour,
I2R in every conductor as a function of actual current, transformer no-load
and load loss separately, clipping against real MPPT windows, and phase
unbalance across the collection system. The validation gate is that total
modelled collection loss lands in the published 2-4% range for a
utility-scale plant; if it does not, the network is wrong, not the benchmark.
"""

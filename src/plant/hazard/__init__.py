"""The ``hzrd`` bridge: forcing, exposure, and performance derates.

Not implemented. Phase 3 of ``docs/ROADMAP.md``, and the richest integration
in the plan: ``hzrd``'s models map onto plant equipment with *different*
exposure sets, so the extension is an ``EXPOSURE`` map over plant asset
classes rather than a single hazard index per site.

The part with no SAM equivalent is hazard to *performance* rather than to
failure: soiling accumulation between rain events, snow cover and shedding,
thermal derate on the collection system, and tracker stow events above the
stow wind speed - which are countable, directly attributable generation
losses rather than an availability factor.
"""

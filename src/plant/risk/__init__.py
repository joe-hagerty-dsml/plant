"""Correlated scenarios and hazard-driven availability, feeding ``rsk``.

Not implemented. Phase 7 of ``docs/ROADMAP.md``.

``plant`` supplies the fragility curves per equipment class and the
consequence model - MWh not generated, priced from ``mkt`` - and ``rsk`` does
the rest of the chain: Poisson frequency, compound-Poisson severity, TVaR and
Euler allocation.
"""

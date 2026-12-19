"""Economics: MACRS, the ITC/PTC with IRA adders, the flip, DSCR-sized debt.

Not implemented. Phase 6 of ``docs/ROADMAP.md``.

Two things here are not the usual treatment. The IRA adders - domestic
content, energy community, prevailing wage and apprenticeship - are toggles
with eligibility tests rather than assumptions. And debt is sized off the P90
of the simulated revenue distribution rather than off a rule-of-thumb
haircut, which is where ``rsk``'s tail work pays.
"""

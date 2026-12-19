"""OpenDSS coupling: circuit export, QSTS, and hosting capacity.

Not implemented. Phase 4 of ``docs/ROADMAP.md``. Via ``dss-python``, which is
cross-platform and needs no Windows COM.

The performance problem is the design problem: 8,760 hours of sub-hourly
unbalanced three-phase power flow is slow, and the mitigation - snapshot
reuse, representative-day reduction inside optimization loops, full QSTS only
for a final certification run - has to be decided before the architecture
settles around it rather than after.
"""

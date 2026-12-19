"""Resource forcing: NSRDB, Wind Toolkit and ERA5, downscaled through ``hzrd``.

Not implemented. Phase 3 of ``docs/ROADMAP.md``. The forcing comes from
``hzrd``'s existing downscaling - ERA5 lapse-corrected onto DEM terrain, with
wind kernels for roughness, slope and topographic position - rather than from
a bilinear interpolation of a reanalysis grid, because in complex terrain the
correction is worth several degrees and a plant on a ridge and a plant in the
valley below it do not share a resource.
"""

"""Small, real fragments of the CEC lists, for tests that must not hit a network.

Every row below is copied verbatim from the SAM libraries, including the
three header rows and the trailing empty columns of the module file. Using
real rows rather than invented ones is the point: the awkward cases in these
files - a module with blank ``N_s``, an inverter whose date column says
``NaN``, a name containing a colon and braces - are the cases a synthetic
fixture would never think to include, and they are the ones that break a
parser.

The two deliberately invalid rows at the end of each list are marked as
such. They test the rejection accounting, which is the part of the ingestion
that keeps a change in the source's formatting from quietly shrinking the
catalog.
"""

from __future__ import annotations

from datetime import date

from plant.sku.cec import parse_inverters, parse_modules

RETRIEVED = date(2026, 12, 19)

#: Three header rows plus four real modules. ``Heliene 60M305`` has a blank
#: ``N_s`` in the real file and is rejected; the Aptos module is bifacial with
#: a blank ``Length`` and ``Width``, which must *not* be a rejection, because
#: dimensions are not needed by any model here.
MODULES_CSV = """\
Name,Manufacturer,Technology,Bifacial,STC,PTC,A_c,Length,Width,N_s,I_sc_ref,V_oc_ref,I_mp_ref,V_mp_ref,alpha_sc,beta_oc,T_NOCT,a_ref,I_L_ref,I_o_ref,R_s,R_sh_ref,Adjust,gamma_pmp,BIPV,Version,Date,,,
Units,,,,,,m2,m,m,,A,V,A,V,A/K,V/K,C,V,A,A,Ohm,Ohm,%,%/K,,,,,,
[0],lib_manufacturer,cec_material,lib_is_bifacial,,,cec_area,lib_length,lib_width,cec_n_s,cec_i_sc_ref,cec_v_oc_ref,cec_i_mp_ref,cec_v_mp_ref,cec_alpha_sc,cec_beta_oc,cec_t_noct,cec_a_ref,cec_i_l_ref,cec_i_o_ref,cec_r_s,cec_r_sh_ref,cec_adjust,cec_gamma_pmp,,,,,,
Ablytek 6MN6A270,Ablytek,Mono-c-Si,0,270,242.1,1.6269,1.64,0.992,60,9.34,38.63,8.81,30.72,0.00486614,-0.12118231,47.4,1.5826946608006376,9.342590628411061,2.3387860831589717e-10,0.37508385762151936,1352.291897440361,12.009963538187574,-0.4509,N,2026.7.3,6/23/2026,,,
Ablytek 6MN6A280,Ablytek,Mono-c-Si,0,280,251.3,1.6269,1.64,0.992,60,9.51,39.31,8.96,31.26,0.00495471,-0.12331547,47.4,1.6114634246546904,9.513934517408861,2.4110533154017177e-10,0.3750103830643723,906.4264194954297,12.126404234784212,-0.4509,N,2026.7.3,6/23/2026,,,
Aptos Solar Technology LLC DNA-144-BFN10-605W-DG,Aptos Solar Technology LLC,Mono-c-Si,1,605,575.1,2.58,,,72,14.05,52.9,13.47,44.9,0.006744,-0.115322,43.2,1.8483209943055607,14.050002199425673,5.222990442345662e-12,0.15654185153919653,999999.7398126596,14.91030847004397,-0.301,N,2026.7.3,6/23/2026,,,
Heliene 60M305,Heliene,Mono-c-Si,0,305,273.9,1.904,,,,9.45,39.49,9.03,32.51,0.0053865,-0.1212343,48,1.617624713857492,9.450002034367177,2.3620372640904326e-10,0.21521397953875276,999999.6675771257,14.388650540654513,-0.429,N,2026.7.3,6/23/2026,,,
"""

#: The same, with per-part dates that actually differ, so that the
#: date-basis detection has something to detect. Constructed by editing the
#: ``Date`` column of :data:`MODULES_CSV` and nothing else.
MODULES_CSV_DATED = MODULES_CSV.replace(
    # The tail of the 6MN6A280 row, which is the only row carrying this
    # gamma_pmp value, so the substitution cannot hit anything else.
    "12.126404234784212,-0.4509,N,2026.7.3,6/23/2026",
    "12.126404234784212,-0.4509,N,2019.1.1,3/14/2019",
)

#: The module fixture with the first row repeated under a changed ``a_ref``,
#: which is the shape of the 36 real collisions: one name, two fits.
MODULES_CSV_DUPLICATE = MODULES_CSV + (
    "Ablytek 6MN6A270,Ablytek,Mono-c-Si,0,270,242.1,1.6269,1.64,0.992,60,9.34,38.63,8.81,"
    "30.72,0.00486614,-0.12118231,47.4,1.6000000000000001,9.342590628411061,"
    "2.3387860831589717e-10,0.37508385762151936,1352.291897440361,12.009963538187574,"
    "-0.4509,N,2026.7.3,6/23/2026,,,\n"
)

#: The same name twice with identical contents, which is a different problem.
MODULES_CSV_EXACT_DUPLICATE = MODULES_CSV + MODULES_CSV.splitlines()[3] + "\n"

#: Three header rows plus five real inverters, one with ``NaN`` for its date,
#: plus one - the last - edited to invert its MPPT window so that the window
#: validation has something to reject.
#:
#: The Sungrow SC2500U is the one the electrical tests build plants out of: a
#: 2.5 MW central unit with an 800-1500 V tracking window, which is what a
#: utility-scale PV block is actually built around. The CPS-1250 above it has
#: a 1020 V floor, which no 1500 V string of a modern module can satisfy at
#: both temperature extremes - a real constraint, and the one
#: ``choose_modules_per_string`` exists to refuse.
INVERTERS_CSV = """\
Name,Vac,Pso,Paco,Pdco,Vdco,C0,C1,C2,C3,Pnt,Vdcmax,Idcmax,Mppt_low,Mppt_high,CEC_Date,CEC_hybrid
Units,V,W,W,W,V,1/W,1/V,1/V,1/V,W,V,A,V,V,,
[0],inv_snl_ac_voltage,inv_snl_pso,inv_snl_paco,inv_snl_pdco,inv_snl_vdco,inv_snl_c0,inv_snl_c1,inv_snl_c2,inv_snl_c3,inv_snl_pnt,inv_snl_vdcmax,inv_snl_idcmax,inv_snl_mppt_low,inv_snl_mppt_hi,inv_cec_date,inv_cec_hybrid
ABB: PVI-30-OUTD-S-US-A {208V},208,18.1674,3000,3142.3,310,-8.03947e-06,-1.10257e-05,0.000998581,-0.000287238,0.1,480.0,10.1365,100.0,480.0,2018-10-15,N
SMA America: SB30-1SP-US-40 {208V},208,26.8854,3000,3105.92,365,-5.71444e-06,-3.33244e-05,0.00166095,0.000396299,5.36,480.0,8.50937,155.0,480.0,2019-02-15,N
DYNAPOWER COMPANY LLC: CPS-1250 Gen5 {690V},690,1925.33,1146100,1.16222e+06,1250,-6.31677e-09,1.0796e-06,0.000279317,-0.000439996,2400.0,1500.0,929.777,1020.0,1500.0,NaN,N
Sungrow Power Supply Co Ltd: SC2500U {550V},550,8485.63,2507194,2.57916e+06,975,-7.05627e-09,5.56504e-06,0.000106673,-0.000143943,62.8,1500.0,2645.3,800.0,1500.0,2020-03-23,N
Fictional: BAD-WINDOW {480V},480,20.0,3000,3100,350,-8e-06,-1e-05,0.001,-0.0003,1.0,480.0,10.0,480.0,100.0,2024-01-10,N
"""


def sample_modules():
    """The module fixture, parsed."""
    return parse_modules(MODULES_CSV, retrieved=RETRIEVED, sha256="fixture")


def sample_inverters():
    """The inverter fixture, parsed."""
    return parse_inverters(INVERTERS_CSV, retrieved=RETRIEVED, sha256="fixture")


def a_module(key: str = "Ablytek 6MN6A270"):
    """One module record by key, for the physics tests."""
    return next(r for r in sample_modules() if r.key == key)


def an_inverter(key: str = "DYNAPOWER COMPANY LLC: CPS-1250 Gen5 {690V}"):
    """One inverter record by key. The default is a 1.15 MW central unit,
    which is the size class a utility-scale plant actually uses."""
    return next(r for r in sample_inverters() if r.key == key)


def a_central_inverter():
    """The 2.5 MW unit the electrical tests build plants from."""
    return an_inverter("Sungrow Power Supply Co Ltd: SC2500U {550V}")

"""
Regression tests for the template / IGM / filter / redshift-grid audit fixes
(audit area B: B1, B3, B5, B6, B8, B9, B10, B11, B12, B13; A11d, A11e).

Uses small synthetic redshift-dependent templates so that the tests run fast.
"""
import os
import warnings

import pytest
import numpy as np

try:
    from numpy import trapezoid as trapz
except ImportError:
    from numpy import trapz
import astropy.units as u
from astropy.table import Table

from .. import utils
from .. import filters
from .. import templates
from .. import photoz
from .. import igm as igm_module


@pytest.fixture(scope="module", autouse=True)
def _audit_fixes_on():
    """
    These tests check the audit fixes, which are optional (`eazy.fixes`)
    """
    from .. import fixes
    with fixes.audit_fixes(True):
        yield


# Power-law UV slopes of the three slices of the toy template
SLICE_BETAS = [-2.5, -1.0, 0.5]
SLICE_REDSHIFTS = [0.0, 4.0, 8.0]

# WFC3 F105W, F125W, F160W, IRAC ch1
OBS_FILTERS = [202, 203, 205, 18]


def _toy_flux(betas, wave):
    return np.array([(wave/1500.)**b for b in betas])


@pytest.fixture(scope="module")
def res():
    return filters.FilterFile(
        os.path.join(utils.DATA_PATH, "filters", "FILTER.RES.latest")
    )


@pytest.fixture(scope="module")
def toy_wave():
    return np.logspace(np.log10(200.), np.log10(8.e4), 3000)


@pytest.fixture(scope="module")
def toy_template(toy_wave):
    flux = _toy_flux(SLICE_BETAS, toy_wave)
    return templates.Template(arrays=(toy_wave, flux), name="toy",
                              redshifts=SLICE_REDSHIFTS)


@pytest.fixture(scope="module")
def toy_files(tmp_path_factory, toy_wave):
    """
    FITS templates with redshift dependence, a templates .param file and a
    catalogue with columns literally named F<N> / E<N>
    """
    path = tmp_path_factory.mktemp("audit_templates")

    files = []
    for i, shift in enumerate([0., 0.5]):
        betas = [b + shift for b in SLICE_BETAS]
        tab = Table()
        tab["wave"] = toy_wave
        tab["flux"] = _toy_flux(betas, toy_wave).T
        tab.meta["NZ"] = len(SLICE_REDSHIFTS)
        for j, z in enumerate(SLICE_REDSHIFTS):
            tab.meta[f"Z{j}"] = z

        fits_file = str(path / f"toy_{i}.fits")
        tab.write(fits_file, overwrite=True)
        files.append(fits_file)

    param_file = str(path / "toy.param")
    with open(param_file, "w") as fp:
        for i, f in enumerate(files):
            fp.write(f"{i+1} {f} 1.0\n")

    rng = np.random.default_rng(1)
    nobj = 6
    cat = Table()
    cat["id"] = np.arange(nobj) + 1
    cat["ra"] = 150.
    cat["dec"] = 2.
    cat["z_spec"] = -1.
    for f in OBS_FILTERS:
        cat[f"F{f}"] = 1. + 0.1*rng.normal(size=nobj)
        cat[f"E{f}"] = np.full(nobj, 0.1)

    cat_file = str(path / "toy_cat.fits")
    cat.write(cat_file, overwrite=True)

    return {"path": str(path), "templates": param_file, "catalog": cat_file}


def _photoz(toy_files, **kwargs):
    params = {
        "CATALOG_FILE": toy_files["catalog"],
        "TEMPLATES_FILE": toy_files["templates"],
        "FILTERS_RES": os.path.join(utils.DATA_PATH, "filters",
                                    "FILTER.RES.latest"),
        "TEMP_ERR_FILE": os.path.join(utils.DATA_PATH, "templates",
                                      "uvista_nmf", "template_error_10.def"),
        "Z_MIN": 0.05, "Z_MAX": 10., "Z_STEP": 0.05, "Z_STEP_TYPE": 1,
        "APPLY_PRIOR": "n", "VERBOSITY": 0, "SYS_ERR": 0.05,
        "MAIN_OUTPUT_FILE": os.path.join(toy_files["path"], "toy_out"),
    }
    params.update(kwargs)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ez = photoz.PhotoZ(param_file=None, translate_file=None,
                           zeropoint_file=None, params=params,
                           load_prior=False, load_products=False, n_proc=-1)
    return ez


######## Template slices (B1)

@pytest.mark.parametrize("rtype", ["nearest", "floor", "interp"])
def test_zindex_weights_match_flux_flam(toy_template, rtype):
    templ = toy_template
    zs = np.array([0., 0.3, 1.99, 2.01, 3.9, 4.0, 6.5, 8.0, 9.5, 12.])
    lo, hi, frac = templ.zindex_weights(zs, redshift_type=rtype)
    for i, z in enumerate(zs):
        expected = templ.flux_flam(z=z, redshift_type=rtype)
        weighted = frac[i]*templ.flux[lo[i], :] + (1-frac[i])*templ.flux[hi[i], :]
        assert np.allclose(weighted*templ.redden, expected, rtol=1e-12, atol=0)

    if rtype != "interp":
        # Array zindex consistent with the vectorized weights
        assert np.array_equal(templ.zindex(zs, redshift_type=rtype), lo)


def test_check_template_redshift_type(monkeypatch):
    assert photoz.check_template_redshift_type("interp") == "interp"
    monkeypatch.setattr(photoz, "TEMPLATE_REDSHIFT_TYPE", "floor")
    assert photoz.check_template_redshift_type(None) == "floor"
    with pytest.raises(ValueError):
        photoz.check_template_redshift_type("ceil")


def test_templategrid_redshift_type(toy_template, res, monkeypatch):
    zgrid = np.array([1.0, 3.0, 5.0, 7.0])
    flist = [res[f] for f in OBS_FILTERS]
    kws = dict(RES=res, f_numbers=OBS_FILTERS, filters=flist, n_proc=-1,
               verbose=0, array_dtype=np.float64)

    tg = photoz.TemplateGrid(zgrid, [toy_template], redshift_type="interp",
                             **kws)
    assert tg.redshift_type == "interp"
    for iz, z in enumerate(zgrid):
        direct = toy_template.integrate_filter(flist, z=z, include_igm=True,
                                               redshift_type="interp")
        assert np.allclose(tg.tempfilt[iz, 0, :], direct, rtol=1e-10, atol=0)

    tg_near = photoz.TemplateGrid(zgrid, [toy_template], **kws)
    assert tg_near.redshift_type == photoz.TEMPLATE_REDSHIFT_TYPE
    assert not np.allclose(tg_near.tempfilt, tg.tempfilt, rtol=1e-3, atol=0)

    # Module default read at call time
    monkeypatch.setattr(photoz, "TEMPLATE_REDSHIFT_TYPE", "floor")
    tg_floor = photoz.TemplateGrid(zgrid, [toy_template], **kws)
    assert tg_floor.redshift_type == "floor"

    with pytest.raises(ValueError):
        photoz.TemplateGrid(zgrid, [toy_template], redshift_type="bad", **kws)


######## TemplateGrid parallel path (B5) and edges (B12)

def test_templategrid_parallel_low_verbose(toy_template, res):
    zgrid = np.array([1.0, 3.0, 7.0])
    flist = [res[f] for f in OBS_FILTERS]
    kws = dict(RES=res, f_numbers=OBS_FILTERS, filters=flist)
    serial = photoz.TemplateGrid(zgrid, [toy_template]*2, n_proc=-1,
                                 verbose=0, **kws)
    assert serial.tempfilt.any()
    for verbose in [0, 1]:
        par = photoz.TemplateGrid(zgrid, [toy_template]*2, n_proc=2,
                                  verbose=verbose, **kws)
        assert np.array_equal(par.tempfilt, serial.tempfilt)


def test_templategrid_edges(toy_template, res):
    zgrid = utils.log_zgrid([0.1, 3.], 0.1).astype(np.float32)
    flist = [res[f] for f in OBS_FILTERS]
    tg = photoz.TemplateGrid(zgrid, [toy_template], RES=res, filters=flist,
                             f_numbers=OBS_FILTERS, n_proc=-1, verbose=0)

    z1 = float(zgrid[-1])
    assert np.all(np.isfinite(tg(z1*(1+1.e-7))))
    assert np.allclose(tg(z1*(1+1.e-7)), tg(z1), rtol=1e-12, atol=0)
    assert np.all(np.isfinite(tg(np.array([float(zgrid[0])*(1-1.e-7), 1.]))))
    # Well outside the grid: NaN, left to the callers
    assert np.all(~np.isfinite(tg(z1 + 0.1)))


def test_set_zgrid(toy_files):
    ez = _photoz(toy_files)
    assert ez.zgrid[-1] < ez.param["Z_MAX"]
    ez.param["Z_STEP_TYPE"] = 2
    with pytest.raises(ValueError):
        ez.set_zgrid()


######## PhotoZ: parameters, products, hdf5 (B1, B3, B10, B13)

def test_photoz_redshift_type_param(toy_files):
    ez = _photoz(toy_files)
    assert ez.tempfilt.redshift_type == photoz.TEMPLATE_REDSHIFT_TYPE

    ez_i = _photoz(toy_files, TEMPLATE_REDSHIFT_TYPE="interp")
    assert ez_i.tempfilt.redshift_type == "interp"
    assert ez_i.tempfilt_redshift_type == "interp"

    t = ez_i.templates[0]
    for iz in [10, 30]:
        z = ez_i.zgrid[iz]
        direct = t.integrate_filter(ez_i.filters, z=z, include_igm=True,
                                    redshift_type="interp")
        assert np.allclose(ez_i.tempfilt.tempfilt[iz, 0, :], direct,
                           rtol=1.e-5, atol=0)


def test_rest_frame_fluxes_interp(toy_files, res):
    ez = _photoz(toy_files, TEMPLATE_REDSHIFT_TYPE="interp")
    ez.fit_catalog(n_proc=1)
    rf_numbers = [270, 274, 155]
    rf_tempfilt, rf_lc, f_rest = ez.rest_frame_fluxes(f_numbers=rf_numbers,
                                                      simple=True,
                                                      verbose=0,
                                                      use_numba=False)
    flist = [res[f] for f in rf_numbers]
    for i_t, t in enumerate(ez.templates):
        for iz in [5, 25, 40]:
            flam = t.flux_flam(z=ez.zgrid[iz], redshift_type="interp")
            ti = templates.Template(arrays=(t.wave, flam), name="x")
            direct = ti.integrate_filter(flist, z=0)
            assert np.allclose(rf_tempfilt[iz, i_t, :], direct, rtol=1.e-5, atol=0)


def test_apply_igm(toy_files):
    ez_on = _photoz(toy_files)
    ez_off = _photoz(toy_files, APPLY_IGM="n")
    ez_cgm = _photoz(toy_files, IGM_SCALE_TAU=0., ADD_CGM="y")

    assert ez_on.tempfilt.add_igm & (not ez_off.tempfilt.add_igm)

    low = ez_on.zgrid < 5.5
    mid = (ez_on.zgrid > 6.5) & (ez_on.zgrid < 8.)
    high = ez_on.zgrid > 9.0
    tf_on, tf_off = ez_on.tempfilt.tempfilt, ez_off.tempfilt.tempfilt
    tf_cgm = ez_cgm.tempfilt.tempfilt

    # F105W fully absorbed at z > 9 only when APPLY_IGM = y
    assert np.all(tf_on[high, :, 0] < 0.05*tf_off[high, :, 0])

    # IGM_SCALE_TAU = 0: no IGM, but the CGM (z >= 6) still applies
    assert np.allclose(tf_cgm[low], tf_off[low], rtol=1e-6, atol=0)
    assert np.all(tf_cgm[mid, :, 0] < tf_off[mid, :, 0])
    assert np.all(tf_cgm[mid, :, 0] > tf_on[mid, :, 0])

    # Template transmissions
    t = ez_cgm.templates[0]
    lya_red = (t.wave > 1216) & (t.wave < 1230)
    assert np.all(t.igm_absorption(7.)[lya_red] < 1)
    assert np.all(t.igm_absorption(5.)[t.wave > 1216] == 1)


def test_prior_beta_uses_slices(toy_files):
    ez = _photoz(toy_files)
    ez.fit_coeffs = np.zeros_like(ez.fit_coeffs)
    ez.fit_coeffs[:, :, 0] = 1.

    sigma = 5.
    center = -1.5
    p_beta = ez.prior_beta(w1=1350, w2=1800,
                           width_params={"sigma0": 0., "sigma1": sigma,
                                         "center": center})
    from scipy.stats import norm
    beta = center + sigma*norm.ppf(1 - p_beta[0, :])

    t = ez.templates[0]
    lo, hi, frac = t.zindex_weights(ez.zgrid,
                                    redshift_type=ez.tempfilt_redshift_type)
    expected = np.array(SLICE_BETAS)[lo]
    assert np.allclose(beta, expected, atol=0.02)


def test_hdf5_roundtrip(toy_files):
    pytest.importorskip("h5py")
    from .. import hdf5

    ez = _photoz(toy_files, TEMPLATE_REDSHIFT_TYPE="interp")
    ez.fit_catalog(n_proc=1)
    h5file = os.path.join(toy_files["path"], "toy.h5")
    hdf5.write_hdf5(ez, h5file=h5file, verbose=False)

    # Catalogue columns literally named F<N>/E<N> are not counted twice
    cat, trans = hdf5.cat_from_hdf5(h5file)
    assert len(trans) == 0

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ez2 = hdf5.initialize_from_hdf5(h5file, verbose=False)

    assert ez2.NFILT == ez.NFILT
    assert ez2.tempfilt.redshift_type == "interp"
    assert np.array_equal(ez2.tempfilt.tempfilt, ez.tempfilt.tempfilt)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        view = hdf5.Viewer(h5file, verbose=False)

    assert view.tempfilt.redshift_type == "interp"
    assert view.tempfilt.add_igm

    # Viewer rebuilds efnu with the same missing-data mask as set_sys_err
    for ix in range(ez.NOBJ):
        efnu_i = view.get_object_data(ix)[2]
        assert np.allclose(efnu_i, ez.efnu[ix, :], rtol=1e-6)


######## Template units, IGM state, redden (B6, B11)

def test_template_units(toy_wave, tmp_path):
    fnu = np.ones_like(toy_wave)
    t = templates.Template(arrays=(toy_wave*u.Angstrom, fnu*u.microJansky),
                           name="fnu")
    ratio = t.flux[0, 0]/t.flux[0, -1]
    assert np.isclose(ratio, (toy_wave[-1]/toy_wave[0])**2)
    assert t.flux_unit == u.erg/u.second/u.cm**2/u.Angstrom

    tab = Table()
    tab["wave"] = toy_wave/1.e4*u.micron
    tab["flux"] = fnu*u.microJansky
    fits_file = str(tmp_path / "fnu.fits")
    tab.write(fits_file, overwrite=True)
    t2 = templates.Template(file=fits_file)
    assert np.allclose(t2.wave, toy_wave)
    assert np.allclose(t2.flux, t.flux, rtol=1e-10, atol=0)

    # No units: values unchanged
    t3 = templates.Template(arrays=(toy_wave, fnu), name="nounit")
    assert np.array_equal(t3.flux[0], fnu)
    assert t3.flux_unit == u.L_sun/u.Angstrom


def test_template_redfunc_not_shared(toy_wave):
    a = templates.Template(arrays=(toy_wave, toy_wave*0+1), name="a")
    b = templates.Template(arrays=(toy_wave, toy_wave*0+1), name="b")
    assert a.redfunc is not b.redfunc
    a.redfunc(toy_wave, Av=1.0)
    assert b.redfunc.Av == 0.


def test_igm_override_is_temporary(toy_template):
    t = toy_template
    stored = t.igm
    base = t.igm_absorption(7.0)
    tmp = t.igm_absorption(7.0, scale_tau=0.5)
    assert not np.allclose(base, tmp)
    assert t.igm is stored
    assert np.array_equal(t.igm_absorption(7.0), base)

    # Other settings kept from the stored model
    no_cgm = t.igm_absorption(7.0, add_cgm=False)
    expected = igm_module.Asada24(add_cgm=False, scale_tau=stored.scale_tau,
                        sigmoid_params=stored.sigmoid_params)
    lyman = t.wave < expected.max_fuv_wave
    assert np.allclose(no_cgm[lyman],
                       expected.full_IGM(7.0, t.wave[lyman]*8.0))

    # zscale passes the IGM keywords
    z0 = t.zscale(7.0, scale_tau=0.)
    z1 = t.zscale(7.0)
    assert not np.allclose(z0.flux, z1.flux, rtol=1e-3, atol=0)
    assert t.igm is stored


def test_igm_cgm_constants():
    igm = igm_module.Asada24()
    lya = 1215.67
    # Damping-wing cross section peaks at Lya with the exact c
    lam = np.linspace(1214, 1218, 4001)
    tau = igm.tau_cgm(1.e20, lam*8, 7.0)
    assert np.abs(lam[np.argmax(tau)] - lya) < 0.01

    # CGM independent of scale_tau
    igm0 = igm_module.Asada24(scale_tau=0., add_cgm=True)
    lobs = np.array([1100., 1220., 1300.])*8
    cgm_only = np.exp(-igm0.tau_cgm(10**igm0.lgNHI_z(7.0), lobs, 7.0))
    assert np.allclose(igm0.full_IGM(7.0, lobs), cgm_only)


######## Filters (B9, A11d, A11e)

def test_filterfile_index(res):
    with pytest.raises(IndexError):
        res[0]
    with pytest.raises(IndexError):
        res[res.NFILT + 1]
    assert res[res.NFILT] is res.filters[-1]
    assert res[np.int64(1)] is res.filters[0]


def test_extinction_correction_per_wavelength(res):
    # F307 (WFPC2 F675W) is tabulated from 73 A to 3 microns
    f = res[307]
    assert f.wave.min() < 910
    corr = f.extinction_correction(0.1)
    assert corr < -0.1

    # Same as clipping the curve by hand
    wave = f.wave
    red = (wave > 910) & (wave < 6.e4)
    A = np.zeros_like(wave)
    A[red] = utils.GalacticExtinction(EBV=0.1, Rv=3.1)(wave[red])
    T = f.throughput
    delta = (trapz(T*10**(-0.4*A)/wave, wave) /
             trapz(T/wave, wave))
    assert np.isclose(corr, 2.5*np.log10(delta))


def test_abvega_photon_counting(res):
    f = res[205]
    c = 2.99792458e18
    x = np.linspace(f.wave.min(), f.wave.max(), 20000)
    T = np.interp(x, f.wave, f.throughput)
    V = np.interp(x, filters.VEGA["WAVELENGTH"], filters.VEGA["FLUX"])
    AB = 3631e-23*c/x**2
    pc = -2.5*np.log10(trapz(V*T*x, x)/trapz(AB*T*x, x))
    assert np.abs(f.ABVega - pc) < 2.e-3

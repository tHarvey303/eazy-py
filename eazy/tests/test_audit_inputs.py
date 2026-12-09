"""
Regression tests for the input / error-model / prior fixes from the 2026-12
audit (findings A1-A11, C10, C12).  Small synthetic catalogues; files are
only written to pytest's tmp_path.
"""
import os
import warnings

import numpy as np
import pytest

from astropy.table import Table, MaskedColumn

from .. import utils
from .. import photoz
from .. import param
from .. import templates as templates_module


@pytest.fixture(scope="module", autouse=True)
def _audit_fixes_on():
    """
    These tests check the audit fixes, which are optional (`eazy.fixes`)
    """
    from .. import fixes
    with fixes.audit_fixes(True):
        yield


# Euclid VIS/Y/J/H + IRAC ch1/ch2
FNUMS = [410, 411, 412, 413, 18, 19]

BASE_PARAMS = {
    "TEMPLATES_FILE": "templates/fsps_full/fsps_QSF_12_v3.param",
    "TEMP_ERR_FILE": "templates/uvista_nmf/template_error_10.def",
    "CAT_HAS_EXTCORR": "n",
    "PRIOR_ABZP": 23.9,
    "PRIOR_FILE": "templates/prior_F160W_TAO.dat",
    "PRIOR_FILTER": 413,
    "TEMP_ERR_A2": 0.0,
    "SYS_ERR": 0.0,
    "Z_MIN": 0.01,
    "Z_MAX": 3.0,
    "Z_STEP": 0.1,
    "VERBOSITY": 0,
    "MW_EBV": 0.0,
    "APPLY_PRIOR": "n",
}

_TEMPFILT = {}


@pytest.fixture(autouse=True)
def data_cwd(monkeypatch):
    """
    Relative template paths resolve against `utils.DATA_PATH`
    """
    monkeypatch.chdir(utils.DATA_PATH)
    yield


def make_catalog(nobj=10, seed=1, efrac=0.05):
    rng = np.random.default_rng(seed)
    t = Table()
    t["id"] = np.arange(1, nobj + 1)
    t["z_spec"] = -1.0
    for i, fn in enumerate(FNUMS):
        f = 1.0 + 0.3 * i + rng.normal(0, 0.05, nobj)
        t[f"F{fn}"] = f
        t[f"E{fn}"] = np.abs(f) * efrac + 0.02
    return t


def make_ez(cat, translate=None, zeropoint_file=None, load_prior=False,
            reuse_grid=True, **kwargs):
    """
    PhotoZ object, reusing the template grid when filters / z grid match
    """
    params = dict(BASE_PARAMS)
    params.update(kwargs.pop("params", {}))
    for k in list(kwargs):
        if k.upper() == k:
            params[k] = kwargs.pop(k)

    params["CATALOG_FILE"] = cat
    params["FILTERS_RES"] = os.path.join(utils.DATA_PATH,
                                         "filters/FILTER.RES.latest")
    key = (params["Z_MIN"], params["Z_MAX"], params["Z_STEP"],
           params["MW_EBV"])

    tempfilt = _TEMPFILT.get(key, None) if reuse_grid else None

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ez = photoz.PhotoZ(param_file=None, translate_file=translate,
                           zeropoint_file=zeropoint_file, params=params,
                           load_prior=load_prior, n_proc=0,
                           tempfilt=tempfilt, **kwargs)

    if reuse_grid & (list(ez.f_numbers) == FNUMS):
        _TEMPFILT[key] = ez.tempfilt

    return ez


def caught(func, *args, **kwargs):
    """
    Run func and return (result, list of warning messages)
    """
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        res = func(*args, **kwargs)

    return res, [str(x.message) for x in w]


###### Parameters (A8)

def test_params_upper_case():
    """
    A8a: lower-case keys in `params` are applied
    """
    cat = make_catalog(3)
    ez = make_ez(cat, params={"sys_err": 0.5})
    assert ez.param["SYS_ERR"] == 0.5
    assert "sys_err" not in ez.param.params
    ok = ez.ok_data
    expect = np.sqrt(ez.efnu_orig**2 + (0.5 * np.maximum(ez.fnu, 0)) ** 2)
    assert np.allclose(ez.efnu[ok], expect[ok])


def test_verify_params():
    """
    A8c: nonzero checks; N_MIN_COLORS default 2 as int
    """
    def default_params():
        p = param.EazyParam(None, verbose=False)
        p["CATALOG_FILE"] = make_catalog(2)
        p["TEMPLATES_FILE"] = BASE_PARAMS["TEMPLATES_FILE"]
        return p

    p = default_params()
    p.verify_params()
    assert p["N_MIN_COLORS"] == 2
    assert isinstance(p["N_MIN_COLORS"], int)

    for k in ["Z_STEP", "H0", "RF_PADDING"]:
        p = default_params()
        p[k] = 0.0
        with pytest.raises(ValueError):
            p.verify_params()

    p = default_params()
    p["N_MIN_COLORS"] = 0
    with pytest.raises(ValueError):
        p.verify_params()


def test_unused_param_warnings():
    """
    A8b: warn when parameters not used by eazy-py are changed
    """
    cat = make_catalog(3)
    ez = make_ez(cat)

    defaults = param.EazyParam(None, verbose=False)
    ez.param = defaults
    _, msgs = caught(ez._warn_unused_params)
    assert len(msgs) == 0

    ez.param["CHI2_SCALE"] = 2.0
    ez.param["TEMPLATE_COMBOS"] = 99
    ez.param["USE_ZSPEC_FOR_REST"] = "yes"
    _, msgs = caught(ez._warn_unused_params)
    assert len(msgs) == 1
    assert "CHI2_SCALE" in msgs[0]


def test_apply_prior_warning():
    """
    A8b: fit_catalog warns once when APPLY_PRIOR disagrees with `prior`
    """
    cat = make_catalog(3)
    ez = make_ez(cat, APPLY_PRIOR="y")
    _, msgs = caught(ez.fit_catalog, n_proc=0, prior=False, verbose=False)
    assert np.sum(["APPLY_PRIOR" in m for m in msgs]) == 1

    _, msgs = caught(ez.fit_catalog, n_proc=0, prior=False, verbose=False)
    assert np.sum(["APPLY_PRIOR" in m for m in msgs]) == 0

    ez = make_ez(cat, APPLY_PRIOR="n")
    _, msgs = caught(ez.fit_catalog, n_proc=0, prior=False, verbose=False)
    assert np.sum(["APPLY_PRIOR" in m for m in msgs]) == 0


###### Prior (A1, A10, A11b)

def test_read_prior_coverage_warning():
    """
    A1: warn when the prior file does not cover the z grid, values unchanged
    """
    pfile = "templates/prior_F160W_TAO.dat"

    zg = utils.log_zgrid([0.01, 6.0], 0.01).astype(np.float32)
    _, msgs = caught(photoz.PhotoZ.read_prior, zgrid=zg, prior_file=pfile)
    assert np.sum(["Prior file" in m for m in msgs]) == 0

    zg = utils.log_zgrid([0.01, 15.0], 0.01)
    (mags, pdata), msgs = caught(photoz.PhotoZ.read_prior, zgrid=zg,
                                 prior_file=pfile)
    assert np.sum(["Prior file" in m for m in msgs]) == 1

    # Floor only above the file's z range
    hi = zg > 12
    assert np.allclose(pdata[hi, :], pdata[hi, :][0, :])


def test_prior_nobj1_and_zeropoints(tmp_path):
    """
    A10, A11b: prior magnitude with NOBJ=1 and including zp
    """
    cat = make_catalog(1)
    ez = make_ez(cat, load_prior=True)
    assert ez.prior_mag_cat.shape == (1,)
    mag0 = ez.prior_mag_cat[0]
    assert np.isclose(mag0, 23.9 - 2.5 * np.log10(cat["F413"][0]), atol=1e-4)

    zpf = str(tmp_path / "zp.zeropoint")
    with open(zpf, "w") as fp:
        fp.write("F413 2.0\n")

    ez2 = make_ez(cat, load_prior=True, zeropoint_file=zpf)
    assert np.isclose(ez2.prior_mag_cat[0], mag0 - 2.5 * np.log10(2), atol=1e-4)

    # read_zeropoint after init refreshes the prior
    ez.read_zeropoint(zpf)
    assert np.isclose(ez.prior_mag_cat[0], mag0 - 2.5 * np.log10(2), atol=1e-4)
    assert np.allclose(ez.full_logprior, ez2.full_logprior)


###### Template error function (A4)

def test_tef_lnp_warning():
    cat = make_catalog(3)
    ez = make_ez(cat, TEMP_ERR_A2=0.5, compute_tef_lnp=False)
    _, msgs = caught(ez.set_template_error, compute_tef_lnp=False)
    assert np.sum(["compute_tef_lnp=False" in m for m in msgs]) == 1

    _, msgs = caught(ez.set_template_error, compute_tef_lnp=True)
    assert np.sum(["compute_tef_lnp=False" in m for m in msgs]) == 0

    ez = make_ez(cat, TEMP_ERR_A2=0.0, compute_tef_lnp=False)
    _, msgs = caught(ez.set_template_error, compute_tef_lnp=False)
    assert np.sum(["compute_tef_lnp=False" in m for m in msgs]) == 0


###### Translate pairing (A5)

def _translated_catalog():
    cat = make_catalog(3)
    rows = []
    for fn in FNUMS:
        cat.rename_column(f"F{fn}", f"flux_{fn}")
        cat.rename_column(f"E{fn}", f"err_{fn}")
        rows += [(f"flux_{fn}", f"F{fn}"), (f"err_{fn}", f"E{fn}")]
    return cat, rows


def test_translate_pairing():
    cat, rows = _translated_catalog()

    # Clean, plus entries for columns that are not in the catalog
    extra = [("flux_x", "F205"), ("flux_y", "F413"), ("err_y", "E413")]
    tr = Table(rows=rows + extra, names=["column", "trans"])
    ez = make_ez(cat, translate=tr)
    for f, e in zip(ez.flux_columns, ez.err_columns):
        assert e == f.replace("flux", "err")

    # Flux column without an E entry
    c2 = cat.copy()
    c2["flux_extra"] = 1.0
    tr = Table(rows=[("flux_extra", "F205")] + rows, names=["column", "trans"])
    with pytest.raises(ValueError):
        make_ez(c2, translate=tr)

    # Two flux / error columns with the same code
    c3 = cat.copy()
    c3["flux_413b"] = 1.0
    c3["err_413b"] = 10.0
    tr = Table(rows=rows + [("flux_413b", "F413"), ("err_413b", "E413")],
               names=["column", "trans"])
    with pytest.raises(ValueError):
        make_ez(c3, translate=tr)

    # Distinct codes for the same filter are fine
    tr = Table(rows=rows + [("flux_413b", "F413b"), ("err_413b", "E413b")],
               names=["column", "trans"])
    ez = make_ez(c3, translate=tr, reuse_grid=False)
    i = ez.flux_columns.index("flux_413b")
    assert ez.err_columns[i] == "err_413b"
    assert ez.f_numbers[i] == 413
    assert np.allclose(ez.efnu[:, i], 10.0)


def test_translate_self_mapping():
    """
    Columns literally named F<n>/E<n> that the translate file also maps onto
    themselves are counted once (audit B13)
    """
    cat = make_catalog(5)
    rows = []
    for fn in FNUMS:
        rows += [(f"F{fn}", f"F{fn}"), (f"E{fn}", f"E{fn}")]

    tr = Table(rows=rows, names=["column", "trans"])
    ez = make_ez(cat, translate=tr)
    assert list(ez.f_numbers) == FNUMS
    assert ez.fnu.shape == (5, len(FNUMS))


###### Missing data and uncertainties (A9, A11a, A11c)

def test_set_sys_err_mask_and_tef_lnp():
    cat = make_catalog(5)
    cat["F18"][0] = -99.0
    cat["E18"][0] = -99.0
    cat["E411"][1] = -1.0  # negative uncertainty, valid flux
    cat["E412"][2] = 0.0  # zero uncertainty, valid flux
    ez = make_ez(cat, SYS_ERR=0.03, TEMP_ERR_A2=0.5, compute_tef_lnp=True)

    assert not ez.ok_data[0, 4]
    assert not ez.ok_data[1, 1]
    assert not ez.ok_data[2, 2]

    ez.param["SYS_ERR"] = 0.10
    ez.set_sys_err(positive=True)
    assert ez.efnu[0, 4] < 0
    assert ez.efnu[1, 1] < 0
    assert np.array_equal(ez.ok_data, ez.efnu > 0)
    assert np.array_equal(ez.tef_lnp, ez.compute_tef_lnp(in_place=False))

    ok = ez.ok_data
    expect = np.sqrt(ez.efnu_orig**2 + (0.1 * np.maximum(ez.fnu, 0)) ** 2)
    assert np.allclose(ez.efnu[ok], expect[ok])


def test_error_residuals_units():
    cat = make_catalog(20, efrac=0.01)
    ez = make_ez(cat, TEMP_ERR_A2=0.2, compute_tef_lnp=True)
    ez.zp = np.array([2.0, 1, 1, 1, 1, 1.0])
    ez.fit_catalog(n_proc=0, prior=False, verbose=False)
    r = np.abs(ez.fmodel - ez.fnu * ez.ext_redden * ez.zp)
    ez.error_residuals(verbose=False)
    upd = ez.error_residuals_update
    assert upd[:, 0].sum() > 0
    assert np.allclose((ez.efnu * ez.zp)[upd], r[upd], rtol=1e-5)
    assert np.array_equal(ez.tef_lnp, ez.compute_tef_lnp(in_place=False))


def test_magnitudes_missing():
    cat = make_catalog(3)
    for fn in FNUMS:
        f = np.array(cat[f"F{fn}"])
        e = np.array(cat[f"E{fn}"])
        cat[f"F{fn}"] = 23.9 - 2.5 * np.log10(f)
        cat[f"E{fn}"] = 2.5 / np.log(10) * e / f

    cat["F410"][0] = 99.0
    cat["E410"][0] = 1.0
    cat["F411"][0] = 25.0
    cat["E411"][0] = 99.0
    cat["F412"][0] = np.nan
    cat["F413"][0] = -99.0
    cat["E413"][0] = -99.0
    ez = make_ez(cat, MAGNITUDES="y")
    assert not np.any(ez.ok_data[0, :4])
    assert np.all(ez.ok_data[0, 4:])
    assert np.all(ez.ok_data[1:, :])
    assert np.allclose(ez.fnu[1, 0], 10 ** (-0.4 * (cat["F410"][1] - 23.9)),
                       rtol=1e-5)


def test_masked_columns():
    cat = make_catalog(3)
    cat["F18"] = MaskedColumn(cat["F18"], mask=[True, False, False])
    cat["E411"] = MaskedColumn(cat["E411"], mask=[False, True, False])
    ez = make_ez(cat)
    assert not ez.ok_data[0, 4]
    assert not ez.ok_data[1, 1]
    assert ez.ok_data.sum() == ez.NOBJ * ez.NFILT - 2


###### FIX_ZSPEC column (A11e)

def test_fix_zspec_column():
    cat = make_catalog(3)
    cat.rename_column("z_spec", "Z_SPEC")
    cat["Z_SPEC"] = [0.5, -1, 1.5]
    ez = make_ez(cat, FIX_ZSPEC="y")
    assert ez.fixed_cols["z_spec"] == "Z_SPEC"
    ez.fit_catalog(n_proc=0, prior=False, verbose=False)
    ez.fit_at_zbest(prior=False)
    assert ez.ZPHOT_AT_ZSPEC
    assert np.allclose(ez.zbest[[0, 2]], [0.5, 1.5])


def test_prior_beta_partial_width_params():
    cat = make_catalog(3)
    ez = make_ez(cat)
    ez.fit_catalog(n_proc=0, prior=False, verbose=False)
    p_default = ez.prior_beta()
    p_same = ez.prior_beta(width_params={"k": -5})
    assert np.allclose(p_default, p_same)


###### Zeropoints from residuals (A6)

def test_residuals_keeps_unmeasured_zeropoints(tmp_path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ez0 = make_ez(make_catalog(2))
    rng = np.random.default_rng(5)
    zs = rng.uniform(0.3, 2.5, 150)
    f = np.array([rng.uniform(0, 1, ez0.NTEMP) @ ez0.tempfilt(z) for z in zs])
    f = f / f[:, 3:4] * 2.0
    err = 0.03 * np.abs(f) + 0.01
    err[:, 0] = 50.0  # VIS useless, S/N << 3
    f = f + rng.normal(0, 1, f.shape) * err

    cat = Table()
    cat["id"] = np.arange(1, len(zs) + 1)
    cat["z_spec"] = zs
    for i, fn in enumerate(FNUMS):
        cat[f"F{fn}"] = f[:, i]
        cat[f"E{fn}"] = err[:, i]

    zpf = str(tmp_path / "zp.zeropoint")
    with open(zpf, "w") as fp:
        fp.write("F410 1.2\nF413 1.05\nF18 1.1\n")

    ez = make_ez(cat, SYS_ERR=0.03, zeropoint_file=zpf)
    zp0 = ez.zp.copy()
    ez.fit_catalog(n_proc=0, prior=False, verbose=False)
    fig = ez.residuals(update_zeropoints=True, ref_filter=413,
                       update_templates=False)
    plt.close(fig)

    # Unmeasured VIS and the reference filter keep their zeropoints
    assert np.isclose(ez.zp[0], 1.2)
    assert np.isclose(ez.zp[3], 1.05)

    # Measured bands are updated multiplicatively
    for j in [1, 2, 4, 5]:
        assert np.isclose(ez.zp[j], zp0[j] / ez.zp_delta[j])


###### fit_phoenix_stars (A2, A3, C10)

def _power_law_stars():
    w = np.logspace(3, 5.5, 3000)
    return [
        templates_module.Template(
            arrays=(w, (w / 1.0e4) ** a),
            name=f"pl_t{3000+i*100}_g5.0_z0.0",
            verbose=False,
        )
        for i, a in enumerate([-2.0, -1.0, 0.0])
    ]


def _star_chi2(ez, wht, data, k=0):
    num = (data * wht) @ ez.star_flux
    den = wht @ ez.star_flux**2
    tn = num / den
    return (((data - tn[:, k : k + 1] * ez.star_flux[:, k]) ** 2) * wht).sum(1)


def test_phoenix_stars_weights():
    """
    A2/C10a,b: single SYS_ERR on positive fluxes; C10d: DOF from used bands
    """
    cat = make_catalog(5, efrac=0.01)
    cat["F19"][2] = -0.5
    ez = make_ez(cat, SYS_ERR=0.03)
    ez.zp = np.array([1.0, 1.1, 1, 0.9, 1, 1])
    stars = _power_law_stars()

    res = ez.fit_phoenix_stars(stars=stars, wave_lim=[3000, 6.0e4])

    # Same weights as the galaxy fit without TEF: efnu already has SYS_ERR
    wht = ez.ok_data / (ez.efnu * ez.zp) ** 2
    chi2 = _star_chi2(ez, wht, ez.fnu * ez.zp)
    assert np.allclose(res["star_chi2"][:, 0], chi2, rtol=1e-4)
    assert np.allclose(res["star_min_chinu"], res["star_min_chi2"] / (6 - 1))

    # Explicit sys_err replaces SYS_ERR
    res2 = ez.fit_phoenix_stars(stars=stars, wave_lim=[3000, 6.0e4], sys_err=0.1)
    var = ez.efnu_orig**2 + (0.1 * np.maximum(ez.fnu, 0)) ** 2
    wht2 = ez.ok_data / var / ez.zp**2
    chi2 = _star_chi2(ez, wht2, ez.fnu * ez.zp)
    assert np.allclose(res2["star_chi2"][:, 0], chi2, rtol=1e-4)

    # Default wave_lim drops IRAC ch2
    res3 = ez.fit_phoenix_stars(stars=stars)
    assert np.allclose(res3["star_min_chinu"], res3["star_min_chi2"] / (5 - 1))


def test_phoenix_stars_filter_mask():
    """
    A3: filter_mask selects the filters to include
    """
    cat = make_catalog(5)
    ez = make_ez(cat)
    stars = _power_law_stars()
    wl = [3000, 6.0e4]
    r_all = ez.fit_phoenix_stars(stars=stars, wave_lim=wl)

    fm = np.ones(ez.NFILT, dtype=bool)
    fm[0] = False
    r_novis = ez.fit_phoenix_stars(stars=stars, wave_lim=wl, filter_mask=fm)
    assert not np.allclose(r_all["star_chi2"], r_novis["star_chi2"])

    wht = ez.ok_data / (ez.efnu * ez.zp) ** 2
    wht[:, 0] = 0
    chi2 = _star_chi2(ez, wht, ez.fnu * ez.zp)
    assert np.allclose(r_novis["star_chi2"][:, 0], chi2, rtol=1e-4)
    assert np.allclose(r_novis["star_min_chinu"],
                       r_novis["star_min_chi2"] / (5 - 1))

    # A band outside wave_lim is not re-included by filter_mask = False
    fm = np.ones(ez.NFILT, dtype=bool)
    fm[5] = False
    r_def = ez.fit_phoenix_stars(stars=stars)
    r_fm = ez.fit_phoenix_stars(stars=stars, filter_mask=fm)
    assert np.allclose(r_def["star_chi2"], r_fm["star_chi2"])


def test_phoenix_stars_gal_chi2_extcorr():
    """
    C10c: no galaxy fit -> NaN; C10e: data in fnu*ext_redden*zp space
    """
    cat = make_catalog(5)
    ez = make_ez(cat, MW_EBV=0.1, CAT_HAS_EXTCORR="y", reuse_grid=False)
    assert np.all(ez.ext_redden[:5] < 1)

    ez.fit_catalog(n_proc=0, prior=False, verbose=False)
    ez.fmodel[1, :] = 0.0  # pretend object 1 has no galaxy fit

    stars = _power_law_stars()
    res = ez.fit_phoenix_stars(stars=stars, wave_lim=[3000, 6.0e4],
                               apply_extcorr=True)

    scl = ez.ext_redden * ez.zp
    wht = ez.ok_data / (ez.efnu * scl) ** 2
    data = ez.fnu * scl
    assert np.allclose(res["star_chi2"][:, 0], _star_chi2(ez, wht, data),
                       rtol=1e-4)

    gal = ((data - ez.fmodel) ** 2 * wht).sum(1)
    assert np.isnan(res["star_gal_chi2"][1])
    has = np.arange(ez.NOBJ) != 1
    assert np.allclose(res["star_gal_chi2"][has], gal[has], rtol=1e-4)

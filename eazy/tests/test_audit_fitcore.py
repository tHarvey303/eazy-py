"""
Regression tests for the fitting-core audit fixes (audit part C):

- C1 / C11 / B12: edge redshifts (z_ml at the grid ends) are fit in both
  the python and numba paths, and redshifts outside the grid are skipped
  cleanly with sentinel outputs.
- C4 / C5: per-object seeding of the coefficient draws.
- C6: `PhotoZ.chi2_with_tef`.
- C7: numba NNLS is scale invariant (``RENORM_TEMPLATES = n``).
- C8: objects that were not fit have ``lnp = -inf``.
- C12a: ``N_MIN_COLORS``.
"""
import warnings

import numpy as np
import pytest

np.seterr(all="ignore")

numba = pytest.importorskip("numba")

from .. import photoz
from .test_numba_consistency import _build_photoz, HAS_DATA


@pytest.fixture(scope="module", autouse=True)
def _audit_fixes_on():
    """
    These tests check the audit fixes, which are optional (`eazy.fixes`)
    """
    from .. import fixes
    with fixes.audit_fixes(True):
        yield


pytestmark = pytest.mark.skipif(
    not HAS_DATA, reason="eazy-photoz data files not found"
)

UBVJ_TEST = [153, 154, 155, 161]


@pytest.fixture(scope="module")
def ez(tmp_path_factory):
    ez = _build_photoz(tmp_path_factory.mktemp("audit_fitcore"))
    ez.param.params["N_MIN_COLORS"] = 2
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ez.fit_catalog(use_numba=True, get_best_fit=True, verbose=False)
    return ez


def _has_chi2(ez):
    return (ez.chi2_fit != 0).sum(axis=1) > 0


def test_nnls_scale_invariant():
    """
    C7: _nnls_numba solutions scale with the units of A and b.
    """
    from scipy.optimize import nnls as scipy_nnls
    from ..numba_utils import _nnls_numba

    rng = np.random.default_rng(11)
    lam = np.linspace(0, 1, 10)
    for trial in range(30):
        A = np.array([np.exp(-(lam - c) ** 2 / 0.3) + 0.1
                      for c in rng.uniform(-0.5, 1.5, 8)]).T
        x_true = np.maximum(rng.normal(0, 1, 8), 0)
        b = A @ x_true + rng.normal(0, 0.01, 10)

        x1, r1 = _nnls_numba(A, b)
        x2, r2 = _nnls_numba(A * 1e-20, b)
        x3, r3 = _nnls_numba(A, b * 1e-20)
        x_sp, r_sp = scipy_nnls(A, b)

        assert np.all(x1 >= 0)
        assert np.isclose(r1, r_sp, rtol=1e-8, atol=1e-12)
        assert np.isclose(r2, r1, rtol=1e-8, atol=1e-12)
        assert np.isclose(r3 * 1e20, r1, rtol=1e-8, atol=1e-12)
        assert np.allclose(A @ (x2 * 1e-20), A @ x1, rtol=1e-6, atol=1e-10)
        assert np.allclose(A @ (x3 * 1e20), A @ x1, rtol=1e-6, atol=1e-10)


@pytest.mark.parametrize("renorm", [True, False])
def test_template_lsq_numba_units(renorm):
    """
    C7: template_lsq_numba matches scipy with template fluxes of order 1e-20
    and with RENORM_TEMPLATES on or off.
    """
    from ..numba_utils import template_lsq_numba

    rng = np.random.default_rng(3)
    lam = np.linspace(0, 1, 10)
    for trial in range(100):
        A = np.array([np.exp(-(lam - c) ** 2 / 0.3) + 0.1
                      for c in rng.uniform(-0.5, 1.5, 12)]) * 1e-20
        c_true = np.maximum(rng.normal(0, 1, 12), 0) * 1e20
        f = c_true @ A
        e = np.abs(f).max() / rng.uniform(3, 1e3) * np.ones(10)
        f = f + rng.normal(size=10) * e
        TEF = np.zeros(10)
        zp = np.ones(10)

        c2p, _, _, _ = photoz.template_lsq(f, e, A, TEF, zp, 0, "nnls",
                                           renorm, 1)
        c2n, _, _ = template_lsq_numba(f, e, A, TEF, zp, renorm, 1.0)
        assert np.abs(c2n - c2p) < 1e-9 * max(c2p, 1), f"trial {trial}"


def test_unfitted_lnp(ez):
    """
    C8: objects that were not fit have lnp = -inf, zml = -1, zml_edge = 0;
    fitted objects have finite, normalised lnp.
    """
    has_chi2 = _has_chi2(ez)
    assert (~has_chi2).sum() >= 2        # all-missing and 1-band objects
    assert np.all(np.isneginf(ez.lnp[~has_chi2, :]))
    assert np.all(ez.zml[~has_chi2] == -1)
    assert np.all(ez.zml_edge[~has_chi2] == 0)

    pz = np.exp(ez.lnp[has_chi2, :].astype(float))
    norm = pz.dot(ez.trdz)
    assert np.allclose(norm, 1, rtol=1e-3)

    # PIT and percentiles cope with the -inf rows
    pit = ez.PIT(np.full(ez.NOBJ, 1.0))
    assert np.all(pit[~has_chi2] == 0)
    zlim = ez.pz_percentiles([16, 50, 84])
    assert np.all(zlim[~has_chi2] == 0)
    assert np.all(np.isfinite(zlim))


def test_n_min_colors(ez):
    """
    C12a: N_MIN_COLORS sets the minimum number of valid bands, identically
    in the python and numba paths.
    """
    # Object 2 has exactly 2 valid bands
    assert _has_chi2(ez)[2]

    from ..numba_utils import fit_by_redshift_dispatcher

    fnu_corr = ez.fnu * ez.ext_redden * ez.zp
    efnu_corr = ez.efnu * ez.ext_redden * ez.zp
    missing = ez.fnu < ez.param["NOT_OBS_THRESHOLD"]
    efnu_corr[missing] = ez.param["NOT_OBS_THRESHOLD"] - 9.0

    z = 1.0
    A = ez.tempfilt(z)
    TEFz = ez.TEF(z)
    nvalid = (efnu_corr > 0).sum(axis=1)
    for nmin in [2, 3, 6]:
        _, chi2_py, _ = photoz.fit_by_redshift(
            0, z, A, fnu_corr, efnu_corr, TEFz, ez.zp, 0, "nnls", True, 1.0,
            n_min_colors=nmin)
        chi2_nb, _ = fit_by_redshift_dispatcher(
            "numba_nnls", A, fnu_corr, efnu_corr, TEFz, ez.zp, True, 1.0,
            n_min_colors=nmin)
        assert np.all((chi2_py == 0) == (chi2_nb == 0))
        assert np.all(chi2_py[nvalid < nmin] == 0)
        assert np.all(chi2_py[nvalid >= nmin] != 0)

    assert ez.n_min_colors == 2


def test_chi2_with_tef(ez):
    """
    C6: chi2_with_tef is the chi2-like quantity behind lnp.
    """
    has_chi2 = _has_chi2(ez)
    c2t = ez.chi2_with_tef
    expected = (ez.chi2_fit.astype(float) - 2 * ez.tef_lnp.astype(float))
    assert np.allclose(c2t[has_chi2], expected[has_chi2])
    assert np.all(c2t[~has_chi2] == 0)

    # Without prior and wavelength clipping, lnp = -chi2_with_tef/2 + const
    has, lnp, _ = ez.compute_lnp(prior=False, clip_wavelength=None,
                                 in_place=False)
    assert lnp.dtype == np.float64
    d = lnp + c2t[has] / 2
    assert np.allclose(d - d[:, :1], 0, atol=1e-6 * np.abs(c2t[has]).max())


def _set_edge_chi2(ez):
    """
    Overwrite chi2_fit of objects 10-13 so that lnp peaks at the first or last
    grid point, and refit at zml.
    """
    zg = ez.zgrid
    chi2 = np.array(ez.chi2_fit, dtype=float)
    for k in [10, 11]:
        chi2[k] = 5 + (zg - zg[0]) ** 2 / 0.5 ** 2 + 2 * ez.tef_lnp[k]
    for k in [12, 13]:
        chi2[k] = 5 + (zg - zg[-1]) ** 2 / 0.5 ** 2 + 2 * ez.tef_lnp[k]
    ez.chi2_fit = chi2.astype(ez.ARRAY_DTYPE)
    ez.evaluate_zml(prior=False, beta_prior=False)


@pytest.fixture(scope="module")
def edge_state(ez):
    _set_edge_chi2(ez)
    return ez


def test_edge_zml(edge_state):
    """
    C1: edge maxima give z_ml = zgrid[0] / zgrid[-1] with zml_edge = -/+1,
    and finite percentiles.
    """
    ez = edge_state
    zg = ez.zgrid
    assert np.all(ez.zml[[10, 11]] == zg[0])
    assert np.all(ez.zml[[12, 13]] == zg[-1])
    assert np.all(ez.zml_edge[[10, 11]] == -1)
    assert np.all(ez.zml_edge[[12, 13]] == 1)

    interior = _has_chi2(ez) & (ez.zml_edge == 0)
    assert np.all(ez.zml[interior] > zg[0])
    assert np.all(ez.zml[interior] < zg[-1])

    zlim = ez.pz_percentiles([16, 50, 84])
    assert np.all(zlim[[10, 11, 12, 13]] > 0)
    assert np.all(np.diff(zlim[[10, 11, 12, 13]], axis=1) >= 0)


def test_flat_chi2_no_zml(ez):
    """
    C1 follow-up: an object whose chi2 is the same at every redshift (zero
    model everywhere, e.g. S/N <= 0 in all bands) has no z_ml and no
    percentiles, rather than an edge z_ml with percentiles of the prior.
    """
    chi2_orig = ez.chi2_fit.copy()
    try:
        chi2 = np.array(ez.chi2_fit)
        k = 14
        chi2[k] = 37.
        ez.chi2_fit = chi2.astype(ez.ARRAY_DTYPE)
        ez.evaluate_zml(prior=False, beta_prior=False)

        assert not ez.has_zinfo[k]
        assert ez.zml[k] == -1
        assert ez.zml_edge[k] == 0
        assert np.all(ez.pz_percentiles([16, 50, 84])[k] == 0)

        fitted = _has_chi2(ez)
        fitted[k] = False
        assert np.all(ez.has_zinfo[fitted] | (np.ptp(chi2[fitted], axis=1) == 0))
    finally:
        ez.chi2_fit = chi2_orig
        ez.evaluate_zml(prior=False, beta_prior=False)


def test_edge_fit_at_zbest(edge_state):
    """
    C1 / C11: python and numba fit_at_zbest and rest-frame fluxes both fit
    objects at the edge redshifts and agree.
    """
    ez = edge_state
    edge = [10, 11, 12, 13]

    out = {}
    for un in [False, True]:
        ez.fit_at_zbest(get_err=True, use_numba=un, n_proc=0,
                        recompute_zml=False)
        out[un] = dict(chi2=ez.chi2_best.copy(), fmodel=ez.fmodel.copy(),
                       coeffs=ez.coeffs_best.copy())

    for un in [False, True]:
        assert np.all(out[un]["chi2"][edge] > 0)
        assert np.all(np.isfinite(out[un]["fmodel"][edge]))
        assert np.all(out[un]["coeffs"][edge].sum(axis=1) > 0)

    assert np.allclose(out[False]["chi2"][edge], out[True]["chi2"][edge],
                       rtol=1e-4)

    # rest-frame fluxes at the edges, both branches
    fr = {}
    for un in [False, True]:
        _, _, fr[un] = ez.rest_frame_fluxes(f_numbers=UBVJ_TEST,
                                            simple=False, use_numba=un,
                                            n_proc=0, verbose=0,
                                            ndraws=2000)
    for un in [False, True]:
        assert np.all(np.isfinite(fr[un][edge, :, :]))
        assert np.all(fr[un][edge, :, 2] != 0)

    # python p50 is sampled (2000 draws), numba is analytic
    sigma = (fr[True][edge, :, 3] - fr[True][edge, :, 1]) / 2.0
    d50 = np.abs(fr[True][edge, :, 2] - fr[False][edge, :, 2])
    tol = 6 * 1.25 * sigma / np.sqrt(2000) + 1e-4 * np.abs(fr[True][edge, :, 2])
    assert np.all(d50 <= tol)


def test_fit_at_zbest_outside_grid(ez):
    """
    B12: user redshifts outside [zgrid[0], zgrid[-1]] are skipped with
    sentinel outputs (no NaN model fluxes), in both paths.
    """
    zg = ez.zgrid
    zuser = np.full(ez.NOBJ, 1.5)
    zuser[20] = zg[-1] + 0.5
    zuser[21] = zg[0] / 2
    zuser[22] = np.nan
    zuser[23] = zg[-1]
    zuser[24] = zg[0]

    for un in [False, True]:
        # Fill with non-sentinel values first
        ez.fit_at_zbest(zbest=np.full(ez.NOBJ, 1.0), get_err=True,
                        use_numba=un, n_proc=0)
        ez.fit_at_zbest(zbest=zuser, get_err=True, use_numba=un, n_proc=0)
        assert np.all(np.isfinite(ez.fmodel))
        for k in [20, 21, 22]:
            assert ez.chi2_best[k] == -1
            assert np.all(ez.coeffs_best[k] == 0)
            assert np.all(ez.fmodel[k] == 0)
            assert np.all(ez.coeffs_draws[k] == 0)
        for k in [23, 24]:
            assert ez.chi2_best[k] > 0

    # Restore zml state
    ez.fit_at_zbest(zbest=None, use_numba=True, n_proc=0)


def test_efmodel_failed_draws(ez):
    """
    C11: efmodel = -1 for objects whose draws can't be generated (invalid
    fit), in both paths.
    """
    zuser = np.full(ez.NOBJ, 1.5)
    res = {}
    for un in [False, True]:
        ez.fit_at_zbest(zbest=zuser, get_err=True, use_numba=un, n_proc=0)
        res[un] = ez.efmodel.copy()

    # Object 0 has no valid data: invalid fit at any z
    for un in [False, True]:
        assert np.all(res[un][0] == -1)

    assert np.all((res[False] == -1) == (res[True] == -1))
    ez.fit_at_zbest(zbest=None, use_numba=True, n_proc=0)


@pytest.mark.parametrize("use_numba", [False, True])
def test_draws_reproducible(ez, use_numba):
    """
    C4 / C5: coefficient draws depend only on (random_seed, object index):
    identical with a selection, with multiprocessing and on repeat calls.
    """
    ez.fit_at_zbest(get_err=True, use_numba=use_numba, n_proc=0)
    d_all = ez.coeffs_draws.copy()
    assert np.abs(d_all).sum() > 0

    sel = np.ones(ez.NOBJ, dtype=bool)
    sel[5:9] = False
    ez.coeffs_draws[:] = 0
    ez.fit_at_zbest(get_err=True, use_numba=use_numba, n_proc=0,
                    selection=sel)
    assert np.array_equal(ez.coeffs_draws[sel], d_all[sel])

    for rep in range(2):
        ez.coeffs_draws[:] = 0
        ez.fit_at_zbest(get_err=True, use_numba=use_numba, n_proc=2,
                        par_skip=20)
        assert np.array_equal(ez.coeffs_draws, d_all)

    # A different seed changes them
    seed0 = ez.random_seed
    ez.random_seed = seed0 + 1
    ez.fit_at_zbest(get_err=True, use_numba=use_numba, n_proc=0)
    assert not np.array_equal(ez.coeffs_draws, d_all)
    ez.random_seed = seed0


def test_rest_frame_draws_reproducible(ez):
    """
    C4: python rest-frame flux percentiles (sampled) do not depend on
    batching.
    """
    ez.fit_at_zbest(zbest=None, use_numba=True, n_proc=0)
    kw = dict(f_numbers=UBVJ_TEST, simple=False, use_numba=False,
              ndraws=50, verbose=0)
    _, _, f1 = ez.rest_frame_fluxes(n_proc=0, **kw)
    _, _, f2 = ez.rest_frame_fluxes(n_proc=2, par_skip=20, **kw)
    assert np.array_equal(f1, f2)


def test_parabola_bracketed(ez):
    """
    get_maxlnp_redshift: zml is finite and lies within the grid points
    bracketing the maximum, including plateaus (ties).
    """
    rng = np.random.default_rng(5)
    zg = ez.zgrid
    chi2_save = ez.chi2_fit.copy()
    try:
        chi2 = rng.uniform(10, 20, ez.chi2_fit.shape)
        # plateaus of equal minima
        for k in range(0, ez.NOBJ, 3):
            i = rng.integers(2, ez.NZ - 4)
            chi2[k, i:i + 3] = 1.0
        chi2 += 2 * ez.tef_lnp
        ez.chi2_fit = chi2.astype(ez.ARRAY_DTYPE)
        ez.evaluate_zml(prior=False)
        izmax = np.argmax(ez.lnp, axis=1)
        lo = zg[np.maximum(izmax - 1, 0)]
        hi = zg[np.minimum(izmax + 1, ez.NZ - 1)]
        assert np.all(np.isfinite(ez.zml))
        assert np.all((ez.zml >= lo) & (ez.zml <= hi))
    finally:
        ez.chi2_fit = chi2_save
        ez.evaluate_zml(prior=False)


def test_standard_output_columns(ez, tmp_path):
    """
    C1 / C12e: z_ml_edge column; unfitted objects get consistent blank
    values for the parameters and their percentiles.
    """
    import astropy.units as u

    ez.param.params["MAIN_OUTPUT_FILE"] = str(tmp_path / "audit_fitcore")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        tab, _ = ez.standard_output(
            UBVJ=UBVJ_TEST, extra_rf_filters=[], absmag_filters=[],
            save_fits=0, get_err=True, use_numba=True, n_proc=0,
            template_fnu_units=(1 * u.solLum / u.Hz))

    assert "z_ml_edge" in tab.colnames
    has_chi2 = _has_chi2(ez)
    assert np.all(tab["z_ml"][~has_chi2] == -1)
    assert np.all(tab["z_ml_edge"][~has_chi2] == 0)
    # -inf lnp rows don't propagate NaN into the risk columns
    assert np.all(np.isfinite(tab["min_risk"]))
    assert np.all(np.isfinite(tab["z500"]))

    for col in ["mass", "sfr"]:
        if col + "_p" not in tab.colnames:
            continue
        blank = np.asarray(tab[col]) == -9e29
        pblank = np.all(np.asarray(tab[col + "_p"]) == -9e29, axis=1)
        assert np.all(blank[~has_chi2])
        assert np.all(pblank[~has_chi2])

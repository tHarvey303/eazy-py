"""
Tests of the `eazy.fixes` switch between upstream eazy-py and the audit fixes
"""
import numpy as np
import pytest

from .. import fixes
from .. import filters
from .. import templates
from .. import igm as igm_module
from .. import param


def test_default_is_upstream():
    assert fixes.AUDIT_FIXES is False
    assert fixes.enabled() is False
    assert fixes.enabled(True) is True
    assert fixes.enabled('y') is True
    assert fixes.enabled('n') is False


def test_context_manager():
    with fixes.audit_fixes(True):
        assert fixes.enabled()

    assert not fixes.enabled()


def test_from_param():
    p = param.EazyParam(None, verbose=False)
    assert fixes.from_param(p) is False

    p.params['AUDIT_FIXES'] = 'y'
    assert fixes.from_param(p) is True

    with fixes.audit_fixes(True):
        assert fixes.from_param({}) is True
        assert fixes.from_param({'audit_fixes': 'n'}) is False


def test_objects_store_setting():
    """
    Objects pickled to worker processes keep the setting at creation
    """
    with fixes.audit_fixes(True):
        igm = igm_module.Asada24()
        templ = templates.Template(arrays=(np.arange(1000., 2.e4, 10),
                                           np.ones(1900)))

    assert igm.audit_fixes
    assert templ.audit_fixes
    assert templ.igm.audit_fixes

    templ0 = templates.Template(arrays=(np.arange(1000., 2.e4, 10),
                                        np.ones(1900)))
    assert not templ0.audit_fixes
    assert not templ0.igm.audit_fixes

    # Upstream shares one default Redden instance
    templ1 = templates.Template(arrays=(np.arange(1000., 2.e4, 10),
                                        np.ones(1900)))
    assert templ0.redfunc is templ1.redfunc
    assert templ.redfunc is not templ0.redfunc


def test_igm_speed_of_light():
    z = 7.
    lam = np.linspace(1100, 1400, 64)*(1+z)
    up = igm_module.Asada24(audit_fixes=False).full_IGM(z, lam)
    fix = igm_module.Asada24(audit_fixes=True).full_IGM(z, lam)
    assert not np.allclose(up, fix, rtol=0, atol=0)
    assert np.allclose(up, fix, rtol=0, atol=0.1)


def test_numba_nnls_switch():
    numba = pytest.importorskip("numba")
    from ..numba_utils import _nnls_numba, _nnls_numba_legacy

    rng = np.random.default_rng(1)
    A = rng.uniform(0, 1, (20, 5))
    b = A.dot(np.array([1., 0., 2., 0.5, 0.]))

    x1, _ = _nnls_numba(A, b)
    x0, _ = _nnls_numba_legacy(A, b)
    assert np.allclose(x0, x1, atol=1e-8)

    # Units of order 1e-20: the legacy solver doesn't enter the active set
    x0s, _ = _nnls_numba_legacy(A*1e-20, b*1e-20)
    x1s, _ = _nnls_numba(A*1e-20, b*1e-20)
    assert np.all(x0s == 0)
    assert np.allclose(x1s, x1, atol=1e-8)

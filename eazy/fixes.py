"""
Switch between the upstream eazy-py behaviour and the audit bug fixes.

The December 2026 audit (commits tagged "audit A*/B*/C*") fixed a number of
bugs in the upstream code.  These fixes are *optional*: by default eazy-py
reproduces the upstream (gbrammer/eazy-py) results exactly, bugs included,
and the fixes are switched on with either

- the ``AUDIT_FIXES`` parameter of a `~eazy.photoz.PhotoZ` run
  (``params={'AUDIT_FIXES': 'y'}`` or ``AUDIT_FIXES y`` in the param file),
  which applies to that object only, or

- the module default here, ``eazy.fixes.AUDIT_FIXES = True``, which applies
  to every run without an explicit ``AUDIT_FIXES`` parameter and to the
  lower-level objects (`~eazy.templates.Template`, `~eazy.igm.Asada24`,
  `~eazy.filters.FilterDefinition`, `~eazy.photoz.TemplateGrid`, ...)
  created outside of a `~eazy.photoz.PhotoZ` object.

Objects that are pickled to worker processes (templates, IGM models,
template grids) store the setting at creation (``audit_fixes`` attribute),
so the choice does not depend on the state of this module in the workers.

Examples
--------
>>> import eazy.fixes
>>> eazy.fixes.AUDIT_FIXES = True            # global default

>>> with eazy.fixes.audit_fixes(True):        # temporarily
...     templ = eazy.templates.Template(...)

"""
from contextlib import contextmanager

__all__ = ["AUDIT_FIXES", "enabled", "audit_fixes", "from_param"]

#: Module default: False reproduces upstream eazy-py, True applies the fixes
AUDIT_FIXES = False

TRUE_VALUES = [True, 1, "1", "True", "TRUE", "true", "y", "yes", "Y", "Yes"]


def _as_bool(value):
    if isinstance(value, bytes):
        value = value.decode("utf-8")

    if isinstance(value, str):
        return value.strip() in TRUE_VALUES

    return bool(value)


def enabled(value=None):
    """
    Resolve the fix switch

    Parameters
    ----------
    value : None, bool, str
        Explicit setting.  If None, use the module default `AUDIT_FIXES`.

    Returns
    -------
    enabled : bool
    """
    if value is None:
        return bool(AUDIT_FIXES)

    return _as_bool(value)


def from_param(param):
    """
    Fix switch for an `~eazy.param.EazyParam` object: the ``AUDIT_FIXES``
    parameter if set (any case), otherwise the module default
    """
    params = getattr(param, "params", param)
    if "AUDIT_FIXES" in params:
        return _as_bool(params["AUDIT_FIXES"])

    for k in params:
        if str(k).upper() == "AUDIT_FIXES":
            return _as_bool(params[k])

    return bool(AUDIT_FIXES)


@contextmanager
def audit_fixes(value=True):
    """
    Context manager that sets the module default `AUDIT_FIXES` temporarily
    """
    global AUDIT_FIXES
    orig = AUDIT_FIXES
    AUDIT_FIXES = enabled(value)
    try:
        yield AUDIT_FIXES
    finally:
        AUDIT_FIXES = orig

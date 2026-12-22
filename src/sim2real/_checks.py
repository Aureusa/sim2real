"""Input checks shared by all modules: catch the mistakes that would otherwise give a wrong image without an error."""
from __future__ import annotations

import astropy.units as u
import numpy as np


def as_array(value, name, *, finite=True, min_ndim=0):
    """
    ``value`` as a float64 array.

    Rejects what NumPy would silently get wrong: quantities (the unit would be dropped), masked arrays (the mask would be
    dropped) and, with ``finite``, NaN or infinite values (one of them spreads over the whole image in an FFT).
    """
    if isinstance(value, u.Quantity):
        raise TypeError(f"{name} must be plain numbers in the documented unit, not a Quantity; use .to_value(unit)")
    if np.ma.is_masked(value):
        raise ValueError(f"{name} has masked values; fill them first, e.g. with .filled(0)")
    value = np.asarray(value, dtype=np.float64)
    if value.ndim < min_ndim:
        raise ValueError(f"{name} needs at least {min_ndim} dimensions, got shape {value.shape}")
    if finite and not np.all(np.isfinite(value)):
        raise ValueError(f"{name} has NaN or infinite values; replace them first")
    return value

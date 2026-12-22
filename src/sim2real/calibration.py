r"""
Flux calibration: from the units of a simulation to the counts of a detector or mosaic.

The steps are separate functions, because simulations store their images in different units. Start at the one that
fits your data. For an image :math:`I` in absolute maggies per area, all three apply:

.. math::

    C = \underbrace{I\,a^2}_{\text{per pixel}}\;
        \underbrace{10^{-0.4\,\mathrm{DM}(z)}\,(1+z)}_{\text{absolute}\,\to\,\text{apparent}}\;
        \underbrace{10^{\,0.4\,\mathrm{ZP}}}_{\text{maggies}\,\to\,\text{counts}},
    \qquad \mathrm{DM}(z) = 5\log_{10}\frac{D_L(z)}{10\,\mathrm{pc}}

One maggie is the flux of a source with magnitude 0, so :math:`m = -2.5\log_{10}(\text{maggies})`.

**The factor (1+z).** Flux and luminosity *per unit frequency* are related by (Hogg et al. 2002, Eq. 6)

.. math::

    f_\nu(\nu_o) = (1+z)\,\frac{L_\nu(\nu_e)}{4\pi D_L^2}, \qquad \nu_e = (1+z)\,\nu_o ,

because an observed band of width :math:`\Delta\nu` collects light emitted over the wider range
:math:`(1+z)\Delta\nu`. Some simulation products already
contain it. Applying it twice, or not at all, is an error of :math:`2.5\log_{10}(1+z)` mag (0.75 mag at z = 1), so
:func:`absolute_to_apparent` makes you say which case you have.

**Surface-brightness dimming** needs no extra term. A pixel of fixed physical size covers the solid angle
:math:`a^2/D_A^2` and :math:`D_L=(1+z)^2D_A` (Hogg 1999), so the counts per solid angle fall as :math:`(1+z)^{-3}`
(:math:`(1+z)^{-4}` for bolometric light) by themselves.

References: Oke & Gunn 1983, ApJ 266, 713 (AB system); Hogg 1999, arXiv:astro-ph/9905116; Hogg et al. 2002,
arXiv:astro-ph/0210394.
"""
from __future__ import annotations

import numpy as np

from ._checks import as_array
from .geometry import check_redshift


def surface_brightness_to_flux(image, pixel_area):
    """
    Flux per pixel, ``image * pixel_area``.

    :param image: Flux per unit area (of the galaxy, or of the sky).
    :param pixel_area: Area of one *simulation* pixel in the unit the image is "per", a plain number: ``0.0002**2`` for
        200 pc pixels and an image per Mpc^2.
    :return: float64 array.
    """
    return as_array(image, "image") * float(as_array(pixel_area, "pixel_area"))


def absolute_to_apparent(flux, z, cosmology, *, apply_bandwidth_factor):
    """
    Apparent flux from an absolute flux, i.e. the flux at 10 pc *in the redshifted band*: the rest-frame light emitted at
    ``(1 + z)`` times the observed frequency, which is what lands in the filter. An ordinary rest-frame absolute magnitude
    is something else and still needs a K-correction.

    :param flux: Absolute flux, linear units (e.g. maggies).
    :param z: Redshift, > 0.
    :param cosmology: astropy cosmology, the one of the simulation.
    :param apply_bandwidth_factor: ``True`` multiplies by ``(1 + z)``; ``False`` if the input already contains that
        factor. No default on purpose, see the module docstring.
    :return: float64 array in the units of ``flux``.
    """
    z = check_redshift(z)
    apparent = as_array(flux, "flux") * 10 ** (-0.4 * cosmology.distmod(z).value)
    return apparent * (1 + z) if apply_bandwidth_factor else apparent


def maggies_to_counts(maggies, zeropoint):
    """Image counts, ``maggies * 10^(0.4 ZP)``, so that ``m = ZP - 2.5 log10(counts)``."""
    return as_array(maggies, "maggies") * 10 ** (0.4 * zeropoint)


def counts_to_magnitude(counts, zeropoint):
    """Magnitude of a total flux, ``ZP - 2.5 log10(counts)``; ``inf`` where the counts are not positive."""
    counts = as_array(counts, "counts")
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(counts > 0, zeropoint - 2.5 * np.log10(counts), np.inf)[()]

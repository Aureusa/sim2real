r"""
Photon (Poisson) noise of the galaxy, optionally correlated between neighbouring pixels.

With the gain g (detected electrons per image unit), a pixel of noiseless flux M has the expected count :math:`\lambda = gM`, and

.. math::

    N = M + k * n, \qquad n = \frac{\mathrm{Poisson}(\lambda) - \lambda}{g}, \qquad
    \lambda = g\,\max(M, 0), \qquad \mathrm{Var}(n) = \frac{M}{g} .

Only the galaxy's own noise is added here; a real sky patch brings the noise of the sky and the detector.

**Correlation.** Stacking and resampling exposures spreads each photon over several mosaic pixels, so mosaic noise is
smooth (Casertano et al. 2000, appendix; Fruchter & Hook 2002). The kernel k reproduces that. Its normalisation decides
which variance is kept:

==============  =====================  ==============================  ====================================
mode            condition              variance per pixel              variance of a large aperture's flux f
==============  =====================  ==============================  ====================================
``"aperture"``  :math:`\sum k = 1`     :math:`(M/g)\sum k^2` (lower)   :math:`f/g`
``"variance"``  :math:`\sum k^2 = 1`   :math:`M/g`                     :math:`(f/g)\,(\sum k)^2` (higher)
==============  =====================  ==============================  ====================================

This holds where M changes little over the size of the kernel. Resampling conserves flux, so ``"aperture"`` is what happens to photons in a mosaic, and it is the right choice if the
gain was measured from aperture fluxes.

References: Casertano et al. 2000, AJ 120, 2747; Fruchter & Hook 2002, PASP 114, 144.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage

from ._checks import as_array

KERNEL_NORMS = ("aperture", "variance")


def as_rng(rng):
    """
    The random generator to draw from. ``None`` or an int make a new :class:`numpy.random.Generator`; a ``Generator``
    or a legacy ``RandomState`` is used, and advanced, as it is. NumPy's global state is never touched.
    """
    return rng if isinstance(rng, np.random.RandomState) else np.random.default_rng(rng)


def per_channel(value, shape, name):
    """A scalar unchanged, or one value per channel as an array that broadcasts over an image of ``shape``."""
    value = as_array(value, name)
    if value.ndim == 0:
        return float(value)
    channels = tuple(shape)[:-2]
    try:
        fits = np.broadcast_shapes(value.shape, channels) == channels
    except ValueError:
        fits = False
    if not fits:
        raise ValueError(f"{name} of shape {value.shape} does not fit the channels of an image of shape {shape}")
    return value[..., None, None]


def normalise_correlation_kernel(kernel, mode="aperture"):
    """Scale a 2D kernel to unit sum (``"aperture"``) or unit sum of squares (``"variance"``), see the module."""
    kernel = as_array(kernel, "the correlation kernel")
    if kernel.ndim != 2:
        raise ValueError(f"the correlation kernel must be 2D, got shape {kernel.shape}")
    if mode == "aperture":
        norm = kernel.sum()
    elif mode == "variance":
        norm = np.sqrt((kernel ** 2).sum())
    else:
        raise ValueError(f"mode must be one of {KERNEL_NORMS}, got {mode!r}")
    if norm <= 0:
        raise ValueError("the correlation kernel must have a positive norm")
    return kernel / norm


def correlate_noise(noise, kernel):
    """
    Convolve (..., H, W) noise with a 2D kernel, used as given.

    The edges are mirrored. Mirrored noise adds up coherently, so within half a kernel of the edge the variance is too
    high (about a factor 2). Make the noise larger than needed and cut the border off if that matters.
    """
    noise = np.asarray(noise, dtype=np.float64)
    return ndimage.convolve(noise, np.reshape(kernel, (1,) * (noise.ndim - 2) + np.shape(kernel)), mode="reflect")


def add_photon_noise(image, gain, rng=None, correlation_kernel=None, kernel_norm="aperture"):
    """
    Add photon noise to a noiseless image.

    Pixels <= 0 have no expected photons and make no noise of their own; nothing is clipped, so the noise has zero mean
    at every flux.

    :param image: (..., H, W) noiseless image, any linear unit.
    :param gain: Detected electrons per image unit, a number or one per channel.
    :param rng: Seed or generator, see :func:`as_rng`.
    :param correlation_kernel: 2D kernel of the noise correlation, e.g. from
        :func:`~sim2real.noise_estimation.power_spectrum_kernel`; ``None`` for independent pixels.
    :param kernel_norm: Normalisation applied to the kernel, ``"aperture"`` or ``"variance"``.
    :return: float64 array.
    """
    image, rng = as_array(image, "image", min_ndim=2), as_rng(rng)
    gain = per_channel(gain, image.shape, "gain")
    if np.any(np.asarray(gain) <= 0):
        raise ValueError(f"gain must be positive, got {gain}")

    def white(flux):
        expected = np.clip(flux, 0, None) * gain
        return (rng.poisson(expected) - expected) / gain

    noise = white(image)
    if correlation_kernel is None:
        return image + noise
    # The kernel also needs noise from just outside the frame: draw it for a mirrored continuation of the image.
    kernel = normalise_correlation_kernel(correlation_kernel, kernel_norm)
    (py, px), (ny, nx) = (n // 2 for n in kernel.shape), image.shape[-2:]
    frame = np.s_[..., py:py + ny, px:px + nx]
    wide = white(np.pad(image, [(0, 0)] * (image.ndim - 2) + [(py, py), (px, px)], mode="symmetric"))
    wide[frame] = noise
    return image + correlate_noise(wide, kernel)[frame]

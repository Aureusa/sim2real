r"""
PSF matching: bring images of the same object in several bands to one common PSF.

Colours are only meaningful if every band is equally blurred. For a source PSF s and a target PSF t the kernel K solves
:math:`s * K = t`. Dividing in Fourier space would blow up noise where :math:`\hat s \to 0`, so pypher (Boucaud et al.
2016) uses a Wiener filter that penalises roughness,

.. math::

    \hat K = \hat t\,\frac{\hat s^{*}}{|\hat s|^2 + \mu\,|\hat d|^2}, \qquad
    \hat s\,\hat K = \hat t\;\frac{|\hat s|^2}{|\hat s|^2 + \mu\,|\hat d|^2} ,

with :math:`\hat d` the transform of the Laplacian :math:`[[0,-1,0],[-1,4,-1],[0,-1,0]]` and :math:`\mu` the
regularisation. The second equation says what matching leaves behind: scales with :math:`|\hat s|^2 \lesssim \mu|\hat d|^2`
are smoothed away, so the result is slightly broader than the target. A smaller :math:`\mu` follows the target more
closely, but makes the kernel oscillate and amplifies noise. :func:`kernel_residual` measures the mismatch,

.. math::  r = \max|s * K - t| \,/\, \max t .

**Target.** By default the broadest PSF of the object (by :func:`~sim2real.psf.psf_size`); that band is left untouched.
Any other PSF can be given, e.g. a Gaussian a little broader than all bands, which is smooth and easy to reach.

References: Boucaud et al. 2016, A&A 596, A63 (arXiv:1609.02006); Aniano et al. 2011, PASP 123, 1218 (arXiv:1106.5065),
the window method of photutils.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Any

import numpy as np

from ._checks import as_array
from .psf import convolve, normalise_psf, psf_size

METHODS = ("pypher", "photutils")


@dataclass(frozen=True, eq=False)
class MatchedImages:
    """
    Result of :func:`match_psfs`.

    :param images: Band -> image at the target PSF.
    :param target: Name of the target band, or ``None`` if a target PSF was given.
    :param target_psf: The PSF all images now have, up to ``residuals``.
    :param kernels: Band -> kernel that was applied (the target band has none).
    :param residuals: Band -> :func:`kernel_residual` of that kernel.
    """

    images: dict
    target: Any
    target_psf: np.ndarray
    kernels: dict
    residuals: dict

    def stack(self, bands=None):
        """The images as one (C, H, W) array, in the order of ``bands`` (default: as given)."""
        return np.stack([self.images[b] for b in (self.images if bands is None else bands)])


def _on_common_grid(*psfs):
    """PSF stamps zero-padded to the same (largest) size, with their central pixels aligned."""
    psfs = [as_array(p, "the PSF") for p in psfs]
    for p in psfs:
        if p.ndim != 2 or p.shape[0] % 2 == 0 or p.shape[1] % 2 == 0:
            raise ValueError(f"PSF stamps must be 2D with odd sides and centred on the middle pixel, got {p.shape}")
    shape = np.max([p.shape for p in psfs], axis=0)
    return [np.pad(p, [((n - m) // 2,) * 2 for n, m in zip(shape, p.shape)]) for p in psfs]


def matching_kernel(source_psf, target_psf, method="pypher", regularisation=1e-4, normalise=True):
    """
    Kernel K with ``source_psf * K = target_psf``.

    :param source_psf: PSF of the sharper image, 2D, odd-sided, centred, on the image's pixels.
    :param target_psf: PSF to degrade to, on the same pixels; the two may differ in size.
    :param method: ``"pypher"`` (Wiener filter) or ``"photutils"`` (``create_matching_kernel`` with a split cosine bell
        window of fixed width; needs photutils). The window is not tuned to your PSFs, so check the residual.
    :param regularisation: The Wiener filter's mu; ignored by photutils.
    :param normalise: Scale both PSFs to unit sum first, so that the kernel keeps the flux. Switch it off only if the sums
        mean something, i.e. for real images with PSF stamps that hold the enclosed fraction of the flux; the kernel then
        also corrects the difference between the two fractions.
    :return: 2D kernel on the larger of the two grids.
    """
    source, target = _on_common_grid(source_psf, target_psf)
    if normalise:
        source, target = normalise_psf(source), normalise_psf(target)
    if method == "pypher":
        from pypher.pypher import homogenization_kernel
        return homogenization_kernel(target, source, reg_fact=regularisation)[0]
    if method == "photutils":
        try:
            from photutils.psf_matching import SplitCosineBellWindow, make_kernel  # photutils >= 3
            make = lambda s, t, window: make_kernel(s, t, window=window, regularization=0)  # noqa: E731
        except ImportError:
            from photutils.psf.matching import SplitCosineBellWindow, create_matching_kernel as make
        return make(source, target, window=SplitCosineBellWindow(alpha=0.3, beta=0.3))
    raise ValueError(f"method must be one of {METHODS}, got {method!r}")


def kernel_residual(source_psf, target_psf, kernel, normalise=True):
    """``max|source * K - target| / max(target)``: how well the kernel reproduces the target PSF. Use the same
    ``normalise`` as for the kernel."""
    source, target = _on_common_grid(source_psf, target_psf)
    if normalise:
        source, target = normalise_psf(source), normalise_psf(target)
    return float(np.abs(convolve(source, kernel) - target).max() / target.max())


def match_psfs(images, psfs, target=None, *, method="pypher", regularisation=1e-4, normalise=True,
               max_residual=0.05, dtype=np.float32):
    """
    Bring all bands of one object to a common PSF. Works on finished mocks (noise and sky included) as on real images.

    :param images: Band -> (H, W) image, all on the same pixels.
    :param psfs: Band -> 2D PSF of that image, on the same pixels.
    :param target: ``None`` for the broadest PSF among the bands of ``images``, a band name, or a 2D PSF.
    :param method, regularisation, normalise: See :func:`matching_kernel`.
    :param max_residual: Warn about kernels with a larger :func:`kernel_residual`; ``None`` to never warn.
    :param dtype: Type of the returned images.
    :return: :class:`MatchedImages`.
    """
    missing = [b for b in images if b not in psfs]
    if not images or missing:
        raise ValueError(f"need at least one image and a PSF for each; no PSF for {missing}")
    if target is None:
        target = max(images, key=lambda b: psf_size(psfs[b]))
    if np.ndim(target) == 0:  # a name
        if target not in psfs:
            raise ValueError(f"no PSF for the target band {target!r}")
        name, target_psf = target, np.asarray(psfs[target], dtype=np.float64)
    else:
        name, target_psf = None, np.asarray(target, dtype=np.float64)

    out, kernels, residuals = {}, {}, {}
    for band, image in images.items():
        if band == name:
            out[band] = np.array(image, dtype=dtype)
            continue
        kernels[band] = matching_kernel(psfs[band], target_psf, method, regularisation, normalise)
        residuals[band] = kernel_residual(psfs[band], target_psf, kernels[band], normalise)
        if max_residual is not None and residuals[band] > max_residual:
            warnings.warn(f"{band}: the matched PSF differs from the target by up to {residuals[band]:.1%} of its peak",
                          stacklevel=2)
        out[band] = convolve(image, kernels[band], boundary="reflect").astype(dtype)
    return MatchedImages(out, name, target_psf, kernels, residuals)

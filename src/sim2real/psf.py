r"""
Point spread functions: convolution, normalisation, size.

Blurring by the telescope is a convolution of each band with its own PSF, sampled on the image's pixels,

.. math::  (I * P)_{xy} = \sum_{uv} I_{x-u,\,y-v}\,P_{uv}, \qquad \textstyle\sum_{uv} P_{uv} = 1 ,

where the unit sum keeps the total flux.

**Size.** :func:`psf_size` gives the FWHM of the Gaussian with the same noise-equivalent area (King 1983),

.. math::

    A = \frac{(\sum P)^2}{\sum P^2}\,\theta^2, \qquad A_{\rm Gauss} = 4\pi\sigma^2
    \;\Rightarrow\; \mathrm{FWHM} = 2\sqrt{2\ln 2}\,\sqrt{\frac{A}{4\pi}} .

It uses the whole stamp, so unlike a half-maximum width it includes the wings and is not limited to whole pixels.

Reference: King 1983, PASP 95, 163 (noise-equivalent area).
"""
from __future__ import annotations

import numpy as np
from scipy.signal import convolve2d, fftconvolve

from ._checks import as_array

FWHM_PER_SIGMA = 2.0 * np.sqrt(2.0 * np.log(2.0))
BOUNDARIES = ("zero", "full", "reflect")
METHODS = ("direct", "fft")


def normalise_psf(psf):
    """Scale each (..., h, w) PSF to unit sum."""
    psf = as_array(psf, "the PSF", min_ndim=2)
    total = psf.sum(axis=(-2, -1), keepdims=True)
    if np.any(total <= 0):
        raise ValueError("a PSF must have a positive sum to be normalised")
    return psf / total


def convolve(image, kernel, boundary="zero", method="fft"):
    """
    Convolve the last two axes of an image with a PSF or any other kernel. Channels are never mixed.

    :param image: (..., H, W) array.
    :param kernel: (h, w) for all channels, or with leading axes that broadcast against the image's, e.g. (C, h, w) for
        a (C, H, W) or (B, C, H, W) image. The sides must be odd: an even kernel would shift the image by half a pixel.
    :param boundary: What lies outside the image, and which part is returned.
        ``"zero"``: nothing outside, same size returned; light spread over the edge is lost.
        ``"full"``: nothing outside, but the image grows by ``h - 1``, ``w - 1`` pixels so that no light is lost.
        ``"reflect"``: mirrored image outside, same size; for images that go on beyond the frame, such as sky.
    :param method: ``"fft"``, or ``"direct"`` for the plain sum: slow for large kernels, and equal to rounding error.
    :return: float64 array.
    """
    if boundary not in BOUNDARIES:
        raise ValueError(f"boundary must be one of {BOUNDARIES}, got {boundary!r}")
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}, got {method!r}")
    image, kernel = as_array(image, "image", min_ndim=2), as_array(kernel, "kernel", min_ndim=2)
    if kernel.shape[-2] % 2 == 0 or kernel.shape[-1] % 2 == 0:
        raise ValueError(f"the kernel must have odd sides, or it shifts the image, got {kernel.shape}")
    channels = image.shape[:-2]
    try:
        kernels = np.broadcast_to(kernel, channels + kernel.shape[-2:])
    except ValueError:
        raise ValueError(f"kernel of shape {kernel.shape} does not fit an image of shape {image.shape}") from None

    run = convolve2d if method == "direct" else fftconvolve
    (h, w), (ny, nx) = kernel.shape[-2:], image.shape[-2:]
    py, px = h // 2, w // 2
    if boundary == "reflect":
        image = np.pad(image, [(0, 0)] * len(channels) + [(py, py), (px, px)], mode="reflect")
    grow = (h - 1, w - 1) if boundary == "full" else (0, 0)
    out = np.empty(channels + (image.shape[-2] + grow[0], image.shape[-1] + grow[1]))
    for c in np.ndindex(channels):
        out[c] = run(image[c], kernels[c], mode="full" if boundary == "full" else "same")
    return out[..., py:py + ny, px:px + nx] if boundary == "reflect" else out


def psf_size(psf, pixel_scale=1.0):
    """FWHM of the Gaussian with the noise-equivalent area of one 2D PSF, in units of ``pixel_scale`` (e.g. 0.1 for arcsec)."""
    if np.ndim(psf) != 2:
        raise ValueError(f"psf_size takes one 2D PSF, got shape {np.shape(psf)}")
    p = normalise_psf(psf)
    area = 1.0 / np.sum(p ** 2) * pixel_scale ** 2
    return float(FWHM_PER_SIGMA * np.sqrt(area / (4.0 * np.pi)))


def gaussian_psf(fwhm, size):
    """Unit-sum round Gaussian on a ``size`` x ``size`` grid (odd), sampled at pixel centres; ``fwhm`` in pixels."""
    if int(size) != size or size < 1 or size % 2 == 0:
        raise ValueError(f"size must be a positive odd integer, got {size!r}")
    if fwhm <= 0:
        raise ValueError(f"fwhm must be positive, got {fwhm}")
    r = np.arange(int(size)) - int(size) // 2
    return normalise_psf(np.exp(-(r[:, None] ** 2 + r[None] ** 2) / 2 / (fwhm / FWHM_PER_SIGMA) ** 2))

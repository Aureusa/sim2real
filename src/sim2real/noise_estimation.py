r"""
Measure how the noise of a given sky patch is correlated, and check a kernel against it.

The input is source-free sky that you supply, with a mask for whatever sources are left. White noise convolved with a
kernel k has the power spectrum :math:`|\hat k|^2`, so the kernel that reproduces a measured spectrum :math:`S`, with
zero phase, is

.. math::  k = \mathcal{F}^{-1}\!\left[\sqrt{S}\,\right], \qquad S = \Big\langle |\mathcal{F}[\text{sky}]|^2 \Big\rangle .

* :func:`power_spectrum_kernel` does this with the full spectrum. Use it for resampled mosaics.
* :func:`estimate_correlation_kernel` uses only the correlation at the shortest lags. It is smaller, but misses
  correlation over more pixels, so noise made with it is too rough for its noise in an aperture.
* :func:`aperture_variance_ratio` is the test: the variance of aperture sums relative to independent pixels. Compare
  the sky with noise made from the kernel. For a kernel it tends to :math:`(\sum k)^2 / \sum k^2` in large apertures.

**Use a lot of sky.** The kernel's sum, which sets the noise level with the ``"aperture"`` normalisation, comes from the
largest scales, and a small patch has few of them. For a kernel of 25 pixels a single 128 x 128 patch can put the noise
variance wrong by a factor of 2. Take several hundred pixels on a side, or many patches as one (n, H, W) array.

Reference: Casertano et al. 2000, AJ 120, 2747, appendix (noise against aperture size in resampled images).
"""
from __future__ import annotations

import warnings

import numpy as np

from ._checks import as_array
from .noise import normalise_correlation_kernel

MAD_TO_SIGMA = 1.4826  # median absolute deviation -> standard deviation, for a Gaussian


def _usable(noise, mask, clip_sigma):
    """Noise as (n, H, W), its usable pixels, and the robust sigma of the unmasked pixels."""
    noise = as_array(noise, "noise", finite=False)
    noise = noise[None] if noise.ndim == 2 else noise
    if noise.ndim != 3:
        raise ValueError(f"expected (H, W) or (n, H, W) noise, got shape {noise.shape}")
    good = np.isfinite(noise)
    if mask is not None:
        good &= np.broadcast_to(np.asarray(mask, dtype=bool), noise.shape)
    if not good.any():
        raise ValueError("no usable pixels to measure the noise")
    values = noise[good]
    median = np.median(values)
    sigma = MAD_TO_SIGMA * np.median(np.abs(values - median))
    if clip_sigma is not None:
        good &= np.abs(np.where(good, noise, median) - median) <= clip_sigma * sigma
    return noise, good, sigma


def _odd(size, name="size"):
    if int(size) != size or size < 1 or size % 2 == 0:
        raise ValueError(f"{name} must be a positive odd integer, got {size!r}")
    return int(size)


def _lag_slices(dy, dx, h, w):
    """Index pairs that line up an (h, w) array with itself shifted by (dy, dx)."""
    return (np.s_[max(dy, 0):h + min(dy, 0), max(dx, 0):w + min(dx, 0)],
            np.s_[max(-dy, 0):h + min(-dy, 0), max(-dx, 0):w + min(-dx, 0)])


def power_spectrum_kernel(noise, mask=None, size=25, max_lag=1, clip_sigma=5.0):
    """
    Correlation kernel from the full power spectrum of source-free sky.

    :param noise: (H, W) or (n, H, W) sky patch(es); the spectra are averaged.
    :param mask: Boolean, ``True`` where a pixel may be used, (H, W) or like ``noise``.
    :param size: Odd side length of the kernel; it should cover the correlation length. Fewer than ``100 size^2`` usable
        pixels give a warning.
    :param max_lag: Largest lag of the returned autocorrelation.
    :param clip_sigma: Ignore pixels further than this many robust sigma from the median, or ``None``.
    :return: (kernel, acf): (size, size) with unit sum of squares, and the measured autocorrelation, 1 at its centre.
    """
    size = _odd(size)
    noise, good, _ = _usable(noise, mask, clip_sigma)
    h, w = noise.shape[1:]
    if size > min(h, w):
        raise ValueError(f"size {size} is larger than the patches, {(h, w)}")
    if good.sum() < 100 * size ** 2:
        warnings.warn(f"only {good.sum()} usable pixels of sky for a kernel of {size} x {size}: the noise level it gives can be "
                      "wrong by a factor of 2 or more; use a larger patch or more patches", stacklevel=2)
    power = np.zeros((h, w))
    for img, g in zip(noise, good):
        if g.any():
            power += np.abs(np.fft.fft2(np.where(g, img - img[g].mean(), 0.0))) ** 2
    acf = np.fft.fftshift(np.fft.ifft2(power).real)
    kernel = np.fft.fftshift(np.fft.ifft2(np.sqrt(power)).real)
    cy, cx, r, lag = h // 2, w // 2, size // 2, int(max_lag)
    kernel = normalise_correlation_kernel(kernel[cy - r:cy + r + 1, cx - r:cx + r + 1], "variance")
    return kernel, acf[cy - lag:cy + lag + 1, cx - lag:cx + lag + 1] / acf[cy, cx]


def noise_autocorrelation(noise, mask=None, max_lag=5, clip_sigma=5.0):
    """
    Autocorrelation of sky noise, averaged over all pairs of usable pixels.

    :return: (2 max_lag + 1, 2 max_lag + 1) array; ``[max_lag + dy, max_lag + dx]`` is the correlation of pixels
        separated by (dy, dx), 1 at the centre. Parameters as in :func:`power_spectrum_kernel`.
    """
    noise, good, _ = _usable(noise, mask, clip_sigma)
    lag = int(max_lag)
    total, count = np.zeros((2, 2 * lag + 1, 2 * lag + 1))
    for img, g in zip(noise, good):
        if not g.any():
            continue
        x, gf = np.where(g, img - img[g].mean(), 0.0), g.astype(np.float64)
        for dy in range(-lag, lag + 1):
            for dx in range(-lag, lag + 1):
                a, b = _lag_slices(dy, dx, *x.shape)
                total[lag + dy, lag + dx] += (x[a] * x[b]).sum()
                count[lag + dy, lag + dx] += (gf[a] * gf[b]).sum()
    acf = total / np.maximum(count, 1)
    return acf / acf[lag, lag]


def correlation_kernel_from_autocorrelation(acf, size=5, grid=64):
    """
    Kernel whose own autocorrelation is ``acf``: the zero-phase square root in Fourier space.

    :param acf: Square, odd-sized autocorrelation with lag zero at the centre; zero outside.
    :param size: Odd side length of the kernel.
    :param grid: Smallest Fourier grid to use.
    :return: (size, size) kernel with unit sum of squares.
    """
    size, acf = _odd(size), np.asarray(acf, dtype=np.float64)
    if acf.ndim != 2 or acf.shape[0] != acf.shape[1] or acf.shape[0] % 2 == 0:
        raise ValueError(f"acf must be square with an odd side, got shape {acf.shape}")
    lag, r = acf.shape[0] // 2, size // 2
    grid = max(grid, 4 * (lag + size))
    c = grid // 2
    target = np.zeros((grid, grid))
    target[c - lag:c + lag + 1, c - lag:c + lag + 1] = 0.5 * (acf + acf[::-1, ::-1])  # an acf is symmetric
    power = np.clip(np.fft.fft2(np.fft.ifftshift(target)).real, 0, None)  # noise can make it slightly negative
    kernel = np.fft.fftshift(np.fft.ifft2(np.sqrt(power)).real)
    return normalise_correlation_kernel(kernel[c - r:c + r + 1, c - r:c + r + 1], "variance")


def estimate_correlation_kernel(noise, mask=None, max_lag=1, size=5, floor_lags=(3, 5), clip_sigma=5.0):
    """
    Small kernel from the correlation at lags up to ``max_lag`` only.

    The nearly constant correlation at lags ``floor_lags`` comes from large-scale background residuals, not from
    neighbouring pixels, and is subtracted first (``None`` to skip).

    :return: (kernel, acf): (size, size) with unit sum of squares, and the autocorrelation it models.
    """
    outer = max(max_lag, floor_lags[1]) if floor_lags else max_lag
    acf = noise_autocorrelation(noise, mask, max_lag=outer, clip_sigma=clip_sigma)
    if floor_lags:
        dy, dx = np.mgrid[-outer:outer + 1, -outer:outer + 1]
        distance = np.maximum(np.abs(dy), np.abs(dx))
        floor = float(np.median(acf[(distance >= floor_lags[0]) & (distance <= floor_lags[1])]))
        acf = (acf - floor) / (1 - floor)
    inner = slice(outer - max_lag, outer + max_lag + 1)
    acf = acf[inner, inner]
    return correlation_kernel_from_autocorrelation(acf, size=size), acf


def kernel_autocorrelation(kernel, max_lag=2):
    """Autocorrelation that white noise has after convolution with ``kernel``, 1 at the centre."""
    k, lag = normalise_correlation_kernel(kernel, "variance"), int(max_lag)
    out = np.zeros((2 * lag + 1, 2 * lag + 1))
    for dy in range(-lag, lag + 1):
        for dx in range(-lag, lag + 1):
            if abs(dy) < k.shape[0] and abs(dx) < k.shape[1]:
                a, b = _lag_slices(dy, dx, *k.shape)
                out[lag + dy, lag + dx] = (k[a] * k[b]).sum()
    return out


def aperture_variance_ratio(noise, diameters, mask=None, clip_sigma=5.0):
    r"""
    Variance of the noise in circular apertures relative to independent pixels,

    .. math::  V(D) = \frac{\mathrm{Var}(\sum_{\rm aperture} n)}{N_{\rm pix}\,\mathrm{Var}(n)} .

    V is 1 for white noise and grows with the diameter D for correlated noise. Both variances are robust (from the median
    absolute deviation); the apertures do not overlap, and those touching a masked or clipped pixel are skipped.

    :param diameters: Aperture diameter(s) in pixels.
    :return: One ratio per diameter, ``nan`` where fewer than 10 apertures fit.
    """
    noise, good, sigma = _usable(noise, mask, clip_sigma)
    out = []
    for d in np.atleast_1d(diameters):
        n = int(np.ceil(d)) | 1
        yy, xx = np.mgrid[:n, :n] - (n - 1) / 2
        aperture = (xx ** 2 + yy ** 2) <= (d / 2) ** 2
        sums = [img[y:y + n, x:x + n][aperture].sum()
                for img, g in zip(noise, good)
                for y in range(0, img.shape[0] - n + 1, n)
                for x in range(0, img.shape[1] - n + 1, n)
                if g[y:y + n, x:x + n][aperture].all()]
        if len(sums) < 10:
            out.append(np.nan)
            continue
        spread = MAD_TO_SIGMA * np.median(np.abs(np.asarray(sums) - np.median(sums)))
        out.append(spread ** 2 / (aperture.sum() * sigma ** 2))
    return np.asarray(out)

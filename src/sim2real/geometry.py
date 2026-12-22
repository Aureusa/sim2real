r"""
Pixel geometry: how large a telescope pixel is on the galaxy, and moving the image onto that grid.

A simulation pixel has a fixed *length* :math:`a` (e.g. 200 pc), a telescope pixel a fixed *angle* :math:`\theta`. At
redshift z the telescope pixel covers the proper length

.. math::  \ell(z) = \theta\,D_A(z), \qquad f = a / \ell(z),

so an image of n pixels becomes :math:`n' = \max(1, \mathrm{round}(n f))` pixels. :math:`D_A` peaks near z = 1.6, where
a galaxy looks smallest. At z = 0 the distance is zero and the angular size infinite, so it is rejected; for a nearby
galaxy give the input pixel as an angle. Then no redshift is needed and :math:`f` is the ratio of the two angles.

**Rebinning** is exact area weighting, not interpolation, which skips pixels when shrinking. With
:math:`w_{ij}` the fraction of output pixel i covered by input pixel j along one axis,

.. math::  R = W_y\,I\,W_x^{T}, \qquad \textstyle\sum_j w_{ij} = 1 .

This preserves the mean (surface brightness). Multiplying by :math:`n_yn_x/(n'_yn'_x)` preserves the sum (flux). It is
the same idea as the drizzle algorithm with full-size drops (Fruchter & Hook 2002).

References: Hogg 1999, arXiv:astro-ph/9905116 (distances); Fruchter & Hook 2002, PASP 114, 144.
"""
from __future__ import annotations

import astropy.units as u
import numpy as np

from ._checks import as_array

CONSERVE = ("surface_brightness", "flux")


def check_redshift(z):
    """``z`` as a float; raises ValueError unless it is finite and > 0."""
    z = float(z)
    if not np.isfinite(z) or z <= 0:
        raise ValueError(f"redshift must be > 0, got {z}: at z = 0 the angular diameter distance is zero")
    return z


def as_shape(size):
    """An int or a (height, width) pair as a tuple of two ints >= 1."""
    shape = (size, size) if np.ndim(size) == 0 else tuple(size)
    if len(shape) != 2 or any(int(n) != n or n < 1 for n in shape):
        raise ValueError(f"size must be a positive integer or a (height, width) pair, got {size!r}")
    return tuple(int(n) for n in shape)


def _positive_quantity(value, name):
    if not isinstance(value, u.Quantity):
        raise TypeError(f"{name} must be an astropy Quantity, e.g. 0.1 * u.arcsec, got {value!r}")
    if not (value.isscalar and np.isfinite(value.value) and value.value > 0):
        raise ValueError(f"{name} must be a positive scalar, got {value}")
    return value


def physical_pixel_size(pixel_scale, z, cosmology):
    """
    Proper length covered by one telescope pixel, ``theta * D_A(z)``.

    :param pixel_scale: Angle of one pixel (Quantity).
    :param z: Redshift, > 0.
    :param cosmology: astropy cosmology, the one of the simulation.
    :return: Quantity in kpc.
    """
    theta = _positive_quantity(pixel_scale, "pixel_scale").to(u.arcsec)
    per_arcsec = cosmology.kpc_proper_per_arcmin(check_redshift(z)).to(u.kpc / u.arcsec)
    return (per_arcsec * theta).to(u.kpc)


def rebin_factor(input_pixel, output_pixel, z=None, cosmology=None):
    """
    Input pixel size over output pixel size; below 1 the image shrinks in pixels.

    :param input_pixel: Proper length (Quantity, needs ``z`` and ``cosmology``) or angle (Quantity) of an input pixel.
    :param output_pixel: Angle of an output pixel (Quantity).
    """
    _positive_quantity(input_pixel, "input_pixel")
    _positive_quantity(output_pixel, "output_pixel")
    if input_pixel.unit.is_equivalent(u.arcsec):
        return float((input_pixel / output_pixel).to_value(u.dimensionless_unscaled))
    if not input_pixel.unit.is_equivalent(u.kpc):
        raise u.UnitConversionError(f"input_pixel must be a length or an angle, got {input_pixel.unit}")
    if z is None or cosmology is None:
        raise ValueError("an input pixel given as a length needs a redshift and a cosmology")
    ratio = input_pixel.to(u.kpc) / physical_pixel_size(output_pixel, z, cosmology)
    return float(ratio.to_value(u.dimensionless_unscaled))


def rebinned_shape(shape, factor):
    """(height, width) after rebinning: ``max(1, round(n * factor))`` for the last two entries of ``shape``."""
    return tuple(max(1, int(round(n * factor))) for n in tuple(shape)[-2:])


def rebin_matrix(n_in, n_out):
    """
    The (n_out, n_in) matrix of overlap fractions between two grids covering the same extent. Rows sum to one, so
    ``W @ x`` is the area-weighted mean of ``x`` in each output pixel, for any size ratio.
    """
    n_in, n_out = int(n_in), int(n_out)
    if n_in < 1 or n_out < 1:
        raise ValueError(f"grid sizes must be >= 1, got {n_in} and {n_out}")
    edges_in, edges_out = np.arange(n_in + 1) / n_in, np.arange(n_out + 1) / n_out
    overlap = np.clip(np.minimum(edges_out[1:, None], edges_in[None, 1:])
                      - np.maximum(edges_out[:-1, None], edges_in[None, :-1]), 0, None)
    return overlap / overlap.sum(axis=1, keepdims=True)


def rebin(image, shape, conserve):
    """
    Resample an image to ``shape`` pixels over the same field of view, by exact area weighting.

    :param image: (..., H, W) array.
    :param shape: Output size, an int or (height, width).
    :param conserve: ``"flux"`` keeps the sum (pixels hold the flux collected in them), ``"surface_brightness"`` keeps
        the mean (pixels hold a flux per fixed area on the sky, or display values).
    :return: (..., height, width) float64 array.
    """
    if conserve not in CONSERVE:
        raise ValueError(f"conserve must be one of {CONSERVE}, got {conserve!r}")
    image = as_array(image, "image", min_ndim=2)
    (ny, nx), (ny_out, nx_out) = image.shape[-2:], as_shape(shape)
    if (ny, nx) == (ny_out, nx_out):
        return image.copy()
    out = rebin_matrix(ny, ny_out) @ image @ rebin_matrix(nx, nx_out).T
    return out * ((ny * nx) / (ny_out * nx_out)) if conserve == "flux" else out


def crop_or_pad(image, size, pad_value=0.0):
    """
    Centre-crop or pad the last two axes to ``size``, without resampling; each axis is handled on its own.

    Pixel ``n // 2`` always lands on pixel ``size // 2``. Images whose sizes differ by an even number, such as one image
    convolved with PSF stamps of different (odd) size, therefore stay aligned, whether they are cropped or padded.

    :param size: Output size, an int or (height, width).
    :param pad_value: Value of the added pixels.
    :return: A new array.
    """
    image = np.asarray(image)
    slices, pads = [slice(None)] * image.ndim, [(0, 0)] * image.ndim
    for axis, s in zip((-2, -1), as_shape(size)):
        n = image.shape[axis]
        start = n // 2 - s // 2  # first input pixel in the output; negative: pad
        slices[axis] = slice(max(start, 0), min(start + s, n))
        pads[axis] = (max(-start, 0), max(start + s - n, 0))
    return np.pad(image[tuple(slices)], pads, mode="constant", constant_values=pad_value)

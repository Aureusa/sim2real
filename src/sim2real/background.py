r"""
Put the galaxy on a sky patch.

The patch is an array you supply: a cutout of a real survey, or simulated sky. It has to be in the units
of the galaxy image, on the same pixels, with the mean sky level subtracted (or not, if you want it in the mock). Light
adds,

.. math::  F = N + B .

A real patch carries the read-out noise, sky noise, noise correlation, faint sources and artefacts of its survey
without any of them being modelled. For training networks the faint and unrelated sources matter as much as the noise:
Bottrell et al. (2019, Sect. 3.1.4) find that merger classifiers trained without them take most real galaxies for pairs. Use
random positions on the sky then, not only the emptiest.

Reference: Bottrell et al. 2019, MNRAS 490, 5390.
"""
from __future__ import annotations

import numpy as np
from astropy.stats import sigma_clipped_stats

from ._checks import as_array
from .noise import per_channel


def embed(image, background):
    """
    Add an image to a background.

    :param image: (..., H, W) array.
    :param background: Array that broadcasts to the image's shape, e.g. (H, W) for every channel or (C, H, W).
    :return: float64 array of the image's shape.
    """
    image, background = as_array(image, "image", min_ndim=2), as_array(background, "background", min_ndim=2)
    try:
        fits = np.broadcast_shapes(image.shape, background.shape) == image.shape
    except ValueError:
        fits = False
    if not fits or background.shape[-2:] != image.shape[-2:]:  # do not stretch 1-pixel axes
        raise ValueError(f"background of shape {background.shape} does not fit an image of shape {image.shape}")
    return image + background


def rescale_noise(background, sigma, current=None):
    r"""
    Scale a sky patch so that its noise becomes ``sigma``: :math:`B' = B\,\sigma/\sigma_B`.

    Only for images in arbitrary (display) units. With calibrated images use the patch as it is.

    :param sigma: Wanted noise level, a number or one per channel.
    :param current: Present noise level :math:`\sigma_B`; by default the sigma-clipped scatter of each channel.
    """
    background = as_array(background, "background", min_ndim=2)
    if current is None:
        current = sigma_clipped_stats(background, axis=(-2, -1))[2]
    if not np.all(np.isfinite(current)) or np.any(np.asarray(current) <= 0):
        raise ValueError(f"the background's noise must be positive and finite, got {current}")
    return background * (per_channel(sigma, background.shape, "sigma")
                         / per_channel(current, background.shape, "current"))

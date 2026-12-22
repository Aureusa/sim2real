r"""
The standard mock observation: describe the simulation, describe the observation, get the image.

.. math::  F = \underbrace{\mathrm{crop}\big[\,P * R_z(C)\,\big]}_{M} \;+\; k * \frac{\mathrm{Poisson}(gM) - gM}{g}
           \;+\; B

=========  ==========================================  =======================================
symbol     meaning                                     given by
=========  ==========================================  =======================================
C          simulated image, flux per pixel             ``image``
R_z        rebinning to telescope pixels at z          ``Simulation``, ``Observation.pixel_scale``
P          PSF, unit sum                               ``Observation.psf``
g          gain, electrons per image unit              ``Observation.gain``
k          noise correlation, unit sum                 ``Observation.noise_kernel``
B          sky patch                                   ``Observation.background``
=========  ==========================================  =======================================

The PSF may spread light beyond the simulated frame; it is kept and lands in the padding, or is cropped with the rest.
C, B and g have to agree on the unit; :mod:`sim2real.calibration` converts C. For several bands call :func:`observe`
once per band, then :func:`sim2real.match_psfs` if they need a common PSF.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .pipeline import AddBackground, Convolve, CropOrPad, PhotonNoise, Pipeline, Rebin


@dataclass(frozen=True, eq=False)
class Simulation:
    """
    What the pixels of the simulated image mean.

    :param pixel_size: Side of one pixel: a proper (not comoving) length, or an angle if the image is already projected
        on the sky (Quantity).
    :param redshift: Redshift to observe at; needed for a length.
    :param cosmology: astropy cosmology of the simulation; needed for a length.
    :param conserve: ``"flux"`` if a pixel holds the flux collected in it. ``"surface_brightness"`` if it holds a value
        that does not depend on the pixel size: flux per *telescope* pixel, or a display value. For a flux per kpc^2 or
        arcsec^2 use :func:`~sim2real.calibration.surface_brightness_to_flux` first and keep ``"flux"``.
    """

    pixel_size: Any
    redshift: float | None = None
    cosmology: Any = None
    conserve: str = "flux"


@dataclass(frozen=True, eq=False)
class Observation:
    """
    One band of one instrument at one place on the sky.

    :param pixel_scale: Angle of one pixel (Quantity).
    :param psf: PSF sampled at ``pixel_scale``, (h, w) or (C, h, w), with odd sides; scaled to unit sum.
    :param output_size: Size of the image in pixels, an int or (height, width).
    :param gain: Detected electrons per image unit, a number or one per channel; ``None`` for no photon noise.
    :param noise_kernel: 2D kernel of the noise correlation; ``None`` for independent pixels.
    :param noise_kernel_norm: ``"aperture"`` or ``"variance"`` (:mod:`sim2real.noise`).
    :param background: Sky patch of ``output_size`` in image units, (H, W) or (C, H, W); ``None`` for no sky.
    """

    pixel_scale: Any
    psf: np.ndarray
    output_size: Any
    gain: Any = None
    noise_kernel: np.ndarray | None = None
    noise_kernel_norm: str = "aperture"
    background: np.ndarray | None = None


def build_pipeline(simulation, observation, dtype=np.float32):
    """The standard :class:`~sim2real.pipeline.Pipeline`: rebin, PSF, crop / pad, photon noise, sky. The last two are
    left out if there is no gain or no background."""
    s, o = simulation, observation
    steps = [Rebin(s.pixel_size, o.pixel_scale, s.redshift, s.cosmology, s.conserve),
             Convolve(o.psf),
             CropOrPad(o.output_size)]
    if o.gain is not None:
        steps.append(PhotonNoise(o.gain, o.noise_kernel, o.noise_kernel_norm))
    elif o.noise_kernel is not None:
        raise ValueError("a noise_kernel without a gain has no effect; give both or neither")
    if o.background is not None:
        steps.append(AddBackground(o.background))
    return Pipeline(steps, dtype)


def observe(image, simulation, observation, rng=None, return_stages=False):
    """
    Mock observation of a simulated image.

    :param image: Noiseless simulated image, (H, W), (C, H, W) or (B, C, H, W), in the units of the background.
    :param simulation: :class:`Simulation`.
    :param observation: :class:`Observation`.
    :param rng: Seed or generator for the photon noise (:func:`sim2real.noise.as_rng`).
    :param return_stages: Also return the intermediate images: a dict with ``"input"``, ``"rebinned"``, ``"convolved"``,
        ``"cropped"``, ``"noisy"``, ``"embedded"`` and ``"final"``, without the steps that were left out.
    :return: float32 image of the output size, or the dict.
    """
    return build_pipeline(simulation, observation)(image, rng=rng, return_stages=return_stages)

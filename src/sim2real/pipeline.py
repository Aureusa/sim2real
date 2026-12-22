r"""
The steps of a mock observation as objects, and the :class:`Pipeline` that runs them.

.. math::  F = \big(\text{AddBackground}\circ\text{PhotonNoise}\circ\text{CropOrPad}\circ\text{Convolve}\circ
           \text{Rebin}\big)(C)

A step holds its settings and has a ``name`` and an ``apply(image, rng)`` method; the work is done by the functions of
the other modules. Use :func:`sim2real.observe` for the standard chain, and a ``Pipeline`` to change it::

    class Vignetting:
        name = "vignetted"
        def __init__(self, throughput): self.throughput = throughput
        def apply(self, image, rng): return image * self.throughput

    Pipeline([Rebin(...), Convolve(psf), CropOrPad(224), Vignetting(t), PhotonNoise(gain), AddBackground(sky)])

The order is yours, but photon noise belongs after the PSF (photons are detected behind the optics) and before the
background (a real sky patch has its own noise).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, ClassVar, Protocol, runtime_checkable

import numpy as np

from ._checks import as_array
from .background import embed, rescale_noise
from .geometry import crop_or_pad, rebin, rebin_factor, rebinned_shape
from .noise import add_photon_noise, as_rng
from .psf import convolve, normalise_psf


@runtime_checkable
class Step(Protocol):
    """What :class:`Pipeline` needs from a step."""

    name: str

    def apply(self, image: np.ndarray, rng) -> np.ndarray:
        """The processed image; ``rng`` is only for steps that draw random numbers."""


@dataclass(frozen=True, eq=False)
class Rebin:
    """Resample onto the telescope's pixels (:mod:`sim2real.geometry`). ``z`` and ``cosmology`` are only needed if
    ``input_pixel`` is a length."""

    input_pixel: Any
    output_pixel: Any
    z: float | None = None
    cosmology: Any = None
    conserve: str = "flux"
    name: ClassVar[str] = "rebinned"

    def apply(self, image, rng=None):
        factor = rebin_factor(self.input_pixel, self.output_pixel, self.z, self.cosmology)
        return rebin(image, rebinned_shape(image.shape, factor), self.conserve)


@dataclass(frozen=True, eq=False)
class Convolve:
    """Blur with the PSF (:func:`sim2real.psf.convolve`), scaled to unit sum unless ``normalise`` is off.
    By default the image grows by the size of the PSF, so that no light is lost at the edge of the simulated frame."""

    psf: np.ndarray
    normalise: bool = True
    boundary: str = "full"
    method: str = "fft"
    name: ClassVar[str] = "convolved"

    def apply(self, image, rng=None):
        psf = normalise_psf(self.psf) if self.normalise else self.psf
        return convolve(image, psf, self.boundary, self.method)


@dataclass(frozen=True, eq=False)
class CropOrPad:
    """Cut or zero-pad to the output size, an int or (height, width) (:func:`sim2real.geometry.crop_or_pad`)."""

    size: Any
    name: ClassVar[str] = "cropped"

    def apply(self, image, rng=None):
        return crop_or_pad(image, self.size)


@dataclass(frozen=True, eq=False)
class PhotonNoise:
    """Add the galaxy's photon noise (:func:`sim2real.noise.add_photon_noise`)."""

    gain: Any
    correlation_kernel: np.ndarray | None = None
    kernel_norm: str = "aperture"
    name: ClassVar[str] = "noisy"

    def apply(self, image, rng=None):
        return add_photon_noise(image, self.gain, rng, self.correlation_kernel, self.kernel_norm)


@dataclass(frozen=True, eq=False)
class AddBackground:
    """Put the image on a sky patch (:mod:`sim2real.background`). ``sigma`` rescales the patch's noise to this level first, from
    the level ``current`` (measured if not given); only for display images."""

    background: np.ndarray
    sigma: Any = None
    current: Any = None
    name: ClassVar[str] = "embedded"

    def apply(self, image, rng=None):
        patch = self.background if self.sigma is None else rescale_noise(self.background, self.sigma, self.current)
        return embed(image, patch)


@dataclass(frozen=True, eq=False)
class Clip:
    """Limit the values to [low, high], for display images. Not for calibrated images: it biases faint pixels."""

    low: float | None = 0.0
    high: float | None = 1.0
    name: ClassVar[str] = "clipped"

    def apply(self, image, rng=None):
        return np.clip(image, self.low, self.high)


class Pipeline:
    """
    Run steps one after another.

    :param steps: Objects with ``name`` and ``apply(image, rng)``; the names must be unique.
    :param dtype: Type of the final image. All steps work in float64.
    """

    def __init__(self, steps, dtype=np.float32):
        self.steps, self.dtype = tuple(steps), dtype
        for step in self.steps:
            if not isinstance(step, Step):
                raise TypeError(f"{step!r} is not a step: it needs a name and an apply(image, rng) method")
        names = ["input", *(step.name for step in self.steps), "final"]
        if len(set(names)) != len(names):
            raise ValueError(f"step names must be unique, and not 'input' or 'final', got {names[1:-1]}")

    def __call__(self, image, rng=None, return_stages=False):
        """
        :param image: (H, W), (C, H, W) or (B, C, H, W) image. It is not modified.
        :param rng: Seed or generator shared by all steps (:func:`sim2real.noise.as_rng`).
        :param return_stages: Return every intermediate image instead of only the last one.
        :return: The final image, or a dict in order: ``"input"``, one entry per step name, ``"final"``.
        """
        image, rng = as_array(image, "image", min_ndim=2).copy(), as_rng(rng)
        stages = {"input": image}
        for step in self.steps:
            image = step.apply(image, rng)
            stages[step.name] = image
        stages["final"] = np.array(image, dtype=self.dtype)
        return stages if return_stages else stages["final"]

    def __repr__(self):
        return f"Pipeline({' -> '.join(type(step).__name__ for step in self.steps)})"

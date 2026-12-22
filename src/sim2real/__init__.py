"""
sim2real: turn a simulated galaxy image into a mock observation.

The user supplies the image and everything that describes the observation (pixel scale, PSF, gain, sky patch, ...).
Nothing here knows about a particular simulation or telescope, reads files or queries archives.

===================  ===============================================================================
``observe``          The standard chain in one call: :func:`observe`, :class:`Simulation`, :class:`Observation`
``pipeline``         The steps as objects, to reorder, drop or add your own
``calibration``      Physical units -> detector counts
``geometry``         Pixel scales, area-weighted rebinning, crop / pad
``psf``              PSF convolution, normalisation and size
``noise``            Photon noise, optionally correlated between pixels
``noise_estimation`` Measure the noise correlation of a given sky patch
``background``       Add the galaxy to a sky patch
``matching``         Bring several bands to one common PSF
===================  ===============================================================================
"""
from .background import embed, rescale_noise
from .calibration import absolute_to_apparent, counts_to_magnitude, maggies_to_counts, surface_brightness_to_flux
from .geometry import crop_or_pad, physical_pixel_size, rebin, rebin_factor, rebinned_shape
from .matching import MatchedImages, kernel_residual, match_psfs, matching_kernel
from .noise import add_photon_noise, normalise_correlation_kernel
from .noise_estimation import (aperture_variance_ratio, estimate_correlation_kernel, kernel_autocorrelation,
                               noise_autocorrelation, power_spectrum_kernel)
from .observe import Observation, Simulation, build_pipeline, observe
from .pipeline import AddBackground, Clip, Convolve, CropOrPad, PhotonNoise, Pipeline, Rebin, Step
from .psf import convolve, gaussian_psf, normalise_psf, psf_size

__version__ = "0.1.0"
__all__ = [
    "observe", "Simulation", "Observation", "build_pipeline",
    "Pipeline", "Step", "Rebin", "Convolve", "CropOrPad", "PhotonNoise", "AddBackground", "Clip",
    "surface_brightness_to_flux", "absolute_to_apparent", "maggies_to_counts", "counts_to_magnitude",
    "physical_pixel_size", "rebin_factor", "rebinned_shape", "rebin", "crop_or_pad",
    "convolve", "normalise_psf", "psf_size", "gaussian_psf",
    "add_photon_noise", "normalise_correlation_kernel",
    "power_spectrum_kernel", "estimate_correlation_kernel", "noise_autocorrelation", "kernel_autocorrelation",
    "aperture_variance_ratio",
    "embed", "rescale_noise",
    "matching_kernel", "kernel_residual", "match_psfs", "MatchedImages",
]

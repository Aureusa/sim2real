# sim2real

Turn a simulated galaxy image into a mock observation, for any simulation and any telescope.

You provide the image and what describes the observation: pixel scale, PSF, gain, a patch of sky. sim2real does the
rest. It does not read simulation files, query archives, look for empty sky or measure gains, and it contains no numbers
that belong to a particular survey.

![Flowchart of the pipeline](docs/flowchart.png)

## Install

```bash
git clone https://github.com/Aureusa/sim2real && cd sim2real
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"      # plain "pip install -e ." leaves out the test, plotting and photutils extras
pytest                       # a few seconds, needs no data
```

Python 3.9 or newer. Depends on NumPy, SciPy, Astropy and [pypher](https://github.com/aboucaud/pypher).

## Use

```python
import astropy.units as u
import numpy as np
from astropy.cosmology import Planck18
import sim2real

z, zeropoint = 0.5, 25.0

# Yours: a noiseless image in absolute maggies per pixel, a PSF, and a patch of sky in image counts
image = 1e8 * sim2real.gaussian_psf(fwhm=40, size=301)
psf = sim2real.gaussian_psf(fwhm=2.0, size=31)
sky = np.random.default_rng(0).normal(0, 0.05, (128, 128))

# 1. Units: absolute maggies -> image counts
flux = sim2real.absolute_to_apparent(image, z, Planck18, apply_bandwidth_factor=True)
counts = sim2real.maggies_to_counts(flux, zeropoint)

# 2. The observation
simulation = sim2real.Simulation(pixel_size=0.2 * u.kpc, redshift=z, cosmology=Planck18)
observation = sim2real.Observation(pixel_scale=0.1 * u.arcsec, psf=psf, output_size=128, gain=50.0, background=sky)
mock = sim2real.observe(counts, simulation, observation, rng=42)   # (128, 128) float32
```

`return_stages=True` returns every intermediate image as well.
[`examples/two_bands.py`](examples/two_bands.py) is a complete two-band example with correlated noise and PSF matching.

**Several bands.** Call `observe` once per band, each with its own `Observation`. If the network or measurement needs the
same resolution in every band, match them afterwards:

```python
matched = sim2real.match_psfs({"g": mock_g, "r": mock_r}, {"g": psf_g, "r": psf_r})   # target: the broadest PSF
matched.stack(["g", "r"])      # (2, H, W)
matched.residuals              # how well each PSF was matched; always look at this
```

**Another order, or a step of your own.** `observe` runs a `Pipeline` of small steps. Build your own from the same steps
and any object with a `name` and an `apply(image, rng)` method:

```python
class Vignetting:
    name = "vignetted"
    def __init__(self, throughput): self.throughput = throughput
    def apply(self, image, rng): return image * self.throughput

pipeline = sim2real.Pipeline([
    sim2real.Rebin(0.2 * u.kpc, 0.1 * u.arcsec, z, Planck18), sim2real.Convolve(psf), sim2real.CropOrPad(128),
    Vignetting(0.9), sim2real.PhotonNoise(gain=50.0), sim2real.AddBackground(sky)])
mock = pipeline(counts, rng=42)
```

## What you have to provide

| Input | Where | Check that |
|---|---|---|
| Simulated image | `observe(image, ...)` | it is noiseless and in the units of the sky patch. Absolute fluxes must be those of the *redshifted* band; rest-frame magnitudes still need a K-correction |
| Pixel size, redshift, cosmology | `Simulation` | the pixel size is a *proper* length, not comoving; or an angle, then no redshift is needed |
| What a pixel holds | `Simulation.conserve` | `"flux"`: flux per simulation pixel. `"surface_brightness"`: already per *telescope* pixel, or display values. Convert a flux per kpc² or arcsec² with `surface_brightness_to_flux` and use `"flux"` |
| Pixel scale and PSF | `Observation` | the PSF is sampled on the telescope's pixels, centred, with odd sides |
| Gain | `Observation.gain` | it is in detected electrons per image unit, exposure time included |
| Noise kernel (optional) | `Observation.noise_kernel` | measured with `power_spectrum_kernel` on source-free sky of the same mosaic, several hundred pixels on a side or many patches |
| Sky patch | `Observation.background` | it has the output size, and its mean level is subtracted. For training a network, use random positions, not only empty ones ([why](docs/components.md#backgroundpy-the-sky)) |

Two mistakes are easy to make:

- **The factor (1+z).** Some simulation products already contain it. `absolute_to_apparent` makes you choose, because a
  wrong choice changes every flux by 2.5 log10(1+z) mag.
- **A pixel counted twice.** Many empirical PSFs already include the blurring by the detector pixel, and rebinning averages
  over the pixel again. The mock is then slightly too blurred. This matters if the PSF is only 2-3 pixels wide.

## Not included

Dust, stellar populations and the redshifting of the bands belong to the simulated image. Detector effects such as
saturation, non-linearity and cosmic rays are not modelled, except for what is in your sky patch. Photon noise of the galaxy
is Poisson noise on the final pixel grid, not a simulation of individual exposures.

## Files

| File | Job |
|---|---|
| [`observe.py`](src/sim2real/observe.py) | The standard chain in one call |
| [`pipeline.py`](src/sim2real/pipeline.py) | The steps as objects |
| [`calibration.py`](src/sim2real/calibration.py) | Physical units to image counts |
| [`geometry.py`](src/sim2real/geometry.py) | Pixel scales, rebinning, crop and pad |
| [`psf.py`](src/sim2real/psf.py) | PSF convolution, normalisation, size |
| [`noise.py`](src/sim2real/noise.py) | Photon noise, optionally correlated |
| [`noise_estimation.py`](src/sim2real/noise_estimation.py) | Noise correlation of a sky patch |
| [`background.py`](src/sim2real/background.py) | Adding the sky |
| [`matching.py`](src/sim2real/matching.py) | One common PSF for several bands |

[`docs/components.md`](docs/components.md) gives the formulas and references of each file. `docs/make_flowchart.py` redraws
the flowchart from the example galaxy.

## Licence

[MIT](LICENSE)

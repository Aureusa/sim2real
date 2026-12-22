"""
A complete example without any data files: an invented spiral galaxy, observed in two bands by an invented telescope.

    python examples/two_bands.py        # writes two_bands.png (needs matplotlib)

Replace the functions in the first part by your own simulation and telescope; the second part stays the same.
"""
import astropy.units as u
import numpy as np
from astropy.cosmology import Planck18

import sim2real

Z, ZEROPOINT, SIZE = 0.3, 25.0, 96


# ------------------------------------------------------------------ what you provide (here: made up)

def simulated_galaxy(blue):
    """(300, 300) image with 200 pc pixels, in absolute maggies per pixel: a bulge, a disc, spiral arms and a companion."""
    y, x = (np.mgrid[:300, :300] - 149.5) * 0.2  # kpc
    r, phi = np.hypot(x, y / 0.7), np.arctan2(y / 0.7, x)
    arms = 1 + blue * np.cos(2 * phi - 5 * np.log(r + 0.5)) * np.exp(-((r - 8) / 6) ** 2)
    image = np.exp(-r / 4) * arms + (2.5 - 1.5 * blue) * np.exp(-r / 0.8)
    image += 0.35 * np.exp(-np.hypot(x - 15, y - 12) / 1.2)
    return image / image.sum() * 10 ** (0.4 * (21.5 - 0.8 * blue))  # M = -21.5 (red), -20.7 (blue)


def empty_sky(rng, correlation, sigma, size=SIZE):
    """Sky noise with the correlation of a resampled mosaic; use a cutout of real sky if you have one."""
    kernel = sim2real.gaussian_psf(correlation, 9)
    return sim2real.noise.correlate_noise(rng.normal(0, sigma, (size, size)), kernel / np.sqrt((kernel ** 2).sum()))


def telescope(band, rng):
    """Everything that describes one band. The noise kernel is measured on (other) sky of the same telescope."""
    fwhm, gain, correlation = {"blue": (2.0, 40.0, 1.2), "red": (5.0, 25.0, 2.5)}[band]
    noise_kernel, _ = sim2real.power_spectrum_kernel(empty_sky(rng, correlation, 0.05, 512), size=15)
    return sim2real.Observation(pixel_scale=0.2 * u.arcsec, psf=sim2real.gaussian_psf(fwhm, 31), output_size=SIZE,
                                gain=gain, noise_kernel=noise_kernel, background=empty_sky(rng, correlation, 0.05))


# ------------------------------------------------------------------ the mock observation

def mock(seed=1):
    """(band -> all stages, band -> Observation, the images matched to one PSF)."""
    rng = np.random.default_rng(seed)
    simulation = sim2real.Simulation(pixel_size=0.2 * u.kpc, redshift=Z, cosmology=Planck18)
    observations = {band: telescope(band, rng) for band in ("blue", "red")}
    stages = {}
    for band, observation in observations.items():
        flux = sim2real.absolute_to_apparent(simulated_galaxy(blue=band == "blue"), Z, Planck18,
                                             apply_bandwidth_factor=True)
        counts = sim2real.maggies_to_counts(flux, ZEROPOINT)
        stages[band] = sim2real.observe(counts, simulation, observation, rng=rng, return_stages=True)
    matched = sim2real.match_psfs({b: s["final"] for b, s in stages.items()},
                                  {b: o.psf for b, o in observations.items()})
    return stages, observations, matched


if __name__ == "__main__":
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    stages, _, matched = mock()
    fig, axes = plt.subplots(2, 7, figsize=(16, 5), layout="constrained")
    for row, (band, images) in zip(axes, stages.items()):
        shown = {k: v for k, v in images.items() if k != "embedded"}  # the same as "final", in float64
        for ax, (name, image) in zip(row, {**shown, "matched": matched.images[band]}.items()):
            ax.imshow(np.arcsinh(image / 0.05), cmap="gray", vmin=0, vmax=6, origin="lower")
            ax.set_title(f"{band}: {name}", fontsize=9)
        [ax.axis("off") for ax in row]
    fig.savefig("two_bands.png", dpi=120)
    print("matched to:", matched.target, " residuals:", {b: f"{r:.2%}" for b, r in matched.residuals.items()})

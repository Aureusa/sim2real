"""
How ``reference.npz`` was made: with ``Sim2Real`` of astro-datatools, the code this package was extracted from. Only
kept as a record; do not regenerate the file with sim2real itself, that would make the test meaningless.
"""
from pathlib import Path

import astropy.units as u
import numpy as np
from astro_datatools.core import Sim2Real
from astropy.cosmology import FlatLambdaCDM

rng = np.random.default_rng(2026)
y, x = np.mgrid[:200, :200] - 99.5
image = np.exp(-np.hypot((x - 5) / 12, (y + 3) / 7)) + 0.3 * np.exp(-((x + 40) ** 2 + (y - 30) ** 2) / 50)
image = (2000 * image / image.sum()).astype(np.float32)
r = np.mgrid[:15, :15] - 7
psf = (1 + (r[0] ** 2 + 1.3 * r[1] ** 2) / 4.0) ** -2.5
data = dict(image=image, psf=psf, z=0.6, gain=30.0, seed=42, kernel=np.outer([1, 3, 4, 2, 1], [1, 2, 4, 2, 1]) / 1.0,
            sky=rng.normal(0, 0.1, (96, 96)).astype(np.float32))
s2r = Sim2Real(0.2 * u.kpc, 0.1 * u.arcsec, 96, cosmology=FlatLambdaCDM(H0=70, Om0=0.3), conserve="flux", clip=None,
               shot_noise_intensity=data["gain"], noise_correlation_kernel=data["kernel"])
data["final"] = s2r.run(image, data["z"], psf, data["sky"], seed=data["seed"])
np.savez_compressed(Path(__file__).with_name("reference.npz"), **data)

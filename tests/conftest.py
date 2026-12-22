"""Shared helpers: an analytic galaxy and simple PSFs, so no test needs data files or a network."""
import numpy as np
import pytest
from astropy.cosmology import FlatLambdaCDM


@pytest.fixture(scope="session")
def cosmology():
    return FlatLambdaCDM(H0=70, Om0=0.3)


@pytest.fixture(scope="session")
def galaxy():
    """(200, 200) off-centre elliptical exponential disc, total flux 1000."""
    y, x = np.mgrid[:200, :200] - 99.5
    image = np.exp(-np.hypot((x - 5) / 12.0, (y + 3) / 7.0))
    return 1000 * image / image.sum()


@pytest.fixture(scope="session")
def delta():
    psf = np.zeros((5, 5))
    psf[2, 2] = 1.0
    return psf

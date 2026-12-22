import astropy.units as u
import numpy as np
import pytest

from sim2real import crop_or_pad, physical_pixel_size, rebin, rebin_factor, rebinned_shape
from sim2real.geometry import rebin_matrix


def test_pixel_size_is_angle_times_angular_diameter_distance(cosmology):
    expected = (0.1 * u.arcsec).to_value(u.rad) * cosmology.angular_diameter_distance(0.7).to_value(u.kpc)
    assert physical_pixel_size(0.1 * u.arcsec, 0.7, cosmology).to_value(u.kpc) == pytest.approx(expected)


def test_rebin_factor_for_lengths_and_angles(cosmology):
    length = rebin_factor(200 * u.pc, 100 * u.mas, 0.7, cosmology)
    assert length == pytest.approx(0.2 / physical_pixel_size(0.1 * u.arcsec, 0.7, cosmology).value)
    assert rebin_factor(0.05 * u.arcsec, 0.1 * u.arcsec) == pytest.approx(0.5)  # no redshift needed


@pytest.mark.parametrize("pixel, error", [(0.2, TypeError), (0.2 * u.s, u.UnitConversionError), (-1 * u.kpc, ValueError)])
def test_rebin_factor_rejects_bad_pixels(cosmology, pixel, error):
    with pytest.raises(error):
        rebin_factor(pixel, 0.1 * u.arcsec, 0.7, cosmology)


def test_length_without_redshift_or_at_z_zero_is_an_error(cosmology):
    with pytest.raises(ValueError, match="redshift"):
        rebin_factor(0.2 * u.kpc, 0.1 * u.arcsec)
    with pytest.raises(ValueError, match="redshift"):
        rebin_factor(0.2 * u.kpc, 0.1 * u.arcsec, 0, cosmology)


def test_rebinned_shape():
    assert rebinned_shape((3, 500, 400), 0.25) == (125, 100)
    assert rebinned_shape((10, 10), 1e-6) == (1, 1)


def test_integer_factor_is_a_block_sum():
    image = np.random.default_rng(0).random((12, 8))
    np.testing.assert_allclose(rebin(image, (3, 4), "flux"), image.reshape(3, 4, 4, 2).sum(axis=(1, 3)))


@pytest.mark.parametrize("shape", [(37, 91), (200, 200), (311, 5)])
def test_rebin_conserves_what_it_promises(galaxy, shape):
    assert rebin(galaxy, shape, "flux").sum() == pytest.approx(galaxy.sum())
    assert rebin(galaxy, shape, "surface_brightness").mean() == pytest.approx(galaxy.mean())


def test_rebin_keeps_the_centroid(galaxy):
    """To 2% of an output pixel; the flux inside an output pixel is only known to be somewhere in it."""
    def centroid(image):  # as a fraction of the frame
        y, x = np.indices(image.shape)
        return ((y + 0.5) * image).sum() / image.sum() / len(image), ((x + 0.5) * image).sum() / image.sum() / len(image)
    np.testing.assert_allclose(centroid(rebin(galaxy, 50, "flux")), centroid(galaxy), atol=0.02 / 50)
    np.testing.assert_allclose(centroid(rebin(galaxy, 73, "flux")), centroid(galaxy), atol=0.02 / 73)


def test_rebin_matrix_for_a_fractional_ratio():
    np.testing.assert_allclose(rebin_matrix(3, 2), [[2 / 3, 1 / 3, 0], [0, 1 / 3, 2 / 3]])


def test_rebin_treats_channels_independently(galaxy):
    stack = np.stack([galaxy, 2 * galaxy])
    np.testing.assert_allclose(rebin(stack, 50, "flux")[1], 2 * rebin(galaxy, 50, "flux"))


def test_rebin_rejects_unknown_mode(galaxy):
    with pytest.raises(ValueError, match="conserve"):
        rebin(galaxy, 10, "energy")


@pytest.mark.parametrize("size", [6, 7])
@pytest.mark.parametrize("n", range(1, 14))
def test_crop_or_pad_puts_the_central_pixel_on_the_central_pixel(n, size):
    """For every combination of odd and even, cropping and padding: otherwise bands end up shifted by a pixel."""
    image = np.zeros((2, n, n))
    image[:, n // 2, n // 2] = 1
    out = crop_or_pad(image, size)
    assert out.shape == (2, size, size)
    assert out[0, size // 2, size // 2] == 1 and out.sum() == 2


def test_crop_or_pad_handles_axes_separately_and_copies():
    image = np.ones((10, 3))
    out = crop_or_pad(image, (4, 5), pad_value=7)
    assert out.shape == (4, 5) and (out == 7).sum() == 8
    same = crop_or_pad(image, (10, 3))
    same[:] = 0
    assert image.all()


@pytest.mark.parametrize("size", [0, 2.5, (3, 3, 3)])
def test_rejects_bad_sizes(size):
    with pytest.raises(ValueError, match="size"):
        crop_or_pad(np.ones((4, 4)), size)

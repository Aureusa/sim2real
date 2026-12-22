import numpy as np
import pytest

from sim2real import convolve, gaussian_psf, normalise_psf, psf_size


def test_delta_changes_nothing(galaxy, delta):
    np.testing.assert_allclose(convolve(galaxy, delta), galaxy, atol=1e-12)
    np.testing.assert_array_equal(convolve(galaxy, delta, method="direct"), galaxy)


@pytest.mark.parametrize("boundary", ["zero", "full", "reflect"])
def test_fft_and_direct_agree(galaxy, boundary):
    psf = gaussian_psf(3.0, 15)
    np.testing.assert_allclose(convolve(galaxy, psf, boundary, "fft"),
                               convolve(galaxy, psf, boundary, "direct"), atol=1e-12)


def test_a_point_becomes_the_psf_not_its_mirror_image():
    point = np.zeros((11, 11))
    point[5, 5] = 1
    psf = normalise_psf(np.arange(15.0).reshape(3, 5))
    np.testing.assert_allclose(convolve(point, psf)[4:7, 3:8], psf, atol=1e-15)


def test_gaussians_add_in_quadrature():
    blurred = convolve(gaussian_psf(6.0, 101), gaussian_psf(8.0, 101))
    assert psf_size(blurred) == pytest.approx(10.0, rel=1e-3)


def test_boundaries_at_the_frame_edge():
    image, psf = np.ones((20, 20)), gaussian_psf(4.0, 11)
    zero, full, reflect = (convolve(image, psf, b) for b in ("zero", "full", "reflect"))
    assert zero.sum() < 0.95 * image.sum()             # light spread over the edge is lost
    assert full.shape == (30, 30) and full.sum() == pytest.approx(image.sum())
    np.testing.assert_allclose(full[5:25, 5:25], zero)
    np.testing.assert_allclose(reflect, 1.0)           # a uniform sky stays uniform


def test_one_psf_per_channel(galaxy, delta):
    psfs = np.stack([delta, gaussian_psf(2.0, 5)])
    batch = np.stack([np.stack([galaxy, galaxy])] * 3)
    out = convolve(batch, psfs)
    assert out.shape == batch.shape
    np.testing.assert_allclose(out[2, 0], galaxy, atol=1e-12)
    np.testing.assert_allclose(out[1, 1], convolve(galaxy, psfs[1]), atol=1e-12)


def test_psf_that_does_not_fit_the_channels(galaxy, delta):
    with pytest.raises(ValueError, match="does not fit"):
        convolve(np.stack([galaxy] * 3), np.stack([delta] * 2))
    with pytest.raises(ValueError, match="does not fit"):
        convolve(galaxy, np.stack([delta] * 2))


@pytest.mark.parametrize("kwargs", [{"boundary": "wrap"}, {"method": "slow"}])
def test_rejects_unknown_options(galaxy, delta, kwargs):
    with pytest.raises(ValueError, match="must be one of"):
        convolve(galaxy, delta, **kwargs)


def test_psf_size_recovers_a_gaussian_and_ignores_the_normalisation():
    psf = gaussian_psf(6.0, 101)
    assert psf.sum() == pytest.approx(1)
    assert psf_size(7 * psf, pixel_scale=0.1) == pytest.approx(0.6, rel=1e-6)


@pytest.mark.parametrize("bad", [np.zeros((3, 3)), np.full((3, 3), np.nan), -np.ones((3, 3))])
def test_psf_that_cannot_be_normalised(bad):
    with pytest.raises(ValueError, match="sum|NaN"):
        normalise_psf(bad)


def test_rejects_input_that_would_go_wrong_silently(galaxy):
    with pytest.raises(ValueError, match="odd"):          # shifts the image by half a pixel
        convolve(galaxy, np.ones((4, 4)))
    broken = galaxy.copy()
    broken[3, 3] = np.nan                                 # an FFT spreads it over the whole image
    with pytest.raises(ValueError, match="NaN"):
        convolve(broken, gaussian_psf(2.0, 5))
    with pytest.raises(ValueError, match="masked"):       # NumPy would drop the mask
        convolve(np.ma.masked_greater(galaxy, 1.0), gaussian_psf(2.0, 5))
    with pytest.raises(ValueError, match="one 2D PSF"):
        psf_size(np.ones((3, 5, 5)))


@pytest.mark.parametrize("args", [(3.0, 10), (0.0, 11)])
def test_gaussian_rejects_bad_arguments(args):
    with pytest.raises(ValueError):
        gaussian_psf(*args)

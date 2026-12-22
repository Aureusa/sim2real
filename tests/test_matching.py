import warnings

import numpy as np
import pytest

from sim2real import convolve, gaussian_psf, kernel_residual, match_psfs, matching_kernel, psf_size

PSFS = {"blue": gaussian_psf(2.5, 41), "green": gaussian_psf(4.0, 41), "red": gaussian_psf(5.5, 41)}


def point_sources():
    """One star seen through each PSF, on a frame larger than the PSF."""
    star = np.zeros((101, 101))
    star[50, 50] = 100.0
    return {band: convolve(star, psf) for band, psf in PSFS.items()}


@pytest.mark.parametrize("method", ["pypher", "photutils"])
def test_kernel_turns_source_into_target(method):
    if method == "photutils":
        pytest.importorskip("photutils")
    kernel = matching_kernel(PSFS["blue"], PSFS["red"], method)
    assert kernel_residual(PSFS["blue"], PSFS["red"], kernel) < 0.02
    assert kernel.sum() == pytest.approx(1, abs=0.01)


def test_less_regularisation_follows_the_target_more_closely():
    residual = [kernel_residual(PSFS["green"], PSFS["red"], matching_kernel(PSFS["green"], PSFS["red"], regularisation=r))
                for r in (1e-2, 1e-4, 1e-6)]
    assert residual[0] > residual[1] > residual[2]


def test_stamps_of_different_size():
    kernel = matching_kernel(gaussian_psf(2.5, 21), PSFS["red"])
    assert kernel.shape == (41, 41)
    assert kernel_residual(gaussian_psf(2.5, 21), PSFS["red"], kernel) < 0.02


def test_flux_difference_is_kept_unless_normalised():
    assert matching_kernel(PSFS["blue"], 0.9 * PSFS["red"], normalise=False).sum() == pytest.approx(0.9, abs=0.01)
    assert matching_kernel(PSFS["blue"], 0.9 * PSFS["red"]).sum() == pytest.approx(1, abs=0.01)


def test_flux_does_not_depend_on_the_scale_of_the_psf_stamps():
    images = point_sources()
    result = match_psfs(images, {"blue": 7 * PSFS["blue"], "green": PSFS["green"], "red": PSFS["red"] / PSFS["red"].max()})
    for image in result.images.values():
        assert image.sum() == pytest.approx(100, rel=1e-3)
    assert max(result.residuals.values()) < 0.02


def test_default_target_is_the_broadest_band_and_stays_untouched():
    images = point_sources()
    result = match_psfs(images, PSFS)
    assert result.target == "red" and set(result.kernels) == set(result.residuals) == {"blue", "green"}
    np.testing.assert_array_equal(result.images["red"], images["red"].astype(np.float32))
    for band in ("blue", "green"):
        np.testing.assert_allclose(result.images[band], images["red"], atol=0.02 * images["red"].max())
    assert result.stack(["red", "blue"]).shape == (2, 101, 101) and result.stack().dtype == np.float32


def test_target_depends_on_the_bands_that_are_asked_for():
    images = point_sources()
    assert match_psfs({b: images[b] for b in ("blue", "green")}, PSFS).target == "green"


def test_a_common_psf_can_be_the_target():
    target = gaussian_psf(6.5, 41)
    result = match_psfs(point_sources(), PSFS, target=target)
    assert result.target is None and len(result.kernels) == 3
    for image in result.images.values():
        assert psf_size(image[30:71, 30:71]) == pytest.approx(psf_size(target), rel=0.03)


def test_warns_if_the_target_cannot_be_reached():
    with pytest.warns(UserWarning, match="differs from the target"):
        match_psfs(point_sources(), PSFS, target="blue")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        match_psfs(point_sources(), PSFS, target="blue", max_residual=None)


def test_flat_sky_stays_flat_to_the_edge():
    flat = {b: np.full((60, 60), 3.0) for b in PSFS}
    out = match_psfs(flat, PSFS).images["blue"]
    np.testing.assert_allclose(out, 3.0, rtol=0.01)
    assert np.ptp(out) < 1e-5


def test_rejects_bad_input():
    with pytest.raises(ValueError, match="odd"):
        matching_kernel(np.ones((4, 4)), PSFS["red"])
    with pytest.raises(ValueError, match="method"):
        matching_kernel(PSFS["blue"], PSFS["red"], method="magic")
    with pytest.raises(ValueError, match="no PSF"):
        match_psfs({"infrared": np.ones((9, 9))}, PSFS)
    with pytest.raises(ValueError, match="no PSF"):
        match_psfs(point_sources(), PSFS, target="infrared")

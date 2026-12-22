import numpy as np
import pytest

from sim2real import (add_photon_noise, aperture_variance_ratio, estimate_correlation_kernel, kernel_autocorrelation,
                      noise_autocorrelation, normalise_correlation_kernel, power_spectrum_kernel)
from sim2real.noise import correlate_noise
from sim2real.noise_estimation import correlation_kernel_from_autocorrelation

SMALL = np.array([[0.02, 0.1, 0.02], [0.1, 1.0, 0.1], [0.02, 0.1, 0.02]])


def box_sums(residual, box):
    n = len(residual) // box
    return residual[:n * box, :n * box].reshape(n, box, n, box).sum(axis=(1, 3))


def test_mean_and_variance_are_poisson():
    level, gain = 3.0, 200.0
    residual = add_photon_noise(np.full((400, 400), level), gain, rng=1) - level
    assert abs(residual.mean()) < 4 * np.sqrt(level / gain) / 400
    assert residual.var() == pytest.approx(level / gain, rel=0.02)


def test_detected_photons_are_whole_numbers():
    noisy = add_photon_noise(np.full((50, 50), 0.5), 10.0, rng=0)
    np.testing.assert_allclose(noisy * 10, np.round(noisy * 10), atol=1e-9)


def test_no_photons_no_noise_and_no_clipping():
    image = np.array([[-0.5, 0.0], [0.9, 0.9]])
    noisy = add_photon_noise(np.tile(image, (50, 50)), 5.0, rng=0)
    np.testing.assert_array_equal(noisy[::2, ::2], -0.5)
    np.testing.assert_array_equal(noisy[::2, 1::2], 0.0)
    assert noisy.max() > 1  # values in [0, 1] are not treated specially


def test_faint_flux_is_unbiased():
    noisy = add_photon_noise(np.full((1000, 1000), 0.01), 1.0, rng=2)
    assert noisy.mean() == pytest.approx(0.01, abs=4 * np.sqrt(0.01) / 1000)


def test_gain_per_channel():
    image = np.full((2, 300, 300), 4.0)
    variance = add_photon_noise(image, [10.0, 1000.0], rng=3).var(axis=(1, 2))
    np.testing.assert_allclose(variance, [0.4, 0.004], rtol=0.03)


def test_random_generators():
    image, state = np.full((20, 20), 5.0), np.random.get_state()[1].copy()
    a, b = (add_photon_noise(image, 1.0, rng=7) for _ in range(2))
    np.testing.assert_array_equal(a, b)
    rng = np.random.default_rng(7)
    np.testing.assert_array_equal(add_photon_noise(image, 1.0, rng), a)
    assert not np.array_equal(add_photon_noise(image, 1.0, rng), a)  # a generator moves on
    legacy = add_photon_noise(image, 1.0, np.random.RandomState(7))
    np.testing.assert_array_equal(legacy, np.random.RandomState(7).poisson(image))
    np.testing.assert_array_equal(np.random.get_state()[1], state)   # the global generator is untouched


@pytest.mark.parametrize("norm", ["aperture", "variance"])
def test_kernel_norm_decides_which_variance_is_kept(norm):
    level, gain, box = 5.0, 100.0, 12
    out = add_photon_noise(np.full((1200, 1200), level), gain, 8, SMALL, norm)
    k, residual = normalise_correlation_kernel(SMALL, norm), out - level
    assert residual.var() == pytest.approx(level / gain * (k ** 2).sum(), rel=0.03)
    ratio = box_sums(residual, box).var() / (level * box ** 2 / gain)
    assert ratio == pytest.approx(k.sum() ** 2, rel=0.08)
    assert k.sum() ** 2 == pytest.approx(1.0) if norm == "aperture" else k.sum() ** 2 > 2


def test_correlated_noise_is_as_strong_at_the_edge_as_inside():
    kernel = np.ones((7, 7))
    residual = add_photon_noise(np.full((20000, 12, 12), 100.0), 1.0, 4, kernel)[:] - 100
    variance = residual.var(axis=0)
    np.testing.assert_allclose(variance / (100 / 49), 1.0, atol=0.06)


def test_noise_kernel_keeps_its_orientation():
    vertical = np.zeros((5, 5))
    vertical[:, 2] = 1
    residual = add_photon_noise(np.full((300, 300), 50.0), 1.0, 5, vertical) - 50
    acf = noise_autocorrelation(residual, max_lag=1)
    assert acf[2, 1] == pytest.approx(0.8, abs=0.03) and acf[1, 2] == pytest.approx(0, abs=0.03)


def test_channels_are_not_mixed():
    noise = np.zeros((2, 9, 9))
    noise[0, 4, 4] = 1
    out = correlate_noise(noise, SMALL)
    np.testing.assert_allclose(out[0, 3:6, 3:6], SMALL)
    assert not out[1].any()


@pytest.mark.parametrize("kwargs, message", [
    ({"gain": 0}, "gain"), ({"gain": [1.0, 2.0]}, "gain"), ({"gain": np.nan}, "gain"), ({"gain": np.ones((1, 2))}, "gain"),
    ({"gain": 1, "correlation_kernel": np.zeros((3, 3))}, "norm"),
    ({"gain": 1, "correlation_kernel": np.ones(3)}, "2D"),
    ({"gain": 1, "correlation_kernel": SMALL, "kernel_norm": "peak"}, "mode")])
def test_rejects_bad_input(kwargs, message):
    with pytest.raises(ValueError, match=message):
        add_photon_noise(np.ones((5, 5)), **kwargs)


# --------------------------------------------------------------------------------------------- estimating the kernel

def sky(kernel, n=6, size=256, seed=10):
    white = np.random.default_rng(seed).normal(size=(n, size, size))
    return correlate_noise(white, normalise_correlation_kernel(kernel, "variance"))


def test_white_noise_is_uncorrelated():
    white = np.random.default_rng(1).normal(size=(4, 250, 250))
    expected = np.zeros((5, 5))
    expected[2, 2] = 1
    np.testing.assert_allclose(noise_autocorrelation(white, max_lag=2), expected, atol=0.01)
    np.testing.assert_allclose(aperture_variance_ratio(white, [1, 5, 11]), 1.0, atol=0.12)


def test_power_spectrum_kernel_reproduces_long_range_correlation():
    box = np.ones((9, 9))
    patches = sky(box)
    kernel, acf = power_spectrum_kernel(patches, size=25)
    assert kernel.shape == (25, 25) and acf.shape == (3, 3) and (kernel ** 2).sum() == pytest.approx(1)
    assert kernel.sum() ** 2 == pytest.approx(81, rel=0.15)
    d = [3, 9, 15]
    np.testing.assert_allclose(aperture_variance_ratio(sky(kernel, seed=11), d), aperture_variance_ratio(patches, d),
                               rtol=0.2)
    short, _ = estimate_correlation_kernel(patches)
    assert short.sum() ** 2 < 0.5 * 81  # the short-lag fit misses most of it, as documented


def test_warns_about_too_little_sky():
    with pytest.warns(UserWarning, match="larger patch"):
        power_spectrum_kernel(sky(SMALL, n=1, size=128), size=25)


@pytest.mark.parametrize("estimate", [power_spectrum_kernel, estimate_correlation_kernel])
def test_masked_sources_do_not_change_the_estimate(estimate):
    patches = sky(SMALL)
    mask = np.ones(patches.shape, dtype=bool)
    mask[:, 100:120, 100:120] = False
    patches[~mask] = 1e3
    patches[0, 0, 0] = np.nan
    np.testing.assert_allclose(estimate(patches, mask)[1], kernel_autocorrelation(SMALL, 1), atol=0.015)


def test_kernel_from_autocorrelation_inverts_kernel_autocorrelation():
    target = np.array([[0.05, 0.2, 0.05], [0.2, 1.0, 0.2], [0.05, 0.2, 0.05]])
    kernel = correlation_kernel_from_autocorrelation(target, size=5)
    np.testing.assert_allclose(kernel_autocorrelation(kernel, 1), target, atol=0.005)


def test_kernel_autocorrelation_beyond_the_kernel_is_zero():
    acf = kernel_autocorrelation(SMALL, 4)
    assert acf.shape == (9, 9) and acf[4, 4] == pytest.approx(1) and not acf[0].any()


def test_estimators_reject_bad_input():
    with pytest.raises(ValueError, match="odd"):
        power_spectrum_kernel(np.ones((30, 30)), size=4)
    with pytest.raises(ValueError, match="larger"):
        power_spectrum_kernel(np.random.default_rng(0).normal(size=(9, 9)), size=11)
    with pytest.raises(ValueError, match="usable"):
        noise_autocorrelation(np.full((9, 9), np.nan))
    assert np.isnan(aperture_variance_ratio(np.random.default_rng(0).normal(size=(9, 9)), 9)[0])


@pytest.mark.parametrize("shape", [(5, 5), (1, 5, 5), (4, 1, 5, 5)])
def test_a_gain_list_cannot_add_channels(shape):
    with pytest.raises(ValueError, match="does not fit"):
        add_photon_noise(np.ones(shape), [1.0, 2.0, 3.0])

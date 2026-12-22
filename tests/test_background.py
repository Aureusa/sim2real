import numpy as np
import pytest

from sim2real import embed, rescale_noise


def test_light_adds_and_inputs_survive():
    image, sky = np.ones((2, 4, 4)), np.arange(16.0).reshape(4, 4)
    out = embed(image, sky)
    np.testing.assert_array_equal(out[1], sky + 1)
    assert image.max() == 1 and sky[0, 0] == 0


@pytest.mark.parametrize("shape", [(3, 3), (1, 1), (3, 4, 4), (1, 2, 4, 4)])
def test_background_that_does_not_fit(shape):
    with pytest.raises(ValueError, match="does not fit"):
        embed(np.ones((2, 4, 4)), np.ones(shape))


def test_rescale_noise_per_channel():
    sky = np.random.default_rng(3).normal(0, [[[5.0]], [[20.0]]], (2, 200, 200))
    np.testing.assert_allclose(rescale_noise(sky, [0.1, 0.3]).std(axis=(1, 2)), [0.1, 0.3], rtol=0.03)
    np.testing.assert_allclose(rescale_noise(sky, 1.0, current=[5.0, 20.0])[1], sky[1] / 20)


def test_rescale_needs_noise():
    with pytest.raises(ValueError, match="noise"):
        rescale_noise(np.zeros((10, 10)), 1.0)

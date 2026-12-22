import astropy.units as u
import numpy as np
import pytest

from sim2real import (AddBackground, Clip, Convolve, CropOrPad, Observation, PhotonNoise, Pipeline, Rebin, Simulation,
                      add_photon_noise, build_pipeline, convolve, crop_or_pad, gaussian_psf, observe,
                      physical_pixel_size, rebin)

STANDARD = ["input", "rebinned", "convolved", "cropped", "noisy", "embedded", "final"]


@pytest.fixture
def simulation(cosmology):
    return Simulation(0.2 * u.kpc, redshift=0.5, cosmology=cosmology)


def observation(**changes):
    settings = dict(pixel_scale=0.1 * u.arcsec, psf=gaussian_psf(2.0, 11), output_size=64, gain=50.0,
                    background=np.random.default_rng(0).normal(0, 0.05, (64, 64)))
    return Observation(**{**settings, **changes})


def test_standard_chain(galaxy, simulation):
    obs = observation()
    stages = observe(galaxy, simulation, obs, rng=1, return_stages=True)
    assert list(stages) == STANDARD
    assert stages["final"].shape == (64, 64) and stages["final"].dtype == np.float32
    np.testing.assert_allclose(stages["final"], stages["noisy"] + obs.background, rtol=1e-6)
    np.testing.assert_array_equal(observe(galaxy, simulation, obs, rng=1), stages["final"])
    assert not np.array_equal(observe(galaxy, simulation, obs, rng=2), stages["final"])


def test_flux_is_conserved_without_noise_and_sky(galaxy, simulation):
    clean = observation(gain=None, background=None, output_size=200)
    assert observe(galaxy, simulation, clean).sum() == pytest.approx(galaxy.sum(), rel=1e-4)


def test_steps_without_data_are_left_out(galaxy, simulation):
    stages = observe(galaxy, simulation, observation(gain=None, background=None), return_stages=True)
    assert list(stages) == ["input", "rebinned", "convolved", "cropped", "final"]
    with pytest.raises(ValueError, match="without a gain"):
        build_pipeline(simulation, observation(gain=None, noise_kernel=np.ones((3, 3))))


def test_light_at_the_frame_edge(cosmology):
    """Light that the PSF spreads beyond the simulated frame must not be lost (it is with boundary="zero")."""
    image = np.zeros((40, 40))
    image[0, 20] = 1.0
    sim = Simulation(0.1 * u.arcsec)  # an image already on the sky needs no redshift
    obs = observation(gain=None, background=None)
    assert observe(image, sim, obs).sum() == pytest.approx(1, abs=1e-6)
    assert convolve(image, obs.psf, boundary="zero").sum() < 0.75


@pytest.mark.parametrize("n", [100, 101])
@pytest.mark.parametrize("size", [120, 121])
def test_position_does_not_depend_on_the_size_of_the_psf_stamp(n, size):
    """The image grows with the PSF stamp, from smaller to larger than the output; bands must stay aligned."""
    image = np.zeros((n, n))
    image[n // 2, n // 2] = 1
    for stamp in (3, 11, 19, 21, 23, 41):
        obs = observation(psf=gaussian_psf(2.0, stamp), output_size=size, gain=None, background=None)
        out = observe(image, Simulation(0.1 * u.arcsec), obs)
        assert np.unravel_index(out.argmax(), out.shape) == (size // 2, size // 2), stamp


def test_observe_uses_every_setting(cosmology):
    """observe() against the functions called by hand, with settings that all differ from the defaults."""
    rng = np.random.default_rng(5)
    image, psf, sky = rng.random((90, 140)) * 50, rng.random((5, 9)), rng.normal(size=(40, 60))
    kernel = rng.random((3, 5))
    sim = Simulation(0.3 * u.kpc, 0.8, cosmology, conserve="surface_brightness")
    out = observe(image, sim, Observation(0.12 * u.arcsec, psf, (40, 60), 3.0, kernel, "variance", sky), rng=9)
    factor = 0.3 / physical_pixel_size(0.12 * u.arcsec, 0.8, cosmology).value
    by_hand = rebin(image, (round(90 * factor), round(140 * factor)), "surface_brightness")
    by_hand = crop_or_pad(convolve(by_hand, psf / psf.sum(), "full"), (40, 60))
    by_hand = add_photon_noise(by_hand, 3.0, 9, kernel, "variance") + sky
    np.testing.assert_array_equal(out, by_hand.astype(np.float32))


def test_convolve_step_can_leave_the_psf_alone(galaxy, delta):
    out = Pipeline([Convolve(3 * delta, normalise=False, boundary="zero")])(galaxy)
    np.testing.assert_allclose(out, 3 * galaxy, rtol=1e-5)


def test_two_dimensional_channel_and_batch_input_agree(galaxy, simulation):
    obs = observation(gain=None)
    single = observe(galaxy, simulation, obs)
    batch = observe(np.broadcast_to(galaxy, (2, 3, 200, 200)), simulation, obs)
    assert batch.shape == (2, 3, 64, 64)
    np.testing.assert_allclose(batch[1, 2], single, atol=1e-6)


def test_rectangular_output(galaxy, simulation):
    out = observe(galaxy, simulation, observation(output_size=(30, 50), background=np.zeros((30, 50))))
    assert out.shape == (30, 50)


def test_input_is_not_modified_and_nothing_is_shared(galaxy, simulation):
    before = galaxy.copy()
    observe(galaxy, simulation, observation(), rng=0)
    np.testing.assert_array_equal(galaxy, before)

    class InPlace:
        name = "in place"

        def apply(self, image, rng):
            image *= 0.5
            return image

    Pipeline([InPlace()])(galaxy)
    np.testing.assert_array_equal(galaxy, before)
    out = Pipeline([], dtype=np.float64)(galaxy)
    out[:] = 0
    np.testing.assert_array_equal(galaxy, before)


def test_background_has_to_match_the_output(galaxy, simulation):
    with pytest.raises(ValueError, match="does not fit"):
        observe(galaxy, simulation, observation(background=np.zeros((32, 32))))


def test_custom_pipeline_with_a_step_of_your_own(galaxy):
    class Vignetting:
        name = "vignetted"

        def apply(self, image, rng):
            return 0.5 * image

    pipeline = Pipeline([Rebin(0.05 * u.arcsec, 0.1 * u.arcsec), Convolve(gaussian_psf(2.0, 11)), CropOrPad(64),
                         Vignetting(), PhotonNoise(10.0), AddBackground(np.zeros((64, 64)))])
    assert "Convolve -> CropOrPad -> Vignetting" in repr(pipeline)
    stages = pipeline(galaxy, rng=0, return_stages=True)
    np.testing.assert_array_equal(stages["vignetted"], 0.5 * stages["cropped"])


def test_display_images_with_rescaled_sky():
    sky = np.random.default_rng(1).normal(0, 30.0, (64, 64))
    out = Pipeline([Clip(0, 1), AddBackground(sky, sigma=0.01)])(np.full((64, 64), 1.5))
    assert out.mean() == pytest.approx(1, abs=0.01) and out.std() == pytest.approx(0.01, rel=0.1)


def test_pipeline_rejects_bad_steps():
    with pytest.raises(TypeError, match="not a step"):
        Pipeline([lambda image: image])
    with pytest.raises(ValueError, match="unique"):
        Pipeline([Clip(), Clip()])
    with pytest.raises(ValueError, match="dimensions"):
        Pipeline([])(np.ones(5))


def test_reference_image(galaxy, cosmology):
    """
    Guards against silent changes: ``reference.npz`` was made with the original code this package was extracted from
    (``tests/make_reference.py``). Compared to a tolerance, as FFT and BLAS differ between machines in the last digits.
    """
    from pathlib import Path

    ref = np.load(Path(__file__).with_name("reference.npz"))
    pipeline = Pipeline([Rebin(0.2 * u.kpc, 0.1 * u.arcsec, float(ref["z"]), cosmology),
                         Convolve(ref["psf"], boundary="zero"),  # the original lost light at the frame edge
                         CropOrPad(96), PhotonNoise(float(ref["gain"]), ref["kernel"]), AddBackground(ref["sky"])])
    out = pipeline(ref["image"], rng=np.random.RandomState(int(ref["seed"])))
    np.testing.assert_allclose(out, ref["final"], atol=1e-6 * np.abs(ref["final"]).max())

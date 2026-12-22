import numpy as np
import pytest

from sim2real import absolute_to_apparent, counts_to_magnitude, maggies_to_counts, surface_brightness_to_flux


def test_known_magnitude_survives_the_whole_chain(cosmology):
    """A galaxy of absolute magnitude -21 must come out at m = M + DM - 2.5 log10(1 + z)."""
    z, zeropoint, area = 0.5, 24.6, 0.0002 ** 2
    image = np.full((10, 10), 10 ** (0.4 * 21) / 100 / area)
    flux = absolute_to_apparent(surface_brightness_to_flux(image, area), z, cosmology, apply_bandwidth_factor=True)
    m = counts_to_magnitude(maggies_to_counts(flux, zeropoint).sum(), zeropoint)
    assert m == pytest.approx(-21 + cosmology.distmod(z).value - 2.5 * np.log10(1 + z), abs=1e-10)


def test_bandwidth_factor_is_exactly_one_plus_z_and_has_to_be_chosen(cosmology):
    yes = absolute_to_apparent(1.0, 1.0, cosmology, apply_bandwidth_factor=True)
    no = absolute_to_apparent(1.0, 1.0, cosmology, apply_bandwidth_factor=False)
    assert yes / no == pytest.approx(2.0)
    with pytest.raises(TypeError):
        absolute_to_apparent(1.0, 1.0, cosmology)


def test_surface_brightness_dims_as_one_plus_z_to_the_minus_three(cosmology):
    def observed(z):  # flux of a fixed physical area per solid angle
        solid_angle = 1 / cosmology.angular_diameter_distance(z).value ** 2
        return absolute_to_apparent(1.0, z, cosmology, apply_bandwidth_factor=True) / solid_angle
    assert observed(2.0) / observed(0.5) == pytest.approx((3.0 / 1.5) ** -3, rel=1e-6)


def test_magnitude_of_nothing_is_infinite():
    np.testing.assert_array_equal(counts_to_magnitude([1.0, 0.0, -1.0], 25.0), [25.0, np.inf, np.inf])
    with pytest.raises(ValueError, match="NaN"):
        counts_to_magnitude(np.nan, 25.0)


def test_units_are_not_dropped_silently():
    import astropy.units as u
    with pytest.raises(TypeError, match="Quantity"):
        surface_brightness_to_flux(np.ones((3, 3)), (0.2 * u.kpc) ** 2)
    with pytest.raises(TypeError, match="Quantity"):
        maggies_to_counts(1 * u.mJy, 25.0)


@pytest.mark.parametrize("z", [0, -1, np.nan])
def test_rejects_bad_redshift(cosmology, z):
    with pytest.raises(ValueError, match="redshift"):
        absolute_to_apparent(1.0, z, cosmology, apply_bandwidth_factor=True)

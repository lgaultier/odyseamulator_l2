import numpy

from odyseamulator_l2 import swath_sampling, utils


def test_normalize_to_180():
    angle = numpy.array([0., 180., -180., 181., 540., -90., 360., numpy.nan])
    out = utils.normalizeTo180(angle)
    expected = [0., 180., 180., -179., 180., -90., 0., numpy.nan]
    numpy.testing.assert_allclose(out, expected)
    # arrays are modified in place
    assert out is angle


def test_normalize_to_180_read_only_input():
    angle = numpy.broadcast_to(numpy.array([270.]), (2, 1))
    numpy.testing.assert_allclose(utils.normalizeTo180(angle), -90.)


def great_circle(n=50):
    """Points along an oblique great circle, in degrees."""
    s = numpy.linspace(0.1, 0.4, n)
    inc = numpy.deg2rad(60)
    lat = numpy.arcsin(numpy.sin(inc) * numpy.sin(s))
    lon = numpy.arctan2(numpy.cos(inc) * numpy.sin(s), numpy.cos(s))
    return numpy.rad2deg(lat), numpy.rad2deg(lon)


def test_first_bearing_is_not_left_at_zero():
    lat, lon = great_circle()
    deg = utils.getBearing(numpy.deg2rad(lat), numpy.deg2rad(lon))
    rad = swath_sampling.getBearing(numpy.deg2rad(lat), numpy.deg2rad(lon))
    numpy.testing.assert_allclose(numpy.rad2deg(rad), deg, atol=1e-8)
    # the first bearing continues the trend of the next ones
    assert abs(deg[1]) > 10
    assert abs((deg[0] - deg[1]) - (deg[1] - deg[2])) < 0.01


def test_encoder_is_positive_on_positive_cross_track():
    cross_track = numpy.arange(-10, 11.)
    fore, aft = utils.computeEncoderByXT(cross_track)
    assert fore[0] == -90 and fore[-1] == 90
    numpy.testing.assert_allclose(fore[10], 0, atol=1e-10)
    numpy.testing.assert_allclose(utils.normalizeTo180(180 - fore), aft)

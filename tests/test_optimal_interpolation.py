import numpy

from odyseamulator_l2.optimal_interpolation import perform_oi_on_l3


def radials(u, v, angle_deg):
    angle = numpy.deg2rad(angle_deg)
    return u * numpy.cos(angle) + v * numpy.sin(angle)


def test_retrieval_gives_back_the_vector():
    rng = numpy.random.default_rng(0)
    shape = (20, 30)
    u, v = rng.normal(size=shape), rng.normal(size=shape)
    angle_fore = rng.uniform(-180, 180, shape)
    # keep the two looks at least 10 degrees away from (anti)parallel
    angle_aft = angle_fore + rng.uniform(10, 170, shape)
    obs = {'radial_angle_fore': angle_fore, 'radial_angle_aft': angle_aft,
           'ur_fore': radials(u, v, angle_fore),
           'ur_aft': radials(u, v, angle_aft)}
    out = perform_oi_on_l3(obs, ('ur',))
    numpy.testing.assert_allclose(out['ur_eastward'], u, atol=1e-10)
    numpy.testing.assert_allclose(out['ur_northward'], v, atol=1e-10)


def test_parallel_looks_give_nan():
    angle_fore = numpy.array([[30., 30., 30.]])
    angle_aft = numpy.array([[30., 210., 120.]])  # same, opposite, 90 deg
    obs = {'radial_angle_fore': angle_fore, 'radial_angle_aft': angle_aft,
           'ur_fore': numpy.ones((1, 3)), 'ur_aft': numpy.ones((1, 3))}
    out = perform_oi_on_l3(obs, ('ur',))
    for key in ('ur_eastward', 'ur_northward'):
        assert numpy.isnan(out[key][0, :2]).all()
        assert numpy.isfinite(out[key][0, 2])

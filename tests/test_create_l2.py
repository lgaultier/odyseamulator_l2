import glob
import os

import numpy
import xarray

from odyseamulator_l2 import create_l2, read_data, save_swath
from conftest import GLOBAL_BOX, write_config

PARAMS = """
import datetime
orbit_file = r'{data_dir}/orbit_ECEF.txt'
config_file = r'{config}'
lut_fn = r'{data_dir}/lut.npz'
sigma_vr = 'sigma_vr'
var_current = ('SSU', 'SSV')
year_ref = 2020
start_time = datetime.datetime(2020, 1, 1)
end_time = datetime.datetime(2020, 1, 2)
path_model = r'{data_dir}/model.nc'
bounding_box = {box}
pattern_out = 'test'
path_out = r'{path_out}'
{extra}
"""


class FakeInterpolator:
    """Stands for the noise lookup table, keeps what it was asked for."""
    def __init__(self, sigma=1.):
        self.sigma = sigma

    def __call__(self, points):
        self.points = points
        return numpy.full(len(points[0]), self.sigma)


def swath(shape=(2, 3)):
    names = ('encoder_fore', 'encoder_aft', 'azimuth_fore', 'azimuth_aft',
             'ur_nonoise_fore', 'ur_nonoise_aft')
    return xarray.Dataset({name: (('along_track', 'cross_track'),
                                  numpy.zeros(shape)) for name in names})


def model(u, v):
    lon = numpy.arange(-180, 180, 2.)
    lat = numpy.arange(-90, 90.5, 2.)
    time = numpy.arange('2019-12-31', '2020-01-03', numpy.timedelta64(12, 'h'),
                        dtype='datetime64[ns]')
    shape = (len(time), len(lat), len(lon))
    return xarray.Dataset({'u': (('time', 'lat', 'lon'), numpy.full(shape, u)),
                           'v': (('time', 'lat', 'lon'), numpy.full(shape, v))},
                          coords={'time': time, 'lat': lat, 'lon': lon})


def test_constant_wind_is_used():
    interpolator = FakeInterpolator()
    out = create_l2.error_on_swath(swath(), interpolator, wind=None,
                                   wind_norm=7, wind_dir=45)
    assert (out['wind_dir'].values == 45).all()
    assert (out['wind_speed'].values == 7).all()
    assert (interpolator.points[0] == 7).all()


def test_wind_speed_is_clipped_for_the_table_only():
    interpolator = FakeInterpolator()
    speed = numpy.array([[5., 19.5, 25.]])
    wind = xarray.Dataset({'norm': (('along_track', 'cross_track'), speed),
                           'direction': (('along_track', 'cross_track'),
                                         numpy.zeros((1, 3)))})
    out = create_l2.error_on_swath(swath((1, 3)), interpolator, wind=wind)
    numpy.testing.assert_array_equal(interpolator.points[0], [5, 19, 19])
    numpy.testing.assert_array_equal(out['wind_speed'].values[0],
                                     [5, 19.5, 25])
    numpy.testing.assert_array_equal(wind['norm'].values[0], [5, 19.5, 25])


def test_retrieval_without_noise_gives_back_the_model(passes):
    orbit = passes[1].isel(along_track=slice(500, 600)).copy()
    out = create_l2.interp_model(orbit, model(0.3, -0.7), GLOBAL_BOX, 'u', 'v')
    out = create_l2.error_on_swath(out, FakeInterpolator(sigma=0.))
    out = create_l2.make_oi(out)
    # the two edge columns have identical fore and aft looks
    inner = slice(2, -2)
    numpy.testing.assert_allclose(out['ur_nonoise_eastward'].values[:, inner],
                                  0.3, atol=1e-6)
    numpy.testing.assert_allclose(out['ur_nonoise_northward'].values[:, inner],
                                  -0.7, atol=1e-6)
    assert numpy.isnan(out['ur_nonoise_eastward'].values[:, [0, -1]]).all()


def test_interp_model_with_box_in_0_360(passes):
    orbit = passes[1].isel(along_track=slice(500, 600)).copy()
    out = create_l2.interp_model(orbit, model(0.3, -0.7), [0, 360, -90, 90],
                                 'u', 'v')
    assert out is not None
    numpy.testing.assert_allclose(out['u_model'].values, 0.3)
    assert numpy.abs(out['lon'].values).max() <= 180


def write_params(tmp_path, data_dir, name, box, npass, extra='',
                 nsec_cycle=20000):
    config = os.path.join(tmp_path, f'config_{name}.yaml')
    write_config(config, npass=npass, nsec_cycle=nsec_cycle)
    path_out = os.path.join(tmp_path, f'out_{name}')
    # the parameter file is imported as a module: its name has to be unique
    params = os.path.join(tmp_path, f'params_odyseamulator_test_{name}.py')
    with open(params, 'w') as f:
        f.write(PARAMS.format(data_dir=data_dir, config=config, box=box,
                              path_out=path_out, extra=extra))
    return params, path_out


def written_passes(path_out, cycle):
    files = sorted(glob.glob(os.path.join(path_out, f'test_c{cycle:03d}_p*.nc')))
    return [int(os.path.basename(f)[-6:-3]) for f in files]


def test_cycle_stops_on_the_pass_number(tmp_path, data_dir, odysea):
    box = [-40, -10, 20, 45]
    npass = 12
    params, path_out = write_params(tmp_path, data_dir, 'regional', box, npass)
    create_l2.run(params, 0, 2)
    # passes of a regional box are numbered as in the global box
    import datetime
    orbits = odysea.getOrbits(datetime.datetime(2020, 1, 1),
                              datetime.datetime(2020, 1, 2),
                              bounding_box=box, set_azimuth=False)
    yielded = [int(o['number_of_pass'].values[0]) for o in orbits]
    expected = [number for number in yielded if number < npass]
    assert 0 < len(expected) < npass
    assert len(yielded) > len(expected)
    assert written_passes(path_out, 0) == expected
    assert written_passes(path_out, 1) == expected
    name = f'test_c{{:03d}}_p{expected[0]:03d}.nc'
    with xarray.open_dataset(os.path.join(path_out, name.format(0))) as c0, \
            xarray.open_dataset(os.path.join(path_out, name.format(1))) as c1:
        shift = (c1['time'].values[0] - c0['time'].values[0])
        assert shift == numpy.timedelta64(20000, 's')
        numpy.testing.assert_array_equal(c0['lat'].values, c1['lat'].values)


def test_orbit_followed_without_repeating(tmp_path, data_dir, odysea):
    box = [-40, -10, 20, 45]
    npass = 12
    # the duration of the cycle is not needed in that case
    params, path_out = write_params(tmp_path, data_dir, 'norepeat', box, npass,
                                    extra='repeat_cycle = False',
                                    nsec_cycle=None)
    create_l2.run(params, 0, 2)
    import datetime
    orbits = {int(o['number_of_pass'].values[0]): o
              for o in odysea.getOrbits(datetime.datetime(2020, 1, 1),
                                        datetime.datetime(2020, 1, 2),
                                        bounding_box=box)}
    for cycle in (0, 1):
        expected = [number - cycle * npass for number in orbits
                    if cycle * npass <= number < (cycle + 1) * npass]
        # a pass selected with the margin of the box is not written when
        # it turns out to be outside of the box
        written = written_passes(path_out, cycle)
        assert len(written) > 0
        assert set(written) <= set(expected)
        # passes are at the place and at the time given by the orbit
        number = written[0]
        orbit = orbits[number + cycle * npass]
        name = f'test_c{cycle:03d}_p{number:03d}.nc'
        with xarray.open_dataset(os.path.join(path_out, name)) as ds:
            # the file holds the rows of the pass that are inside the box
            row = int(numpy.argmin(numpy.abs(orbit['lat'].values[:, 0]
                                             - ds['lat'].values[0, 0])))
            rows = slice(row, row + ds.sizes['along_track'])
            numpy.testing.assert_allclose(ds['lat'].values,
                                          orbit['lat'].values[rows],
                                          atol=1e-5)
            numpy.testing.assert_array_equal(
                ds['time'].values, orbit['sample_time'].values[rows, 0])
    # the second cycle comes after the first one
    with xarray.open_dataset(sorted(glob.glob(os.path.join(
            path_out, 'test_c000_p*.nc')))[0]) as c0, \
            xarray.open_dataset(sorted(glob.glob(os.path.join(
                path_out, 'test_c001_p*.nc')))[0]) as c1:
        assert c1['time'].values[0] > c0['time'].values[-1]


def test_no_repeat_from_saved_swath(tmp_path, data_dir):
    box = [-40, -10, 20, 45]
    params, path_out = write_params(tmp_path, data_dir, 'nr_direct', box, 12,
                                    extra='repeat_cycle = False')
    create_l2.run(params, 1, 2)
    pickle_file = os.path.join(tmp_path, 'swath_nr.pkl')
    params_saved, path_saved = write_params(
        tmp_path, data_dir, 'nr_saved', box, 12,
        extra=f"repeat_cycle = False\npickle_swath = r'{pickle_file}'")
    save_swath.run(params_saved, 0, 1)
    create_l2.run(params_saved, 1, 2)
    assert len(written_passes(path_out, 1)) > 0
    assert written_passes(path_saved, 1) == written_passes(path_out, 1)
    name = os.path.basename(sorted(glob.glob(os.path.join(path_out, '*.nc')))[0])
    with xarray.open_dataset(os.path.join(path_out, name)) as direct, \
            xarray.open_dataset(os.path.join(path_saved, name)) as saved:
        for var in ('lat', 'lon', 'time'):
            numpy.testing.assert_array_equal(direct[var].values,
                                             saved[var].values)


def test_run_from_saved_swath(tmp_path, data_dir):
    box = [-40, -10, 20, 45]
    params, path_out = write_params(tmp_path, data_dir, 'direct', box, 12)
    create_l2.run(params, 0, 1)
    pickle_file = os.path.join(tmp_path, 'swath.pkl')
    params_saved, path_saved = write_params(
        tmp_path, data_dir, 'saved', box, 12,
        extra=f"pickle_swath = r'{pickle_file}'")
    save_swath.run(params_saved, 0, 1)
    assert os.path.exists(pickle_file)
    create_l2.run(params_saved, 0, 2)
    assert written_passes(path_saved, 0) == written_passes(path_out, 0)
    assert written_passes(path_saved, 1) == written_passes(path_out, 0)
    name = os.path.basename(sorted(glob.glob(os.path.join(path_out, '*.nc')))[0])
    with xarray.open_dataset(os.path.join(path_out, name)) as direct, \
            xarray.open_dataset(os.path.join(path_saved, name)) as saved:
        for var in ('lat', 'lon', 'time', 'ur_nonoise_eastward', 'u_model'):
            numpy.testing.assert_array_equal(direct[var].values,
                                             saved[var].values)


def model_of_longitude(lon):
    """Model on a global grid: u = cos(lon), v = sin(lon)."""
    lat = numpy.arange(-90, 90.5, 2.)
    time = numpy.arange('2019-12-31', '2020-01-03', numpy.timedelta64(12, 'h'),
                        dtype='datetime64[ns]')
    shape = (len(time), len(lat), len(lon))
    u = numpy.broadcast_to(numpy.cos(numpy.deg2rad(lon)), shape)
    v = numpy.broadcast_to(numpy.sin(numpy.deg2rad(lon)), shape)
    return xarray.Dataset({'u': (('time', 'lat', 'lon'), u.copy()),
                           'v': (('time', 'lat', 'lon'), v.copy())},
                          coords={'time': time, 'lat': lat, 'lon': lon})


def swath_on_all_longitudes():
    """Swath-like dataset that covers all the longitudes, dateline included."""
    lon = numpy.linspace(-180, 180, 721)
    lat = numpy.linspace(-80, 80, 5)
    lon2d, lat2d = numpy.meshgrid(lon, lat)
    time = numpy.full(lon2d.shape, numpy.datetime64('2020-01-01T06:00:00'))
    dims = ('along_track', 'cross_track')
    return xarray.Dataset({'lon': (dims, lon2d), 'lat': (dims, lat2d),
                           'sample_time': (dims, time)})


def check_all_longitudes(model, chunked=False):
    orbit = swath_on_all_longitudes()
    if chunked:
        model = model.chunk({'time': 2})
    out = read_data.colocateSwathCurrents(model, orbit, 'u', 'v')
    lon = numpy.deg2rad(orbit['lon'].values)
    assert numpy.isfinite(out['u_model'].values).all()
    # linear interpolation of a cosine on a 2 degree grid
    numpy.testing.assert_allclose(out['u_model'].values, numpy.cos(lon),
                                  atol=2e-4)
    numpy.testing.assert_allclose(out['v_model'].values, numpy.sin(lon),
                                  atol=2e-4)


def test_model_is_periodic_in_longitude():
    check_all_longitudes(model_of_longitude(numpy.arange(-180, 180, 2.)))
    # grid that starts and ends one degree from the dateline
    check_all_longitudes(model_of_longitude(numpy.arange(-179, 180, 2.)))
    # grid that already contains both -180 and 180
    check_all_longitudes(model_of_longitude(numpy.arange(-180, 181, 2.)))
    # model read from files, as dask arrays
    check_all_longitudes(model_of_longitude(numpy.arange(-180, 180, 2.)),
                         chunked=True)


def test_regional_model_is_not_wrapped():
    regional = model_of_longitude(numpy.arange(-40, 0.5, 2.))
    assert read_data.wrap_longitude(regional['u'], 'lon').sizes['lon'] == 21
    glob_model = model_of_longitude(numpy.arange(-180, 180, 2.))
    wrapped = read_data.wrap_longitude(glob_model['u'], 'lon')
    assert wrapped.sizes['lon'] == 182
    assert wrapped['lon'].values[0] == -182 and wrapped['lon'].values[-1] == 180
    numpy.testing.assert_array_equal(wrapped.values[..., 0],
                                     glob_model['u'].values[..., -1])
    numpy.testing.assert_array_equal(wrapped.values[..., -1],
                                     glob_model['u'].values[..., 0])


def daily_model(first_day, last_day):
    time = numpy.arange(first_day, last_day, numpy.timedelta64(1, 'D'),
                        dtype='datetime64[ns]')
    return xarray.Dataset({'u': (('time',), numpy.arange(len(time)) * 1.)},
                          coords={'time': time})


def test_model_time_steps_around_the_period_are_kept():
    import datetime
    start = datetime.datetime(2020, 1, 10, 6)
    end = datetime.datetime(2020, 1, 12, 6)
    # daily fields at 12:00
    time = numpy.arange('2020-01-01T12', '2020-01-21T12',
                        numpy.timedelta64(1, 'D'), dtype='datetime64[ns]')
    model = xarray.Dataset({'u': (('time',), numpy.arange(len(time)) * 1.)},
                           coords={'time': time})
    out = read_data.select_time(model, start, end)
    # from the last step before 2020-01-10 00:00 to the first one after
    # 2020-01-13 00:00
    assert out['time'].values[0] == numpy.datetime64('2020-01-09T12')
    assert out['time'].values[-1] == numpy.datetime64('2020-01-13T12')
    # any time of the start and end days can be interpolated
    for date in ('2020-01-10T00:00', '2020-01-10T06:00', '2020-01-12T23:59'):
        value = out['u'].interp(time=numpy.datetime64(date, 'ns'))
        assert numpy.isfinite(value)


def test_model_time_selection_at_the_edges_of_the_model():
    import datetime
    import pytest
    model = daily_model('2020-01-01', '2020-01-11')
    # period larger than the model: all steps are kept
    out = read_data.select_time(model, datetime.datetime(2019, 12, 1),
                                datetime.datetime(2020, 3, 1))
    assert out.sizes['time'] == model.sizes['time']
    # one step in the period
    out = read_data.select_time(model, datetime.datetime(2020, 1, 5, 3),
                                datetime.datetime(2020, 1, 5, 9))
    assert list(out['u'].values) == [4., 5.]
    # no model at all in the period
    with pytest.raises(ValueError):
        read_data.select_time(model, datetime.datetime(2021, 1, 1),
                              datetime.datetime(2021, 1, 2))
    with pytest.raises(ValueError):
        read_data.select_time(model, datetime.datetime(2019, 1, 1),
                              datetime.datetime(2019, 1, 2))


def test_across_is_positive_eastward_and_along_northward(tmp_path, data_dir):
    """Model is (0.3, -0.2): across track positive, along track negative, for
    a descending pass (number 0) and an ascending one (number 1)."""
    params, path_out = write_params(tmp_path, data_dir, 'signs', GLOBAL_BOX, 2)
    create_l2.run(params, 0, 1)
    assert written_passes(path_out, 0) == [0, 1]
    for number, going_north in ((0, False), (1, True)):
        name = os.path.join(path_out, f'test_c000_p{number:03d}.nc')
        with xarray.open_dataset(name) as ds:
            mid = ds.sizes['cross_track'] // 2
            lat = ds['lat'].values[:, mid]
            row = int(numpy.argmin(numpy.abs(lat)))
            assert (lat[row + 50] > lat[row - 50]) == going_north
            rows = slice(row - 100, row + 100)
            across = ds['ur_nonoise_ac'].values[rows, 2:-2]
            along = ds['ur_nonoise_al'].values[rows, 2:-2]
            # the orbit is close to polar: at the equator across track is
            # mostly eastward and along track mostly northward
            assert 0.2 < numpy.nanmedian(across) < 0.36
            assert -0.27 < numpy.nanmedian(along) < -0.1
            numpy.testing.assert_allclose(across**2 + along**2,
                                          0.3**2 + 0.2**2, atol=1e-5)

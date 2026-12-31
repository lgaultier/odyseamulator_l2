"""Synthetic inputs shared by the tests: no external data is needed."""

import datetime
import os

import numpy
import pytest
import xarray

from odyseamulator_l2.swath_sampling import OdyseaSwath

START = datetime.datetime(2020, 1, 1)
END = datetime.datetime(2020, 1, 1, 12)
GLOBAL_BOX = [-180, 180, -90, 90]

CONFIG = """
IN_SWATH_RESOLUTION: 5000
SWATH_EDGE_GAP: .025
SWATH_CENTER_GAP: .025
SWATH_WIDTH: 1497000
ORBIT_HEIGHT: 800
NPASS: {npass}
"""


def write_orbit(path):
    """Circular orbit at 800 km, 98.6 deg of inclination, one day sampled
    every 120 s, in the format of the CNES ECEF ephemerides: time in days
    since 1950 (starting in 2031), x, y, z in m and three unused columns."""
    mu = 3.986004418e14
    radius = 6378137. + 800e3
    inc = numpy.deg2rad(98.6)
    period = 2 * numpy.pi * numpy.sqrt(radius**3 / mu)
    t = numpy.arange(0, 86400, 120.)
    u = 2 * numpy.pi * t / period
    xi = radius * numpy.cos(u)
    yi = radius * numpy.sin(u) * numpy.cos(inc)
    zi = radius * numpy.sin(u) * numpy.sin(inc)
    theta = 7.2921159e-5 * t
    x = xi * numpy.cos(theta) + yi * numpy.sin(theta)
    y = -xi * numpy.sin(theta) + yi * numpy.cos(theta)
    days = 29585 + t / 86400  # 2031-01-01 in days since 1950
    zeros = numpy.zeros(len(t))
    numpy.savetxt(path, numpy.c_[days, x, y, zi, zeros, zeros, zeros],
                  delimiter=' ', fmt='%.10f')


def write_config(path, npass=4, nsec_cycle=20000):
    with open(path, 'w') as f:
        f.write(CONFIG.format(npass=npass))
        if nsec_cycle is not None:
            f.write(f'NSEC_CYCLE: {nsec_cycle}\n')


def write_model(path, u=0.3, v=-0.2):
    lon = numpy.arange(-180, 180, 2.)
    lat = numpy.arange(-90, 90.5, 2.)
    time = numpy.arange('2019-12-31', '2020-01-04', numpy.timedelta64(12, 'h'),
                        dtype='datetime64[ns]')
    shape = (len(time), len(lat), len(lon))
    ds = xarray.Dataset({'SSU': (('time', 'lat', 'lon'), numpy.full(shape, u)),
                         'SSV': (('time', 'lat', 'lon'), numpy.full(shape, v))},
                        coords={'time': time, 'lat': lat, 'lon': lon})
    ds.to_netcdf(path)


def write_lut(path, sigma=0.1):
    wind_speed = numpy.arange(0, 21.)
    wind_dir = numpy.arange(-180, 181, 20.)
    encoder = numpy.arange(-180, 181, 10.)
    lut = numpy.full((len(wind_speed), len(wind_dir), len(encoder)), sigma)
    numpy.savez(path, sigma_vr=lut, wind_speed_range=wind_speed,
                wind_dir_range=wind_dir, encoder_angle_range=encoder)


@pytest.fixture(scope='session')
def data_dir(tmp_path_factory):
    path = tmp_path_factory.mktemp('data')
    write_orbit(os.path.join(path, 'orbit_ECEF.txt'))
    write_config(os.path.join(path, 'config.yaml'))
    write_model(os.path.join(path, 'model.nc'))
    write_lut(os.path.join(path, 'lut.npz'))
    return str(path)


@pytest.fixture(scope='session')
def odysea(data_dir):
    return OdyseaSwath(orbit_fname=os.path.join(data_dir, 'orbit_ECEF.txt'),
                       config_fname=os.path.join(data_dir, 'config.yaml'),
                       year_ref=2020)


@pytest.fixture(scope='session')
def passes(odysea):
    """First three passes of the global box."""
    orbits = odysea.getOrbits(START, END, bounding_box=GLOBAL_BOX)
    return [next(orbits) for _ in range(3)]


def bearing(lat1, lon1, lat2, lon2):
    """Bearing from point 1 to point 2, degrees clockwise from the North."""
    lat1, lon1, lat2, lon2 = map(numpy.deg2rad, (lat1, lon1, lat2, lon2))
    x = numpy.cos(lat2) * numpy.sin(lon2 - lon1)
    y = (numpy.cos(lat1) * numpy.sin(lat2)
         - numpy.sin(lat1) * numpy.cos(lat2) * numpy.cos(lon2 - lon1))
    return numpy.rad2deg(numpy.arctan2(x, y))


def distance_km(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(numpy.deg2rad, (lat1, lon1, lat2, lon2))
    a = (numpy.sin((lat2 - lat1) / 2)**2
         + numpy.cos(lat1) * numpy.cos(lat2) * numpy.sin((lon2 - lon1) / 2)**2)
    return 2 * 6371. * numpy.arcsin(numpy.sqrt(a))


def wrap180(angle):
    return numpy.mod(angle + 180, 360) - 180

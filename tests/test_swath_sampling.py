import time

import numpy
import pytest

from conftest import END, GLOBAL_BOX, START, bearing, distance_km, wrap180


def first_time(odysea):
    orbit = next(odysea.getOrbits(START, END, bounding_box=GLOBAL_BOX))
    return orbit['sample_time'].values[0, 0]


def test_start_time_is_read_as_utc(odysea, monkeypatch):
    if not hasattr(time, 'tzset'):
        pytest.skip('time zone cannot be changed on this platform')
    times = []
    for tz in ('UTC', 'Asia/Tokyo', 'America/Los_Angeles'):
        monkeypatch.setenv('TZ', tz)
        time.tzset()
        times.append(first_time(odysea))
    monkeypatch.undo()
    time.tzset()
    assert times[0] == times[1] == times[2]
    start = numpy.datetime64(START)
    # the first pass starts at the first northern latitude extremum after
    # START
    assert start <= times[0] < start + numpy.timedelta64(110, 'm')


def test_pass_numbers_and_shapes(passes):
    for number, orbit in enumerate(passes):
        assert orbit['number_of_pass'].values[0] == number
        assert orbit.sizes['cross_track'] == 300
        assert numpy.isfinite(orbit['lat'].values).all()
        assert numpy.abs(orbit['lon'].values).max() <= 180


def test_rows_are_regularly_spaced_from_the_first_one(passes):
    for orbit in passes:
        lat, lon = orbit['lat'].values, orbit['lon'].values
        for col in (0, lat.shape[1] // 2, -1):
            dist = distance_km(lat[:3, col], lon[:3, col],
                               lat[1:4, col], lon[1:4, col])
            numpy.testing.assert_allclose(dist, 5, atol=0.5)
        stored = orbit['bearing'].values
        assert abs(wrap180(stored[0] - stored[1])) < 1


def test_angle_conventions(passes):
    """Bearing is clockwise from the North, the last cross-track index is on
    the left of the track, encoder and azimuth are counter-clockwise."""
    for orbit in passes:
        lat, lon = orbit['lat'].values, orbit['lon'].values
        row, mid = lat.shape[0] // 2, lat.shape[1] // 2
        heading = bearing(lat[row, mid], lon[row, mid],
                          lat[row + 1, mid], lon[row + 1, mid])
        assert abs(wrap180(orbit['bearing'].values[row] - heading)) < 0.5
        to_last = bearing(lat[row, mid], lon[row, mid],
                          lat[row, -1], lon[row, -1])
        assert abs(wrap180(to_last - heading + 90)) < 1
        # at the last cross-track index the fore look is at 90 degrees on
        # the left: its azimuth, counter-clockwise from the North, is the
        # direction from the swath centre to that cell
        assert orbit['encoder_fore'].values[row, -1] == 90
        azimuth = orbit['azimuth_fore'].values[row, -1]
        assert abs(wrap180(azimuth + to_last)) < 1
        expected = wrap180(orbit['encoder_fore'].values
                           - orbit['bearing'].values[:, None])
        diff = wrap180(orbit['azimuth_fore'].values - expected)
        numpy.testing.assert_allclose(diff, 0, atol=1e-8)


def test_geospatial_attributes(odysea):
    box = [-40, -10, 20, 45]
    orbit = next(odysea.getOrbits(START, END, bounding_box=box))
    assert orbit.attrs['geospatial_lon_min'] == '-50E'
    assert orbit.attrs['geospatial_lon_max'] == '0E'
    assert orbit.attrs['geospatial_lat_min'] == '15N'
    assert orbit.attrs['geospatial_lat_max'] == '50N'


def pass_numbers(odysea, box):
    return [int(o['number_of_pass'].values[0])
            for o in odysea.getOrbits(START, END, bounding_box=box,
                                      set_azimuth=False)]


def test_box_across_the_dateline(odysea):
    west = pass_numbers(odysea, [150, 180, -30, 30])
    east = pass_numbers(odysea, [-180, -150, -30, 30])
    both = pass_numbers(odysea, [150, 210, -30, 30])
    assert len(west) > 0 and len(east) > 0
    assert set(both) == set(west) | set(east)
    assert len(both) > len(west)


def test_global_box_in_both_conventions(odysea):
    assert (pass_numbers(odysea, [0, 360, -90, 90])
            == pass_numbers(odysea, GLOBAL_BOX))


def test_pass_range(odysea):
    numbers = pass_numbers(odysea, GLOBAL_BOX)
    assert len(numbers) > 6
    first, last = 2, 5
    selected = list(odysea.getOrbits(START, END, bounding_box=GLOBAL_BOX,
                                     first_pass=first, last_pass=last))
    assert [int(o['number_of_pass'].values[0]) for o in selected] == [2, 3, 4]
    # same pass as without the selection
    orbits = odysea.getOrbits(START, END, bounding_box=GLOBAL_BOX)
    reference = [next(orbits) for _ in range(first + 1)][-1]
    for var in ('lat', 'lon', 'sample_time', 'azimuth_fore'):
        numpy.testing.assert_array_equal(selected[0][var].values,
                                         reference[var].values)


def test_consecutive_passes_join(passes):
    """No gap and no overlap between the end of a pass and the start of the
    next one."""
    for first, second in zip(passes, passes[1:]):
        mid = first.sizes['cross_track'] // 2
        gap = distance_km(first['lat'].values[-1, mid],
                          first['lon'].values[-1, mid],
                          second['lat'].values[0, mid],
                          second['lon'].values[0, mid])
        assert 0 < gap < 5.5
        dtime = (second['sample_time'].values[0, 0]
                 - first['sample_time'].values[-1, 0])
        assert numpy.timedelta64(0, 's') <= dtime <= numpy.timedelta64(2, 's')
        # passes are cut at the point of the orbit file closest to the
        # latitude extremum: the rows keep their spacing across the cut
        step = distance_km(first['lat'].values[-2, mid],
                           first['lon'].values[-2, mid],
                           first['lat'].values[-1, mid],
                           first['lon'].values[-1, mid])
        numpy.testing.assert_allclose(step, 5, atol=0.5)


def test_even_passes_are_descending_whatever_the_start_time(odysea):
    import datetime
    first_times = set()
    for minutes in range(0, 240, 20):
        start = START + datetime.timedelta(minutes=minutes)
        orbits = odysea.getOrbits(start, END, bounding_box=GLOBAL_BOX,
                                  set_azimuth=False)
        for _ in range(4):
            orbit = next(orbits)
            number = int(orbit['number_of_pass'].values[0])
            mid = orbit.sizes['cross_track'] // 2
            lat = orbit['lat'].values[:, mid]
            row = len(lat) // 2
            going_north = lat[row + 50] > lat[row - 50]
            assert going_north == (number % 2 == 1)
            if number == 0:
                first_time = orbit['sample_time'].values[0, 0]
                assert first_time >= numpy.datetime64(start)
                first_times.add(first_time)
    # the start times span more than one orbit
    assert len(first_times) > 2

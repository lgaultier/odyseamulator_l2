import datetime
import numpy
import xarray
import logging
from typing import Optional
import odyseamulator_l2.metadata as metadata


logger = logging.getLogger(__name__)

ATTR_VARS = metadata.VARIABLES
ATTR_GEO = metadata.GEOMETRY

def load_model(path_model: str, start: datetime.datetime,
               end: datetime.datetime, dic_coord: Optional[dict] = {},
               dic_var: Optional[dict] = {},
               arakawa:Optional[bool] = False,
               reshape_coord: Optional[bool] = True) -> xarray.Dataset:

    model = xarray.open_mfdataset(path_model, combine='by_coords',
                                  data_vars='different', coords='different',
                                  engine="netcdf4")
    #model.time.values.astype(float)
    if 'time_units' in dic_coord.keys():
        attrs = {'units': dic_coord['time_units']} #'days since 1950-01-01'}
        ntime = 'time'
        for key, value in dic_coord.items():
            if 'time' in value:
                ntime = key
        time = xarray.Dataset({ntime: (ntime, model[ntime].values, attrs)})
        time = xarray.decode_cf(time)
        model[ntime] = time[ntime].astype('datetime64[ns]')
        _ = dic_coord.pop('time_units')
    if len(dic_coord.keys()) > 0:
        list_dism = []
        for key, value in dic_coord.items():
            if 'lon' in value:
                model.coords[key] = (model.coords[key] + 180) % 360 - 180
        model = model.rename(name_dict=dic_coord)
    #for key in ('nav_lon_u', 'nav_lon_v', 'nav_lat_u', 'nav_lat_v'):
    #    model.drop_vars(key)
    strstart = datetime.datetime.strftime(start, '%Y-%m-%d')
    strend = datetime.datetime.strftime(end, '%Y-%m-%d')
    model = select_time(model, start, end)
    logger.info(f'simulation for [{strstart}, {strend}] period')
    logger.debug(f'model starts at {model["time"].values[0]}')
    logger.debug(f'model ends at {model["time"].values[-1]}')
    return model


def select_time(model: xarray.Dataset, start: datetime.datetime,
                end: datetime.datetime) -> xarray.Dataset:
    """Keep the time steps of the model needed to interpolate it from the
    start day to the end day, both included: the steps of these days, the
    last step before and the first step after. Without these two, there is
    nothing to interpolate with before the first step and after the last step
    of the period (a whole day for a daily model)."""
    day_start = numpy.datetime64(start.strftime('%Y-%m-%d'), 'ns')
    day_end = (numpy.datetime64(end.strftime('%Y-%m-%d'), 'ns')
               + numpy.timedelta64(1, 'D'))
    time = model['time'].values
    if time.dtype.kind != 'M':
        # not a numpy calendar (360 days, no leap...): selection on labels
        return model.sel(time=slice(start.strftime('%Y-%m-%d'),
                                    end.strftime('%Y-%m-%d')))
    first = max(int(numpy.searchsorted(time, day_start, side='right')) - 1, 0)
    last = min(int(numpy.searchsorted(time, day_end, side='left')),
               len(time) - 1)
    if len(time) == 0 or time[last] < day_start or time[first] > day_end:
        raise ValueError(f'No model data between {start} and {end}')
    if time[first] > day_start or time[last] < day_end:
        logger.warning(f'Model covers {time[first]} to {time[last]} only, '
                       f'simulation asked from {day_start} to {day_end}: '
                       'passes outside of the model period will be empty')
    return model.isel(time=slice(first, last + 1))


def wrap_longitude(data: xarray.DataArray, name: str) -> xarray.DataArray:
    """Add one column on each side of a global grid, taken from the other
    side, so that points between the last and the first longitude of the grid
    are interpolated. Regional grids, and grids that already contain both
    ends, are returned as they are."""
    lon = data[name].values
    if lon.ndim != 1 or len(lon) < 2:
        return data
    step = numpy.median(numpy.diff(lon))
    gap = 360 - (lon[-1] - lon[0])
    if step <= 0 or gap <= 0 or gap > 1.5 * step:
        return data
    padded = data.pad({name: 1}, mode='wrap')
    new_lon = numpy.concatenate(([lon[-1] - 360], lon, [lon[0] + 360]))
    return padded.assign_coords({name: new_lon})


def colocateSwathCurrents(model: xarray.Dataset, orbit: xarray.Dataset,
                          varu: str, varv:str, arakawa: Optional[bool] = False,
                          method: Optional[str] = 'linear') -> xarray.Dataset:

    """
    Colocate model current data to a swath (2d continuous array)
    Coordinates in model data should be named lon, lat, time for non arakawa
    grid and lon_u, lat_u, lon_v, lat_v, time for arakawa grid

    Args:
        orbit (object): xarray dataset orbit generated via the
         orbit.getOrbit() call.
    Returns:
       original orbit containing model data linearly interpolated to
        the orbit swath. new data is contained in u_model, v_model

    """
    lats = orbit['lat'].values.flatten()
    lons = orbit['lon'].values.flatten()
    times = orbit['sample_time'].values.flatten()
    if arakawa is True:
        model_u = wrap_longitude(model[varu], 'lon_u')
        model_v = wrap_longitude(model[varv], 'lon_v')
        ds_u = model_u.interp(time=xarray.DataArray(times, dims='z'),
                              lat_u=xarray.DataArray(lats, dims='z'),
                              lon_u=xarray.DataArray(lons, dims='z'),
                              method=method)
        ds_v = model_v.interp(time=xarray.DataArray(times, dims='z'),
                              lat_v=xarray.DataArray(lats, dims='z'),
                              lon_v=xarray.DataArray(lons, dims='z'),
                              method=method)
    else:
        model_u = wrap_longitude(model[varu], 'lon')
        model_v = wrap_longitude(model[varv], 'lon')
        ds_u = model_u.interp(time=xarray.DataArray(times, dims='z'),
                              lat=xarray.DataArray(lats, dims='z'),
                              lon=xarray.DataArray(lons, dims='z'),
                              method='linear')
        ds_v = model_v.interp(time=xarray.DataArray(times, dims='z'),
                              lat=xarray.DataArray(lats, dims='z'),
                              lon=xarray.DataArray(lons, dims='z'),
                              method='linear')

    u_interp = numpy.reshape(ds_u.values, numpy.shape(orbit['lat'].values))
    v_interp = numpy.reshape(ds_v.values, numpy.shape(orbit['lat'].values))

    orbit = orbit.assign({'u_model': (['along_track', 'cross_track'],
                                      u_interp, ATTR_VARS['u_model']),
                          'v_model': (['along_track', 'cross_track'],
                                      v_interp, ATTR_VARS['v_model'])})

    return orbit

# vim: ts=4:sts=4:sw=4
#
# @author <lucile.gaultier@oceandatalab.com>
# @date 2024-01-10
#
# Copyright (C) 2024 OceanDataLab

"""
Create Odysea L2 like data from netcdf files and a python parameter file
"""


from odyseamulator_l2.swath_sampling import OdyseaSwath
import odyseamulator_l2.metadata as metadata
import odyseamulator_l2.read_data as read_data

import numpy
import os
import sys
import tqdm
import yaml
import datetime
import itertools
import xarray
import logging
from scipy.interpolate import RegularGridInterpolator
from typing import Optional, Tuple

logger = logging.getLogger(__name__)

ATTR_VARS = metadata.VARIABLES
ATTR_GEO = metadata.GEOMETRY


def load_python_file(file_path: str):
    """Load a file and parse it as a Python module."""
    if not os.path.exists(file_path):
        raise IOError('File not found: {}'.format(file_path))

    full_path = os.path.abspath(file_path)
    python_filename = os.path.basename(full_path)
    module_name, _ = os.path.splitext(python_filename)
    module_dir = os.path.dirname(full_path)
    if module_dir not in sys.path:
        sys.path.append(module_dir)

    module = __import__(module_name, globals(), locals(), [], 0)
    init_parameters(module)
    return module


def init_parameters(params):
    params.path_wind = getattr(params, 'path_wind', None)
    params.wind_speed = getattr(params, 'wind_speed', 7)
    params.wind_dir = getattr(params, 'wind_dir', 0)
    params.var_wind = getattr(params, 'var_wind', ('geo5_u10m', 'geo5_v10m'))
    params.var_current = getattr(params, 'var_current', ('SSU', 'SSV'))
    params.dic_coord = getattr(params, 'dic_coord', {})
    params.dic_coord_wind = getattr(params, 'dic_coord_wind', {})
    params.bounding_box = getattr(params, 'bounding_box',
                                  [-180, 180, -90, 90])
    params.arakawa_model = getattr(params, 'arakawa_model', False)
    params.arakawa_wind = getattr(params, 'arakawa_wind', False)
    params.ecef = getattr(params, 'ecef', True)
    params.altitude = getattr(params, 'altitude', 650000)
    params.pickle_swath = getattr(params, 'pickle_swath', None)
    # True: all cycles replay the first NPASS passes of the orbit, shifted in
    # time. False: the orbit is followed, cycle c is made of the passes
    # [c * NPASS, (c + 1) * NPASS[ of the orbit file.
    params.repeat_cycle = getattr(params, 'repeat_cycle', True)
    return None


def load_saved_swath(save_file: str) -> dict:
    """Load orbits and noise interpolator saved by backup_orbit."""
    import pickle
    with open(save_file, 'rb') as f:
        return pickle.load(f)


def vradialSTDLookup(wind_speed: numpy.ndarray, wind_dir: numpy.ndarray,
                     encoder_angle: numpy.ndarray, azimuth: numpy.ndarray,
                     vradial_interpolator) -> numpy.ndarray:
    relative_azimuth = numpy.mod((numpy.mod(wind_dir + 180, 360) - 180
                                  - numpy.mod(azimuth +360, 360)) + 180, 360) - 180
    encoder_norm = numpy.mod(encoder_angle + 180, 360) - 180
    # clip to stay inside the lookup table, on a copy so that the wind speed
    # given by the caller (and saved in the output) is left untouched
    wind_speed_lut = numpy.minimum(wind_speed, 19)
    interp = vradial_interpolator((wind_speed_lut.flatten(),
                                   relative_azimuth.flatten(),
                                   encoder_norm.flatten()))
    return numpy.reshape(interp, numpy.shape(encoder_norm))


def generate_interpolator(lut_fn: str, key: Optional[str] = 'sigma_vr'
                          ) -> RegularGridInterpolator:
    lut = numpy.load(lut_fn)
    if 'wind_speed_range' in lut.files:
        wind_speed_range = lut['wind_speed_range']
    else:
        wind_speed_range = numpy.arange(0, 20, .1)
    if 'wind_dir_range' in lut.files:
        wind_dir_range = lut['wind_dir_range']
    else:
        wind_dir_range = numpy.arange(-195, 195, 5)
    if 'encoder_angle_range' in lut.files:
        encoder_angle_range = lut['encoder_angle_range']
    else:
        encoder_angle_range = numpy.arange(-190, 190, 5)
    vradial_lut = lut[key]
    vradial_interpolator = RegularGridInterpolator((wind_speed_range,
                                                    wind_dir_range,
                                                    encoder_angle_range),
                                                    vradial_lut,
                                                    bounds_error=False,
                                                    fill_value=0)
    return vradial_interpolator


def load_orbit(orbit_fname: str, config_fname: str,
               start_time: datetime.datetime, end_time: datetime.datetime,
               year_ref: Optional[int] = 2020,
               bounding_box: Optional[list] = [-180, 180, -90, 90],
               ecef=True, alt=650000, first_pass: Optional[int] = 0,
               last_pass: Optional[int] = None
               ) -> xarray.Dataset:
    odysea = OdyseaSwath(orbit_fname=orbit_fname, config_fname=config_fname,
                         year_ref=year_ref, alt=alt, ecef=ecef)
    orbits = odysea.getOrbits(start_time=start_time, end_time=end_time,
                              bounding_box=bounding_box,
                              first_pass=first_pass, last_pass=last_pass)
    return orbits


def convert_wind(model: xarray.Dataset, varu: Optional[str] = 'u_model',
                 varv: Optional[str] = 'v_model'):
    model['norm'] = numpy.sqrt(model[varu]**2 + model[varv]**2)
    model['direction'] = numpy.arctan2(model[varu]/model['norm'],
                                     model[varv]/model['norm'])
    model['direction'] = numpy.rad2deg(model['direction'])
    return model


def interp_model(o: xarray.Dataset, model: xarray.Dataset, bb: list,
                 varu: str, varv:str, wind: Optional[bool] = False,
                 asc: Optional[bool] = True,
                 arakawa: Optional[bool] = False) -> xarray.Dataset:
    if bb[1] > 180:
        o['lon'] = numpy.mod(o['lon'] + 360, 360)
        # Put the model on [0, 360[ too; sort so that the longitude stays
        # monotonic for the interpolation.
        for var_lon in ('lon', 'lon_u', 'lon_v'):
            if var_lon in model.coords and float(model[var_lon].min()) < 0:
                new_lon = numpy.mod(model[var_lon] + 360, 360)
                model = model.assign_coords({var_lon: new_lon})
                model = model.sortby(var_lon)
    if asc is True:
        # _slice = slice(0, int(o.along_track.shape[0]/2))
        ind0 = 0
        ind1 = -1
    else:
        # _slice = slice(int(o.along_track.shape[0]/2), o.along_track.shape[0])
        ind0 = -1
        ind1 = 0
    otmp = o #.isel(along_track=_slice)
    iminmax = numpy.where((otmp.lat.data[:, ind0] >= bb[2])
                          & (otmp.lat.data[:, ind1] <= bb[3]))[0]
    if len(iminmax) <2:
        return None
    if asc is True:
        o2 = otmp.isel(along_track=slice(iminmax[0], iminmax[-1]))
    else:
        o2 = otmp.isel(along_track=slice(iminmax[0], iminmax[-1]))
    if numpy.max(o2.lon) < bb[0]:
        return None
    if numpy.min(o2.lon) > bb[1]:
        return None
    #if numpy.min(o2.lon) == -180 and numpy.max(o2.lon) == 180:
    #    return None
    o2 = read_data.colocateSwathCurrents(model, o2, varu, varv, arakawa=arakawa)
    if wind is True:
        return o2
    o2['creator_name'] = 'Alexander Wineteer, Lucile Gaultier'
    o2['institution'] = 'JPL, ODL'
    alpha_fore = numpy.deg2rad(o2.azimuth_fore) - numpy.pi / 2
    alpha_aft = numpy.deg2rad(o2.azimuth_aft) - numpy.pi / 2
    ur_fore = (o2.u_model * numpy.cos(alpha_fore)
               + o2.v_model * numpy.sin(alpha_fore))
    ur_aft = (o2.u_model * numpy.cos(alpha_aft)
              + o2.v_model * numpy.sin(alpha_aft))
    alpha_fore = (numpy.rad2deg(alpha_fore) + 360) % 360
    alpha_aft = (numpy.rad2deg(alpha_aft) + 360) % 360
    alpha_fore = (alpha_fore + 180) % 360 - 180
    alpha_aft = (alpha_aft + 180) % 360 - 180
    o2 = o2.assign({'ur_nonoise_fore': (['along_track', 'cross_track'],
                                        ur_fore.data, ATTR_VARS['ur_fore']),
                    'ur_nonoise_aft': (['along_track', 'cross_track'],
                                       ur_aft.data, ATTR_VARS['ur_aft']),
                    'radial_angle_fore': (['along_track', 'cross_track'],
                                          alpha_fore.data, ATTR_GEO['radial_angle_fore']),
                    'radial_angle_aft': (['along_track', 'cross_track'],
                                         alpha_aft.data, ATTR_GEO['radial_angle_aft'])})
    o2['lon'] = numpy.mod(o['lon'] + 180, 360) - 180
    return o2


def generate_error(wind_speed: numpy.ndarray, wind_dir: numpy.ndarray,
                   encoder_fore: numpy.ndarray, encoder_aft: numpy.ndarray,
                   azimuth_fore: numpy.ndarray, azimuth_aft: numpy.ndarray,
                   vradial_interpolator: RegularGridInterpolator
                   ) -> Tuple[numpy.ndarray, numpy.ndarray]:
    std_fore = vradialSTDLookup(wind_speed, wind_dir, encoder_fore,
                                azimuth_fore, vradial_interpolator)
    std_aft = vradialSTDLookup(wind_speed, wind_dir, encoder_aft,
                               azimuth_aft, vradial_interpolator)

    # These are the results to be added to the radial current fore and aft
    err_fore = numpy.random.normal(scale=std_fore)
    err_aft = numpy.random.normal(scale=std_aft)
    return err_fore, err_aft


def error_on_swath(o, vradial_interpolator,
                   wind: Optional[xarray.Dataset] = None,
                   wind_norm: Optional[float] = 7,
                   wind_dir: Optional[float] = 0) -> xarray.Dataset:
    if wind is None:
        wind_speed = wind_norm * numpy.ones(numpy.shape(o['encoder_fore']))
        wind_dir = wind_dir * numpy.ones(numpy.shape(o['encoder_fore']))
    else:
        wind_speed = wind['norm'].data
        wind_dir = wind['direction'].data
    err_fore, err_aft = generate_error(wind_speed, wind_dir,
                                       o['encoder_fore'].data,
                                       o['encoder_aft'].data,
                                       o['azimuth_fore'].data,
                                       o['azimuth_aft'].data,
                                       vradial_interpolator)
    ur_fore = o['ur_nonoise_fore'] + err_fore
    ur_aft = o['ur_nonoise_aft'] + err_aft
    o = o.assign({'ur_fore': (['along_track', 'cross_track'], ur_fore.data,
                              ATTR_VARS['ur_fore']),
                  'ur_aft': (['along_track', 'cross_track'], ur_aft.data,
                              ATTR_VARS['ur_aft']),
                  'err_fore': (['along_track', 'cross_track'], err_fore.data),
                  'err_aft': (['along_track', 'cross_track'], err_aft.data),
                  'wind_speed': (['along_track', 'cross_track'],
                                 wind_speed.data, ATTR_VARS['wind_speed']),
                  'wind_dir': (['along_track', 'cross_track'], wind_dir.data,
                               ATTR_VARS['wind_direction']),
                  })
    return o


def xy2alac(ux: numpy.ndarray, uy: numpy.ndarray, angle: numpy.ndarray,
            signu: float) -> Tuple[numpy.ndarray, numpy.ndarray]:
    uac = signu * (ux * numpy.cos(angle) + uy * numpy.sin(angle))
    ual = signu * (-ux * numpy.sin(angle) + uy * numpy.cos(angle))
    return uac, ual


def angle_across(lon, lat) -> numpy.ndarray:
    angle = numpy.full(numpy.shape(lon), fill_value=numpy.nan)
    dlon = lon[:, 1:] - lon[:, :-1]
    dlat = lat[:, 1:] - lat[:, :-1]
    coslat = numpy.cos(numpy.deg2rad(lat[:, 1:]))
    angle[:, :-1] = numpy.angle(dlon * coslat + 1j * dlat)
    angle[:, -1] = angle[:, -2]
    return angle


def make_oi(o: xarray.Dataset, signu: Optional[float] = 1,
            kernel:Optional[int] = 1) -> xarray.Dataset:
    import odyseamulator_l2.optimal_interpolation as oi
    dic_in = {}
    list_key = ('radial_angle_fore', 'radial_angle_aft', 'ur_fore', 'ur_aft',
                'ur_nonoise_aft', 'ur_nonoise_fore', 'along_track', 'err_fore',
                'err_aft',
                'cross_track')
    for key in list_key:
        dic_in[key] = o[key].data
    angle = angle_across(o['lon'].data, o['lat'].data)
    dic_out = oi.perform_oi_on_l3(dic_in, ('ur', 'ur_nonoise', 'err'))

    # l2c_dic[key]['ac'][numpy.abs(grd['ac2']) < ac_thresh] = numpy.nan
    for key in ('ur', 'ur_nonoise', 'err'):
        u_out = xy2alac(dic_out[f'{key}_eastward'],
                        dic_out[f'{key}_northward'], angle, signu)
        dic_out[f'{key}_ac'], dic_out[f'{key}_al'] = u_out
    u_out = xy2alac(o['u_model'].data, o['v_model'].data, angle, signu)
    dic_out['u_ac_model'], dic_out['u_al_model'] = u_out
    for key in dic_out.keys():
        dic_attr = {}
        if key in ATTR_VARS.keys():
            dic_attr = ATTR_VARS[key]
        o = o.assign({key: (['along_track', 'cross_track'], dic_out[key],
                            dic_attr)})
    return o


def generate_pass(params, i: int, c: int, o: xarray.Dataset,
                  model: xarray.Dataset, wind_data: xarray.Dataset,
                  vradial_interpolator: RegularGridInterpolator,
                  var_current: list, var_wind: list,
                  asc: Optional[bool] = True,
                  light: Optional[bool] = False, listlight: Optional[list] = []
                  ) -> None:

    o_out = interp_model(o, model, params.bounding_box, var_current[0],
                         var_current[1], wind=False, asc=asc,
                         arakawa=params.arakawa_model)
    # Sign of the across and along track components: across track positive
    # eastward and along track positive northward for all passes. Across
    # track is computed toward increasing cross_track indices (left of the
    # track), which is westward for an ascending pass.
    if asc is True:
        signu = -1
    else:
        signu = 1
    wind_o = None
    if o_out is not None:
        if wind_data is not None:
            ow = o.copy()
            wind_o = interp_model(ow, wind_data, params.bounding_box,
                                  var_wind[0], var_wind[1],
                                  asc=asc, wind=True,
                                  arakawa=params.arakawa_wind)
            wind_o = convert_wind(wind_o)
        o_out = error_on_swath(o_out, vradial_interpolator,
                               wind=wind_o, wind_norm=params.wind_speed,
                               wind_dir=params.wind_dir)
        o_out = make_oi(o_out, signu=signu)
        file_out = os.path.join(params.path_out,
                                f'{params.pattern_out}_c{c:03d}_p{i:03d}.nc')
        list_drop = ['creator_name', 'institution', 'err_fore', 'err_aft',
                     'err_al', 'err_ac', 'err_eastward', 'err_northward',
                     'u_ac_model', 'u_al_model']
        for key in list_drop:
            o_out = o_out.drop_vars(key, errors='ignore')
        listvar = list(o_out.keys())
        if light is True:
            if not listlight:
                listlight = ['u_model', 'v_model', 'lon', 'lat',
                              'sample_time', 'ur_northward', 'ur_eastward',
                              'wind_speed', 'wind_direction']
            for key in listvar:
                if not key in listlight:
                    o_out = o_out.drop_vars(key, errors='ignore')
            listvar = listlight
        listvar = list(o_out.keys())
        encoding = {}
        for key in listvar:
            if key in metadata.COORDINATES.keys() or key  == 'swath_blanking':
                encoding[key] = metadata.ENC.copy()
                #if key == 'swath_blanking':
                #    for k, v in metadata.GEOMETRY[key].items():
                #        encoding[key][k] = v
                #else:
                #    for k, v in metadata.COORDINATES[key].items():
                #        encoding[key][k] = v
            else:
                encoding[key] = metadata.ENC_FV.copy()
                #if key in metadata.VARIABLES.keys():
                #    for k, v in metadata.VARIABLES[key].items():
                #        encoding[key][k] = v
               # elif key in metadata.GEOMETRY.keys():
               #     for k, v in metadata.GEOMETRY[key].items():
               #         encoding[key][k] = v
        #for key, value in metadata.COORDINATES['sample_time'].items():
        #    o_out.sample_time.attrs[key] = value
        #for key, value in metadata.COORDINATES['lon'].items():
        #    o_out.lon.attrs[key] = value
        # seconds since 1970 for the first cell of each row
        sample_time_dt = ((o_out['sample_time'].values[:, 0]
                           - numpy.datetime64('1970-01-01'))
                          / numpy.timedelta64(1, "s"))
        o_out = o_out.assign({'time': (['along_track'],
                                       sample_time_dt,
                                       metadata.COORDINATES['sample_time'])})
        #o_out.sample_time.encoding['units'] = "Seconds since 1970-01-01 00:00:00"
        o_out = o_out.drop_vars('sample_time')
        _ = encoding.pop('sample_time')
        #print(encoding.keys())
        o_out.to_netcdf(file_out, 'w', format="NETCDF4", encoding=encoding)

def yield_orbit(list_orbit: list):
    for orbit in list_orbit:
        yield orbit


def run(parameter_file:str, first_cycle: int, last_cycle: int):
    logger.debug(f'Load parameter file {parameter_file}')
    params = load_python_file(parameter_file)
    logger.debug('load orbit')
    save_file = params.pickle_swath
    logger.debug('load model')
    loadmodel = read_data.load_model
    model = loadmodel(params.path_model, params.start_time, params.end_time,
                      dic_var={'u': params.var_current[0], 'v': params.var_current[1]},
                      dic_coord=params.dic_coord, arakawa=params.arakawa_model)
    logger.debug(f'load configuration{params.config_file}')
    with open(params.config_file, 'r') as ymlfile:
        cfg = yaml.load(ymlfile, Loader=yaml.FullLoader)
    repeat_cycle = params.repeat_cycle
    # the duration of a cycle is only needed to shift repeated cycles in time
    required = ('NPASS', 'NSEC_CYCLE') if repeat_cycle else ('NPASS',)
    missing = [k for k in required if k not in cfg]
    if missing:
        raise KeyError(f'{", ".join(missing)} missing in configuration file '
                       f'{params.config_file}')
    npass = cfg['NPASS']
    drift_cycle = cfg.get('DRIFT_CYCLE', 0)
    wind_data = None
    if params.path_wind is not None:
        logger.debug('load wind')
        wind_data = loadmodel(params.path_wind, params.start_time,
                              params.end_time,
                              dic_var={'u': params.var_wind[0], 'v': params.var_wind[1]},
                              dic_coord=params.dic_coord_wind,
                              arakawa=params.arakawa_wind)
    logger.debug(f'generate noise interpolator')
    use_saved = save_file is not None and os.path.exists(save_file)
    dic = None
    if use_saved:
        dic = load_saved_swath(save_file)
        vradial_interpolator = dic['vradial_interpolator']
    else:
        vradial_interpolator = generate_interpolator(params.lut_fn,
                                                     key=params.sigma_vr)
    for cycle in range(first_cycle, last_cycle):
        if repeat_cycle:
            # replay the first npass passes, shifted in time
            start = 0
            dtime = (cfg['NSEC_CYCLE'] - drift_cycle) * cycle
        else:
            # follow the orbit: next npass passes, at their own time
            start = cycle * npass
            dtime = 0
        stop = start + npass
        if use_saved:
            # sample_time is shifted in place below, so each cycle needs a
            # fresh copy of the saved orbits
            if dic is None:
                dic = load_saved_swath(save_file)
            yorbits = yield_orbit(dic['orbits'])
            dic = None
        else:
            yorbits = load_orbit(params.orbit_file, params.config_file,
                                 params.start_time, params.end_time,
                                 year_ref=params.year_ref, alt=params.altitude,
                                 ecef=params.ecef,
                                 bounding_box=params.bounding_box,
                                 first_pass=start, last_pass=stop)
        os.makedirs(params.path_out, exist_ok=True)
        logger.debug(f'Process orbits from {start} to {stop}')
        # A cycle is made of the pass numbers [start, stop[. Passes outside
        # of the bounding box are numbered but not yielded, so stop on the
        # pass number and not on the number of yielded passes.
        loop_orbit = itertools.takewhile(
            lambda o: o['number_of_pass'].data[0] < stop,
            itertools.dropwhile(lambda o: o['number_of_pass'].data[0] < start,
                                yorbits))
        if logger.getEffectiveLevel() < logging.ERROR:
            loop_orbit = tqdm.tqdm(loop_orbit)
        logger.debug('Start processing orbit')
        npass_done = 0
        for o in loop_orbit:
            total_pass = int(o['number_of_pass'].data[0])
            # number of the pass in the cycle, used in the file name
            i = total_pass - start
            c = cycle
            o['sample_time'].values = o['sample_time'].values + numpy.timedelta64(abs(int(dtime)), 's')
            o.attrs['time_coverage_start'] = numpy.datetime_as_string(o['sample_time'].values[0, 0])
            o.attrs['time_coverage_end'] = numpy.datetime_as_string(o['sample_time'].values[-1, -1])
            logger.debug(f'processing cycle {c} pass {i}, time start at {o["sample_time"].data[0, 0]}')
            # even passes are descending, odd passes are ascending: pass 0
            # is the first descending pass after start_time (getOrbits)
            if total_pass%2 == 0:
                asc = False
            else:
                asc = True
            generate_pass(params, i, c, o, model, wind_data,
                          vradial_interpolator,
                          params.var_current, params.var_wind,
                          asc=asc)
            npass_done += 1
            logger.info(f'pass {i} cycle {c} generated')
        if npass_done == 0:
            logger.warning(f'No pass generated for cycle {cycle}: passes '
                           f'{start} to {stop - 1} are outside of the '
                           'bounding box or after the end of the orbit file '
                           'or of end_time')

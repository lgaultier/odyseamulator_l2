# vim: ts=4:sts=4:sw=4
#
# @author <lucile.gaultier@oceandatalab.com>
# @date 2024-01-10
#
# Copyright (C) 2024 OceanDataLab

"""
Save the swaths and the noise interpolator in a file, to be reused by
create_l2 instead of computing the swaths again
"""


from odyseamulator_l2.create_l2 import (generate_interpolator, load_orbit,
                                        load_python_file)

import itertools
import logging
import os
import pickle

logger = logging.getLogger(__name__)


def run(parameter_file:str, first_cycle: int, last_cycle: int):
    logger.debug(f'Load parameter file {parameter_file}')
    params = load_python_file(parameter_file)
    logger.debug('load orbit')
    save_file = params.pickle_swath
    if save_file is None:
        raise ValueError('Set pickle_swath (path of the file where swaths '
                         f'are saved) in {parameter_file}')
    if not os.path.exists(save_file):
        yorbits = load_orbit(params.orbit_file, params.config_file,
                              params.start_time, params.end_time,
                              year_ref=params.year_ref, ecef=params.ecef,
                              alt=params.altitude,
                              bounding_box=params.bounding_box)
        list_orbit = [o for o in itertools.islice(yorbits, 0, 50000)]

        logger.debug(f'generate noise interpolator')
        vradial_interpolator = generate_interpolator(params.lut_fn,
                                                     key=params.sigma_vr)
        dic_save = {'orbits': list_orbit,
                    'vradial_interpolator': vradial_interpolator}
        logger.info(f'saving in file {save_file}')
        with open(f'{save_file}', 'wb') as f:
            pickle.dump(dic_save, f)
    else:
        logger.info(f'orbit file {save_file} exists, delete it to regenerate')

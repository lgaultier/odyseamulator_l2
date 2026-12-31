import numpy
from typing import Optional


def perform_oi_on_l3(obs: dict, listkey: list, desc: Optional[bool] = False
                     ) -> dict:
    """Retrieve eastward and northward components from the fore and aft
    radial components, on the whole swath at once.

    For each cell this is the solution of
        ur_fore = east * cos(angle_fore) + north * sin(angle_fore)
        ur_aft  = east * cos(angle_aft)  + north * sin(angle_aft)
    Cells where the two looks are (anti)parallel are set to NaN.
    """
    angle_fore = numpy.deg2rad(numpy.asarray(obs['radial_angle_fore'],
                                             dtype='float64'))
    angle_aft = numpy.deg2rad(numpy.asarray(obs['radial_angle_aft'],
                                            dtype='float64'))
    cos_fore, sin_fore = numpy.cos(angle_fore), numpy.sin(angle_fore)
    cos_aft, sin_aft = numpy.cos(angle_aft), numpy.sin(angle_aft)
    # determinant of H = [[cos_fore, sin_fore], [cos_aft, sin_aft]], this is
    # sin(angle_aft - angle_fore)
    det_h = cos_fore * sin_aft - sin_fore * cos_aft
    singular = ~numpy.isfinite(det_h) | (det_h**2 < 1e-10)
    det_h = numpy.where(singular, numpy.nan, det_h)
    dic_out = {}
    for key in listkey:
        ur_fore = numpy.asarray(obs[f'{key}_fore'], dtype='float64')
        ur_aft = numpy.asarray(obs[f'{key}_aft'], dtype='float64')
        dic_out[f'{key}_northward'] = (cos_fore * ur_aft
                                       - cos_aft * ur_fore) / det_h
        dic_out[f'{key}_eastward'] = (sin_aft * ur_fore
                                      - sin_fore * ur_aft) / det_h
    return dic_out

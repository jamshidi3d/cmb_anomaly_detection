# import pymaster
import healpy as hp
import numpy as np

from . import math_utils as mu, coords
from . import file_reader
from .dtypes import PixMap

# ------ Monopole/Dipole ------
def remove_monopole_dipole(pix_map:PixMap):
    result = hp.remove_dipole(pix_map.raw_data)
    pix_map.raw_data = result.data
    return result

def get_dipole_amplitude(pix_map:PixMap):
    res = hp.fit_dipole(pix_map.raw_data)
    amplitude = np.sqrt(np.dot(res[1], res[1]))
    return amplitude

def get_dipole_direction_index(pix_map:PixMap, dir_nside = 16):
    '''Pixel index (at dir_nside) of the fitted dipole direction, as a Python int
    (NumPy >= 2.4 no longer converts the size-1 array healpy returns into a scalar).'''
    res = hp.fit_dipole(pix_map.raw_data)
    direction = hp.vec2ang(res[1], lonlat=True)
    lon, lat = direction[0], direction[1]
    return int(np.ravel(coords.get_pix_by_ang(dir_nside, lat, lon))[0])

# ------ High Pass Low Ell Filtering ------
def butterworth_hpf(ell, l0_filter):
    '''Butterworth high-pass filter in harmonic space. '''
    return (ell / l0_filter)**4 / (1 + (ell / l0_filter)**4)

def apply_butterworth_hpf(pix_map:PixMap, l0_filter):
    """Apply Butterworth HPF to a HEALPix map."""
    map_hp = pix_map.raw_data
    alm = hp.map2alm(map_hp)
    ell = np.arange(hp.Alm.getlmax(len(alm)))
    filter_response = butterworth_hpf(ell, l0_filter)
    filtered_alm = hp.almxfl(alm, filter_response)
    pix_map.raw_data = hp.alm2map(filtered_alm, nside=hp.get_nside(map_hp))

# ------ Map Filling ------
def fill_map_with_cap(data_map, pole_lat, pole_lon, cap_size, fake_poles):
    nside = int(np.sqrt(len(data_map) / 12))
    filled_map = np.copy(data_map)
    mask = np.ones(len(data_map), dtype=bool) # all pixels masked
    # marking map pixels
    theta, phi = np.deg2rad(90 - pole_lat), np.deg2rad(pole_lon)
    _vec = hp.ang2vec(theta, phi)
    ipix_disc = hp.query_disc(nside= nside, vec=_vec, radius=np.radians(cap_size))
    mask[ipix_disc] = False
    # rotating the cap to north
    euler_rot_angles = np.array([phi, -theta, 0])
    r = hp.rotator.Rotator(rot = euler_rot_angles, deg=False, eulertype='ZYX')
    map_cap_north = r.rotate_map_pixel(data_map)
    # copying caps
    for _vec in fake_poles:
        # rotating the cap to its fake positions
        theta, phi = tuple((ang_arr[0] for ang_arr in hp.vec2ang(_vec)))
        euler_rot_angles = np.array([phi, -theta, 0])
        r = hp.rotator.Rotator(rot = euler_rot_angles, inv=True, deg=False, eulertype='ZYX')
        map_rotated = r.rotate_map_pixel(map_cap_north)
        # copying rotated pixels to the filled map and marking map pixels
        ipix_disc = hp.query_disc(nside=nside, vec=_vec, radius=np.radians(cap_size))
        filled_map[ipix_disc] = map_rotated[ipix_disc]
        mask[ipix_disc] = False
    return filled_map, mask
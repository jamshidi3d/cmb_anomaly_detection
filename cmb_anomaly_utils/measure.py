import numpy as np

from .dtypes import PixMap

from . import (
    const,
    stat_utils as su,
    math_utils as mu,
    coords,
    geometry as geom
)

def calc_corr_full_integral(sky_pix:PixMap, **kwargs):
    '''- kwargs:\n
    ndata_chunks - measure_range'''
    full_int = 1
    measure_flag        = kwargs.get(const.KEY_MEASURE_FLAG, const.OBS_T)
    if measure_flag in (const.NORM_CORR_FLAG, ):
        fullsky_corr    = su.parallel_correlation_pix_map(sky_pix, **kwargs)
        measure_range   = kwargs.get(const.KEY_MEASURE_RANGE, su.get_range())
        full_int        = mu.integrate_curve(measure_range, fullsky_corr ** 2)
    return full_int

def calc_measure_in_all_dir(cmb_pd: PixMap, dir_lat_arr, dir_lon_arr, **kwargs):
    ndir            = len(dir_lat_arr)
    geom_range      = kwargs.get(const.KEY_GEOM_RANGE, su.get_range())
    nsamples        = len(geom_range)
    all_dir_measure = np.zeros((ndir, nsamples))
    pix_pos         = np.copy(cmb_pd.raw_pos)
    get_measure     = get_cap_measure if kwargs.get(const.KEY_GEOM_FLAG) == const.CAP_FLAG \
                        else get_stripe_measure
    for i in range(ndir):
        print(f"{i + 1}/{ndir} \r", end="")
        cmb_pd.raw_pos = coords.rotate_pole_to_north(pix_pos, dir_lat_arr[i], dir_lon_arr[i])
        _result = get_measure(cmb_pd, **kwargs)
        all_dir_measure[i] = _result
    return all_dir_measure

#------------ Measures ------------
def calc_dcorr2(patch1:PixMap, patch2:PixMap, **kwargs):
    '''- kwargs: \n
    max_valid_ang - cutoff_ratio\n
    ndata_chunks - measure_range'''
    max_valid_ang   = kwargs.get(const.KEY_MAX_VALID_ANG, 0)
    cutoff_ratio    = kwargs.get(const.KEY_MIN_PIX_RATIO, 2 / 3)
    measure_range   = kwargs.get(const.KEY_MEASURE_RANGE, su.get_range())
    nsamples        = len(measure_range)
    t_tpcf          = su.parallel_correlation_pix_map(patch1, **kwargs)
    b_tpcf          = su.parallel_correlation_pix_map(patch2, **kwargs)
    max_index       = int(cutoff_ratio * 2 * max_valid_ang / 180 * nsamples)
    if len(measure_range[:max_index]) == 0:
        return 0
    return mu.integrate_curve(measure_range[:max_index],
                              (t_tpcf[:max_index] - b_tpcf[:max_index])**2)

def calc_norm_corr(patch1:PixMap, patch2:PixMap = None, **kwargs):
    '''- kwargs: \n
    measure_range - corr_full_integral\n
    max_valid_ang - cutoff_ratio - ndata_chunks\n
    '''
    f_int           = kwargs.get(const.KEY_CORR_FULL_INT, 1)
    measure_range   = kwargs.get(const.KEY_MEASURE_RANGE, su.get_range())
    cutoff_ratio    = kwargs.get(const.KEY_CUTOFF_RATIO, 2 / 3)
    max_valid_ang   = kwargs.get(const.KEY_MAX_VALID_ANG, 0)
    nsamples        = len(measure_range)
    max_index       = int(cutoff_ratio * 2 * max_valid_ang / 180 * nsamples)
    tctt            = su.parallel_correlation_pix_map(patch1, **kwargs)
    if len(measure_range[:max_index]) == 0:
        return -1
    geom_int    = mu.integrate_curve(measure_range[:max_index], tctt[:max_index] ** 2)
    return geom_int / f_int - 1

def calc_std(patch1:PixMap, patch2:PixMap = None, **kwargs):
    return su.std_pix_map(patch1)

def calc_norm_std(patch1:PixMap, patch2:PixMap = None, **kwargs):
    std_full = kwargs.get(const.KEY_STD_FULL, 1)
    return calc_std(patch1) / std_full - 1

def calc_dstd2(patch1:PixMap, patch2:PixMap, **kwargs):
    return (calc_std(patch1) - calc_std(patch2))**2

def calc_norm_dstd2(patch1:PixMap, patch2:PixMap, **kwargs):
    return (calc_norm_std(patch1, **kwargs) - calc_norm_std(patch2, **kwargs))**2

def calc_var(patch1:PixMap, patch2:PixMap = None, **kwargs):
    return su.var_pix_map(patch1)

def calc_mean(patch1:PixMap, patch2:PixMap = None, **kwargs):
    return su.mean_pix_map(patch1)

def calc_dmean2(patch1:PixMap, patch2:PixMap = None, **kwargs):
    return (su.mean_pix_map(patch1) - su.mean_pix_map(patch2))**2

def calc_skewness(patch1:PixMap, patch2:PixMap = None, **kwargs):
    return su.skewness_pixmap(patch1)

def calc_kurtosis(patch1:PixMap, patch2:PixMap = None, **kwargs):
    return su.kurtosis_pixmap(patch1)

def calc_mu4(patch1:PixMap, patch2:PixMap = None, **kwargs):
    return su.mu4_pixmap(patch1)

def calc_k4(patch1:PixMap, patch2:PixMap = None, **kwargs):
    return su.k4_pixmap(patch1)



func_dict = {
    const.MEAN_FLAG:        calc_mean,
    const.SKEWNESS_FLAG:    calc_skewness,
    const.KURTOSIS_FLAG:    calc_kurtosis,
    const.MU4_FLAG:         calc_mu4,
    const.K4_FLAG:          calc_k4,
    const.D_MEAN2_FLAG:     calc_dmean2,
    const.NORM_CORR_FLAG:   calc_norm_corr,
    const.VAR_FLAG:         calc_var,
    const.D_CORR2_FLAG:     calc_dcorr2,
    const.STD_FLAG:         calc_std,
    const.NORM_STD_FLAG:    calc_norm_std,
    const.D_STD2_FLAG:      calc_dstd2,
    const.NORM_D_STD2_FLAG: calc_norm_dstd2
}

#------------ General Geometry ------------
def get_measure(sky_pix, **kwargs):
    geom_flag   = kwargs.get(const.KEY_GEOM_FLAG)
    if geom_flag == const.CAP_FLAG:
        return get_cap_measure(sky_pix, **kwargs)
    elif geom_flag == const.STRIPE_FLAG:
        return get_stripe_measure(sky_pix, **kwargs)
    else:
        print("Selected geometry is not supported yet!")

#------------ Cap ------------
def get_cap_measure(sky_pix:PixMap, **kwargs):
    '''- kwargs: \n
    measure_flag - measure_range\n
    ngeom_samples - geom_range\n
    ndata_chunks'''
    min_pix_ratio   = kwargs.get(const.KEY_MIN_PIX_RATIO, 1)
    measure_flag    = kwargs.get(const.KEY_MEASURE_FLAG, const.STD_FLAG)
    geom_range      = kwargs.get(const.KEY_GEOM_RANGE, su.get_range())
    _kwargs         = kwargs.copy()
    _kwargs[const.KEY_CORR_FULL_INT] = calc_corr_full_integral(sky_pix, **_kwargs)
    _kwargs[const.KEY_STD_FULL]      = calc_std(sky_pix, None, **_kwargs)
    # Measure
    measure_func    = func_dict[measure_flag]
    measure_results = np.zeros(len(geom_range))
    for i, ca in enumerate(geom_range):
        top, bottom = geom.get_top_bottom_caps(sky_pix, ca)
        _kwargs.setdefault(const.KEY_MAX_VALID_ANG,
                            np.minimum(ca, 180 - ca))
        # Remove invalid pixels
        if top.get_visible_pixels_ratio() < min_pix_ratio or \
                bottom.get_visible_pixels_ratio() < min_pix_ratio:
            measure_results[i] = np.nan
            continue
        measure_results[i] = measure_func(top, bottom, **_kwargs)
    return measure_results


#---------- Stripe ----------
def get_stripe_measure(sky_pix:PixMap, **kwargs):
    '''- kwargs: \n
    sampling_range - stripe_thickness - measure_flag\n
    cutoff_ratio - ndata_chunks
    '''
    min_pix_ratio   = kwargs.get(const.KEY_MIN_PIX_RATIO, 1)
    geom_range      = kwargs.get(const.KEY_GEOM_RANGE, su.get_range())
    stripe_thickness = kwargs.get(const.KEY_STRIPE_THICKNESS, 20)
    measure_flag    = kwargs.get(const.KEY_MEASURE_FLAG, const.STD_FLAG)
    geom_range      = kwargs.get(const.KEY_GEOM_RANGE, su.get_range())
    _kwargs         = kwargs.copy()
    stripe_starts, stripe_centers, stripe_ends = geom.get_stripe_limits(stripe_thickness, geom_range)
    _kwargs[const.KEY_CORR_FULL_INT] = calc_corr_full_integral(sky_pix, **_kwargs)
    _kwargs[const.KEY_STD_FULL]      = calc_std(sky_pix, None, **_kwargs)
    # Measure
    measure_func = func_dict[measure_flag]
    measure_results = np.zeros(len(geom_range))
    for i in range(len(stripe_centers)):
        start, end          = stripe_starts[i], stripe_ends[i]
        stripe, rest_of_sky  = geom.get_stripe_rest(sky_pix, start, end)
        # Remove invalid pixels
        if stripe.get_visible_pixels_ratio() < min_pix_ratio:
            measure_results[i] = np.nan
            continue
        if measure_flag in [const.D_CORR2_FLAG, const.D_MEAN2_FLAG, const.D_STD2_FLAG]:
            if rest_of_sky.get_visible_pixels_ratio() < min_pix_ratio:
                measure_results[i] = np.nan
                continue
        ang   = np.maximum(start, end)
        _kwargs.setdefault(const.KEY_MAX_VALID_ANG,
                           np.minimum(ang, 180 - ang))
        measure_results[i] = measure_func(stripe, rest_of_sky, **_kwargs)
    return measure_results


#---------- Vectorised profiles about per-map axes ----------
def _axis_profile_selections(z, geom_flag, geom_range, stripe_thickness):
    '''Boolean selections (nsamples, npix) of get_stripe_measure / get_cap_measure for rotated z.
    Returns (sel, rest): stripe & rest-of-sky, or top cap & bottom cap.'''
    if geom_flag == const.STRIPE_FLAG:
        starts, _, ends = geom.get_stripe_limits(stripe_thickness, geom_range)
        z_start = coords.angle_to_z(starts)[:, None]
        z_stop  = coords.angle_to_z(ends)[:, None]
        sel = (z_start >= z[None, :]) * (z[None, :] >= z_stop)
    elif geom_flag == const.CAP_FLAG:
        z_border = coords.angle_to_z(np.asarray(geom_range))[:, None]
        sel = z[None, :] > z_border
    else:
        raise ValueError(f"geometry {geom_flag} not supported")
    return sel, np.logical_not(sel)


def _visible_ratio(sel, visible):
    '''PixMap.get_visible_pixels_ratio of each selection (NaN for an empty selection, as before).'''
    n_all = sel.sum(axis = 1)
    n_vis = (sel & visible[None, :]).sum(axis = 1)
    with np.errstate(divide = 'ignore', invalid = 'ignore'):
        return n_vis / n_all, n_vis


def _masked_means(sel, visible, values):
    '''mean_pix_map of each selection: the same stat_utils.fast_mean on the same visible values in the
    same (ascending pixel) order as PixMap.extract_selection(...).data, so results are bit-identical;
    0 if there are none.'''
    keep = sel & visible[None, :]
    out  = np.zeros(len(sel))
    for j in range(len(sel)):
        idx = np.flatnonzero(keep[j])
        if idx.size:
            out[j] = su.fast_mean(values[idx])
    return out


def axis_profile_measure(dummy_map: PixMap, values, axes_lat, axes_lon, **kwargs):
    '''Vectorised equivalent of the notebook loop
        for each map: dummy_map.raw_data = values[i]; dummy_map.change_pole(axis_i); get_measure(dummy_map)
    for (geom_flag, measure_flag) = (STRIPE, MEAN) and (CAP, D_MEAN2).\n
    The SAME dummy_map is rotated with change_pole in the same order as the loop (so pixel selections,
    including exact ties, are those of the loop); only the per-sample measures are computed at once.
    dummy_map.mask must already be set (as in the notebooks). Returns (nmaps, nsamples).\n
    - kwargs: geom_flag - measure_flag - geom_range - stripe_thickness - min_pix_ratio'''
    geom_flag     = kwargs.get(const.KEY_GEOM_FLAG)
    measure_flag  = kwargs.get(const.KEY_MEASURE_FLAG)
    geom_range    = kwargs.get(const.KEY_GEOM_RANGE, su.get_range())
    thickness     = kwargs.get(const.KEY_STRIPE_THICKNESS, 20)
    min_pix_ratio = kwargs.get(const.KEY_MIN_PIX_RATIO, 1)
    if (geom_flag, measure_flag) not in ((const.STRIPE_FLAG, const.MEAN_FLAG), (const.CAP_FLAG, const.D_MEAN2_FLAG)):
        raise ValueError(f"axis_profile_measure supports STRIPE/MEAN and CAP/DMEAN2, not {geom_flag}/{measure_flag}")
    values  = np.atleast_2d(values)
    visible = np.ones(values.shape[1], bool) if dummy_map.mask is None else np.logical_not(dummy_map.mask)
    out     = np.empty((len(values), len(geom_range)))
    for i in range(len(values)):
        dummy_map.raw_data = values[i]
        dummy_map.change_pole(axes_lat[i], axes_lon[i])
        z = dummy_map.raw_pos[:, 2]
        sel, rest = _axis_profile_selections(z, geom_flag, geom_range, thickness)
        ratio, _  = _visible_ratio(sel, visible)
        if geom_flag == const.STRIPE_FLAG:
            res = _masked_means(sel, visible, values[i])
            invalid = ratio < min_pix_ratio                       # NaN ratio (empty) passes, as before
        else:
            ratio_b, _ = _visible_ratio(rest, visible)
            res = (_masked_means(sel, visible, values[i]) - _masked_means(rest, visible, values[i]))**2
            invalid = (ratio < min_pix_ratio) | (ratio_b < min_pix_ratio)
        res[invalid] = np.nan
        out[i] = res
    return out


def top_cap_stats_by_direction(rot_map: PixMap, cap_angle, dir_lat, dir_lon, data_maps, stat_funcs,
                               min_pix_ratio):
    '''Equivalent of the per-direction cap loop of the notebooks without building PixMaps:
        rot_map.change_pole(direction)  (same object, same order -> same selections, incl. ties)
        top = rotated z > cos(cap_angle);  NaN if the visible fraction of top < min_pix_ratio
        stat(visible top values of each map)
    - data_maps: list of full-sky arrays (RING), masked with rot_map.mask\n
    - stat_funcs: {name: f(list of visible-top arrays, one per map) -> float}; pass the same statistic
      functions as the original code (e.g. stat_utils.fast_var) for bit-identical results\n
    Returns {name: (ndir,) array}.'''
    visible = None if rot_map.mask is None else np.logical_not(rot_map.mask)
    z_cap   = coords.angle_to_z(cap_angle)
    out     = {name: np.empty(len(dir_lat)) for name in stat_funcs}
    for i in range(len(dir_lat)):
        rot_map.change_pole(dir_lat[i], dir_lon[i])
        top = rot_map.raw_pos[:, 2] > z_cap
        if visible is None:
            ratio, idx = 1.0, np.flatnonzero(top)
        else:
            n_all = np.count_nonzero(top)
            idx   = np.flatnonzero(top & visible)
            with np.errstate(divide = 'ignore', invalid = 'ignore'):
                ratio = np.float64(idx.size) / n_all
        invalid = ratio < min_pix_ratio
        vals = [np.asarray(m)[idx] for m in data_maps]
        for name, f in stat_funcs.items():
            out[name][i] = np.nan if invalid else f(vals)
    return out


def _var_like_var_pix_map(arr):
    '''stat_utils.var_pix_map on an already-extracted array (0 if empty).'''
    return 0 if len(arr) == 0 else su.fast_var(arr)


# Handy Function to Compute Measures with Common Stripe Limits
def calc_stripe_measure_subtract_mean_field(
        pix_map: PixMap,
        sims_maps: list[PixMap],
        **kwargs):
    # Init
    max_sim_num   = kwargs.get(const.KEY_MAX_SIM_NUM)
    geom_range    = kwargs.get(const.KEY_GEOM_RANGE, su.get_range())
    min_pix_ratio = kwargs.get(const.KEY_MIN_PIX_RATIO, 1)
    measure_flag  = kwargs.get(const.KEY_MEASURE_FLAG, const.STD_FLAG)
    stripe_thickness = kwargs.get(const.KEY_STRIPE_THICKNESS, 20)
    stripe_starts, stripe_centers, stripe_ends = \
        geom.get_stripe_limits(stripe_thickness, geom_range)
    mfunc = func_dict[measure_flag]
    main_measure = np.zeros(len(stripe_centers))
    aux_measures = np.zeros((max_sim_num, len(geom_range)))
    # Loop in Measure Samples, That Are: Stripe Centers
    for m_i in range(len(stripe_centers)):
        start, end = stripe_starts[m_i], stripe_ends[m_i]
        stripe_filter, rest_filter = \
            geom.get_stripe_rest_selection_filters(pix_map, start, end)
        # Take Common Stripe
        dummy_stripe = pix_map.extract_selection(stripe_filter)
        visible_ratio = dummy_stripe.get_visible_pixels_ratio()
        if visible_ratio < min_pix_ratio:
            main_measure[m_i] = np.nan
            continue
        # If It Is Visible Enough Compute Measure
        main_measure[m_i] = mfunc(dummy_stripe, None)
        for sim_num in range(max_sim_num):
            dummy_stripe.raw_data = sims_maps[sim_num].raw_data[stripe_filter]
            aux_measures[sim_num, m_i] = mfunc(dummy_stripe, None)
    ''' Don't normalize for the moment!
    # Normalize
    main_measure = mu.get_normalized_to_mean(main_measure)
    for sim_num in range(max_sim_num):
        aux_measures[sim_num] = mu.get_normalized_to_mean(aux_measures[sim_num])
    '''
    # Subtract Mean Field
    _mean  = np.mean(aux_measures, axis = 0)
    _var   = np.var(aux_measures, axis = 0)
    return (main_measure - _mean) / _var
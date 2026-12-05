'''
Fast local-measure maps (disc statistics in every direction) for many maps at once.

Equivalent to the notebook loop
    for each disc size, for each direction:
        dummy_map.change_pole(dir); top = raw_pos_z > cos(disc)
        measure(top cap of each map, visible pixels only); NaN if visible ratio < min_pix_ratio
but computed from power sums
    S_k[dir, map] = sum_{pix in disc, visible} T[map, pix]^k        (k = 0..4)
from which every moment-based measure follows.

Two engines, same definition of a disc (pixel centre inside: z > cos(r) after rotating the
direction to the north pole, with the rotation of PixMap.change_pole):

* "dense"     -- W @ T^k matrix products (BLAS). Fastest at low NSIDE, but keeps all maps,
                 their powers and a (directions x pixels) matrix in RAM: ~4 GB at NSIDE 64,
                 ~15 GB at 128, ~54 GB at 256.
* "twolevel"  -- streaming, bounded memory, for any NSIDE. Pixels are grouped into
                 superpixels (NESTED ordering). Superpixels entirely inside a disc contribute
                 precomputed power sums; only superpixels cut by a disc edge are tested pixel
                 by pixel. The disc sizes are nested, so each direction needs one pass:
                 contributions are binned by the first disc they enter and accumulated.
                 Maps are read in batches sized to `max_ram_gb` (a memmap works as input).

`compute_local_measures(..., method="auto")` uses "dense" when it fits in `max_ram_gb`,
otherwise "twolevel". Measure definitions match the scipy/numpy calls in stat_utils:
    VAR np.var | STD np.std | MEAN np.mean | SKEWNESS scipy skew (biased)
    KURTOSIS scipy kurtosis (biased, Fisher) | MU4 scipy moment(4) | K4 scipy kstat(4)
'''
import numpy as np
import healpy as hp
from numba import njit, prange

from . import const, coords

POWER_SUM_MEASURES = (
    const.MEAN_FLAG,
    const.VAR_FLAG,
    const.STD_FLAG,
    const.SKEWNESS_FLAG,
    const.KURTOSIS_FLAG,
    const.MU4_FLAG,
    const.K4_FLAG,
)
_NPOW = 4          # powers T^1..T^4
_GB   = 1024**3


# =====================================================================================
#  Inputs: a virtual stack of map arrays (e.g. [cmb[None, :], sims_memmap])
# =====================================================================================
class MapStack:
    '''Concatenation along axis 0 of several (n_i, npix) array-likes (ndarray or memmap)
    without copying; slicing [i0:i1] returns a float64 ndarray.'''
    def __init__(self, parts):
        if isinstance(parts, np.ndarray):
            parts = [parts]
        self.parts  = [p if p.ndim == 2 else p[None, :] for p in parts]
        self.npix   = self.parts[0].shape[1]
        assert all(p.shape[1] == self.npix for p in self.parts), "maps must have the same npix"
        self.bounds = np.cumsum([0] + [len(p) for p in self.parts])

    def __len__(self):
        return int(self.bounds[-1])

    def __getitem__(self, sl):
        i0, i1, _ = sl.indices(len(self))
        out = np.empty((i1 - i0, self.npix))
        for p, b0, b1 in zip(self.parts, self.bounds[:-1], self.bounds[1:]):
            lo, hi = max(i0, b0), min(i1, b1)
            if lo < hi:
                out[lo - i0:hi - i0] = p[lo - b0:hi - b0]
        return out


# =====================================================================================
#  Shared geometry and moment algebra
# =====================================================================================
def get_direction_rows(dir_nside):
    '''Third row of the rotation that takes each direction to the north pole
    (the rotation of PixMap.change_pole / coords.rotate_pole_to_north).
    z of a pixel after rotation = pos @ row. Returns (ndir, 3).'''
    dir_lat, dir_lon = coords.get_healpix_latlon(dir_nside)
    rows = np.empty((len(dir_lat), 3))
    eye  = np.eye(3)
    for i in range(len(dir_lat)):
        rows[i] = coords.rotate_pole_to_north(eye, dir_lat[i], dir_lon[i])[:, 2]
    return rows


def get_direction_z_matrix(nside, dir_nside):
    '''z-coordinate of every map pixel after rotating each direction of the dir_nside grid
    to the north pole (same rotation as PixMap.change_pole). (ndir, npix) -- dense engine only.'''
    dir_lat, dir_lon = coords.get_healpix_latlon(dir_nside)
    pos     = coords.get_healpix_xyz(nside)
    z_mat   = np.empty((len(dir_lat), len(pos)))
    for i in range(len(dir_lat)):
        z_mat[i] = coords.rotate_pole_to_north(pos, dir_lat[i], dir_lon[i])[:, 2]
    return z_mat


def _central_moments(s0, s1, s2, s3, s4):
    '''Biased central moments m2, m3, m4 and mean from raw power sums.'''
    mu  = s1 / s0
    e2  = s2 / s0
    e3  = s3 / s0
    e4  = s4 / s0
    m2  = e2 - mu**2
    m3  = e3 - 3 * mu * e2 + 2 * mu**3
    m4  = e4 - 4 * mu * e3 + 6 * mu**2 * e2 - 3 * mu**4
    return mu, m2, m3, m4


def _measure_from_moments(flag, n, mu, m2, m3, m4):
    if flag == const.MEAN_FLAG:
        return mu
    if flag == const.VAR_FLAG:
        return m2
    if flag == const.STD_FLAG:
        return np.sqrt(m2)
    if flag == const.SKEWNESS_FLAG:
        return m3 / m2**1.5
    if flag == const.KURTOSIS_FLAG:
        return m4 / m2**2 - 3
    if flag == const.MU4_FLAG:
        return m4
    if flag == const.K4_FLAG:
        return n**2 * ((n + 1) * m4 - 3 * (n - 1) * m2**2) / ((n - 1) * (n - 2) * (n - 3))
    raise ValueError(f"Measure {flag} is not a power-sum measure; supported: {POWER_SUM_MEASURES}")


def _measures_from_sums(measure_flags, n_vis, valid, s1, s2, s3, s4):
    '''s_k: (..., nmaps); n_vis, valid broadcastable. Returns {flag: array like s1}.'''
    out = {}
    with np.errstate(divide = 'ignore', invalid = 'ignore'):
        mu, m2, m3, m4 = _central_moments(n_vis, s1, s2, s3, s4)
        for flag in measure_flags:
            val = _measure_from_moments(flag, n_vis, mu, m2, m3, m4)
            out[flag] = np.where(valid, val, np.nan)
    return out


def _check_flags(measure_flags):
    for flag in measure_flags:
        if flag not in POWER_SUM_MEASURES:
            raise ValueError(f"Measure {flag} is not supported by the power-sum engine")


# =====================================================================================
#  Memory planning
# =====================================================================================
def estimate_dense_ram_gb(nmaps, npix, ndir, ndisc, nflags, dir_block = 512):
    b = 8.0
    maps    = nmaps * npix * b * 2          # stacked maps + transient copy
    powers  = _NPOW * nmaps * npix * b
    zmat    = ndir * npix * b
    wblock  = dir_block * npix * (b + 1)
    results = (nflags * ndisc * nmaps * ndir) * b
    return (maps + powers + zmat + wblock + results) / _GB


def default_superpix_nside(nside):
    '''Superpixels of 16-64 subpixels at high NSIDE; plain pixels at NSIDE <= 64.'''
    return int(min(nside, max(64, nside // 8)))


def _twolevel_fixed_gb(npix, nsp, ndir, ndisc, nmaps, nflags):
    b = 8.0
    geometry = npix * 3 * b + npix * 8 + npix * b   # nested positions + ring->nested index + visibility
    geometry += 2 * npix * b                        # one-map temporaries (gather, powers)
    sp       = nsp * 3 * b * 2
    results  = (nflags * ndisc * nmaps * ndir) * b
    return (geometry + sp + results) / _GB


def _twolevel_per_map_gb(npix, nsp, ndir, ndisc):
    b = 8.0
    return (2 * npix * b                        # ring batch (read) + nested batch
            + nsp * _NPOW * b                   # superpixel power sums
            + ndisc * ndir * _NPOW * b) / _GB   # power sums for all discs/directions


def plan_twolevel_batch(nmaps, npix, nsp, ndir, ndisc, nflags, max_ram_gb):
    fixed   = _twolevel_fixed_gb(npix, nsp, ndir, ndisc, nmaps, nflags)
    per_map = _twolevel_per_map_gb(npix, nsp, ndir, ndisc)
    free    = max_ram_gb - fixed
    if free < per_map:
        raise MemoryError(f"max_ram_gb={max_ram_gb} too small: fixed {fixed:.1f} GB + "
                          f"{per_map:.2f} GB per map needed")
    return int(min(nmaps, free // per_map)), fixed, per_map


# =====================================================================================
#  Dense engine (BLAS)
# =====================================================================================
class _LoopRotationZ:
    '''Rotated z of every pixel for every direction, produced by replaying the notebooks' loop
        dummy = PixMap.create_dummy(nside)            # once
        for disc in discs: for dir in directions: dummy.change_pole(dir)
    so pixels lying exactly on a disc edge are classified with the same rounding as the original code.
    One (ndir, npix) block per disc, generated on demand in disc order.'''
    def __init__(self, nside, dir_nside):
        from .dtypes import PixMap
        self.dummy = PixMap.create_dummy(nside)
        self.lat, self.lon = coords.get_healpix_latlon(dir_nside)

    def next_disc(self):
        z = np.empty((len(self.lat), len(self.dummy.raw_pos)))
        for i in range(len(self.lat)):
            self.dummy.change_pole(self.lat[i], self.lon[i])
            z[i] = self.dummy.raw_pos[:, 2]
        return z


def _compute_dense(maps, mask, disc_sizes, measure_flags, dir_nside, min_pix_ratio,
                   dir_block, z_matrix, tracker, loop_geometry = True):
    maps    = np.asarray(maps, dtype = np.float64)
    nmaps, npix = maps.shape
    nside   = coords.get_nside(npix)
    loop_z  = None
    if z_matrix is None:
        if loop_geometry:
            loop_z = _LoopRotationZ(nside, dir_nside)
        else:
            z_matrix = get_direction_z_matrix(nside, dir_nside)
    ndir    = coords.get_npix(dir_nside)
    visible = np.ones(npix, dtype = bool) if mask is None else np.logical_not(mask)
    powers_t = [np.ascontiguousarray(maps.T ** k) for k in range(1, _NPOW + 1)]

    results     = {flag: np.full((len(disc_sizes), nmaps, ndir), np.nan) for flag in measure_flags}
    results["N"] = np.zeros((len(disc_sizes), ndir))
    nblocks     = int(np.ceil(ndir / dir_block))
    step        = 0
    for ds_i, disc_size in enumerate(disc_sizes):
        z_border = coords.angle_to_z(disc_size)
        z_disc   = loop_z.next_disc() if loop_z is not None else z_matrix
        for b in range(nblocks):
            if tracker is not None:
                tracker.update(step, label = f"disc {disc_size}deg ({ds_i + 1}/{len(disc_sizes)})")
            sl      = slice(b * dir_block, min((b + 1) * dir_block, ndir))
            top     = z_disc[sl] > z_border                         # (nb, npix)
            w       = (top & visible[None, :]).astype(np.float64)
            n_top   = top.sum(axis = 1)
            n_vis   = w.sum(axis = 1)
            ratio   = np.where(n_top > 0, n_vis / np.maximum(n_top, 1), 0.0)
            valid   = (ratio >= min_pix_ratio)[:, None]
            s       = [w @ p for p in powers_t]                     # 4 x (nb, nmaps)
            vals    = _measures_from_sums(measure_flags, n_vis[:, None], valid, *s)
            for flag in measure_flags:
                results[flag][ds_i, :, sl] = vals[flag].T
            results["N"][ds_i, sl] = n_vis
            step += 1
    return results


# =====================================================================================
#  Two-level engine (streaming, bounded memory)
# =====================================================================================
@njit(parallel = True, fastmath = False, cache = True)
def _twolevel_kernel(x_nested, sp_sums, pos_nested, sp_center, rows, cos_r,
                     cos_in, cos_out, npow):
    '''Power sums over nested discs for every direction.
    x_nested : (B, npix) map values in NESTED order (masked pixels already 0)
    sp_sums  : (nsp, B, npow) superpixel sums of x^1..x^npow
    pos_nested, sp_center : (npix, 3), (nsp, 3)
    rows     : (ndir, 3)   z after rotation = pos @ row
    cos_r    : (ndisc,)    disc radius cosines, discs sorted by increasing radius
    cos_in   : (ndisc,)    superpixel entirely inside disc j  if c > cos_in[j]
    cos_out  : (ndisc,)    superpixel entirely outside disc j if c <= cos_out[j]
    returns  : (ndisc, ndir, B, npow) cumulative sums S_k for each disc'''
    B      = x_nested.shape[0]
    npix   = x_nested.shape[1]
    nsp    = sp_center.shape[0]
    sub    = npix // nsp
    ndisc  = cos_r.shape[0]
    ndir   = rows.shape[0]
    out    = np.zeros((ndisc, ndir, B, npow))
    for i in prange(ndir):
        d0, d1, d2 = rows[i, 0], rows[i, 1], rows[i, 2]
        bins = np.zeros((ndisc + 1, B, npow))
        for s in range(nsp):
            c = sp_center[s, 0] * d0 + sp_center[s, 1] * d1 + sp_center[s, 2] * d2
            # first disc where the superpixel is not entirely outside / entirely inside
            j_out = ndisc
            for j in range(ndisc):
                if c > cos_out[j]:
                    j_out = j
                    break
            if j_out == ndisc:
                continue
            j_in = ndisc
            for j in range(j_out, ndisc):
                if c > cos_in[j]:
                    j_in = j
                    break
            if j_out == j_in:
                for b in range(B):
                    for k in range(npow):
                        bins[j_in, b, k] += sp_sums[s, b, k]
                continue
            # boundary superpixel: test each subpixel centre (same rule as the dense engine)
            for q in range(s * sub, (s + 1) * sub):
                z = pos_nested[q, 0] * d0 + pos_nested[q, 1] * d1 + pos_nested[q, 2] * d2
                j_sub = j_in
                for j in range(j_out, j_in):
                    if z > cos_r[j]:
                        j_sub = j
                        break
                if j_sub == ndisc:
                    continue
                for b in range(B):
                    x = x_nested[b, q]
                    p = x
                    for k in range(npow):
                        bins[j_sub, b, k] += p
                        p *= x
        acc = np.zeros((B, npow))
        for j in range(ndisc):
            for b in range(B):
                for k in range(npow):
                    acc[b, k] += bins[j, b, k]
                    out[j, i, b, k] = acc[b, k]
    return out


@njit(parallel = True, cache = True)
def _gather_nested_and_sp_sums(x_ring, nest2ring, vis_nested, sub, npow, x_out, sp_out, b):
    '''x_out[b] = x_ring[nest2ring] * vis ; sp_out[:, b, k] = superpixel sums of x^(k+1).'''
    nsp = sp_out.shape[0]
    for s in prange(nsp):
        acc = np.zeros(npow)
        for q in range(s * sub, (s + 1) * sub):
            x = x_ring[nest2ring[q]] * vis_nested[q]
            x_out[b, q] = x
            p = x
            for k in range(npow):
                acc[k] += p
                p *= x
        for k in range(npow):
            sp_out[s, b, k] = acc[k]


class _TwoLevelGeometry:
    '''Everything that depends only on (nside, mask, superpixel nside, directions, discs).'''
    def __init__(self, nside, mask, superpix_nside, dir_nside, disc_sizes_sorted, eps = 1e-9):
        self.nside  = nside
        self.npix   = coords.get_npix(nside)
        self.nside_s = superpix_nside
        self.nsp    = coords.get_npix(superpix_nside)
        self.sub    = self.npix // self.nsp
        self.nest2ring = hp.nest2ring(nside, np.arange(self.npix))
        self.pos_nested = self._nested_positions()
        self.sp_center = np.ascontiguousarray(np.column_stack(
            hp.pix2vec(superpix_nside, np.arange(self.nsp), nest = True)))
        # max angular distance of a subpixel centre from its superpixel centre
        cos_min = np.inf
        for s0 in range(0, self.nsp, 4096):
            s1  = min(self.nsp, s0 + 4096)
            blk = self.pos_nested[s0 * self.sub:s1 * self.sub].reshape(s1 - s0, self.sub, 3)
            cos_min = min(cos_min, np.min(np.einsum('ijk,ik->ij', blk, self.sp_center[s0:s1])))
        self.rho = float(np.arccos(np.clip(cos_min, -1, 1))) + eps
        self.rows = get_direction_rows(dir_nside)
        r   = np.radians(np.asarray(disc_sizes_sorted, dtype = float))
        self.cos_r   = np.cos(r)
        # inside: angle + rho < r - eps  <=>  c > cos(r - rho - eps)   (impossible if r - rho - eps <= 0)
        r_in  = r - self.rho - eps
        self.cos_in  = np.where(r_in > 0, np.cos(np.clip(r_in, 0, np.pi)), 2.0)
        # outside: angle - rho > r + eps <=> c <= cos(r + rho + eps)   (never if r + rho + eps >= pi)
        r_out = r + self.rho + eps
        self.cos_out = np.where(r_out < np.pi, np.cos(np.clip(r_out, 0, np.pi)), -2.0)
        vis_ring = np.ones(self.npix) if mask is None else np.logical_not(mask).astype(np.float64)
        self.vis_nested = vis_ring[self.nest2ring]

    def _nested_positions(self):
        pos = np.empty((self.npix, 3))
        chunk = 1 << 22
        for p0 in range(0, self.npix, chunk):
            p1 = min(self.npix, p0 + chunk)
            pos[p0:p1] = np.column_stack(hp.pix2vec(self.nside, np.arange(p0, p1), nest = True))
        return pos

    def sums(self, x_ring_batch, npow):
        '''Power sums (ndisc, ndir, B, npow) of a batch of RING maps (masked pixels excluded).
        Working memory: the batch in NESTED order + one map-sized temporary.'''
        B = x_ring_batch.shape[0]
        x = np.empty((B, self.npix))
        sp_sums = np.empty((self.nsp, B, npow))
        for b in range(B):
            _gather_nested_and_sp_sums(np.ascontiguousarray(x_ring_batch[b]), self.nest2ring,
                                       self.vis_nested, self.sub, npow, x, sp_sums, b)
        return _twolevel_kernel(x, sp_sums, self.pos_nested, self.sp_center,
                                self.rows, self.cos_r, self.cos_in, self.cos_out, npow)


def _compute_twolevel(maps, mask, disc_sizes, measure_flags, dir_nside, min_pix_ratio,
                      superpix_nside, max_ram_gb, batch_size, tracker):
    stack   = maps if isinstance(maps, MapStack) else MapStack(maps)
    nmaps, npix = len(stack), stack.npix
    nside   = coords.get_nside(npix)
    nsp_nside = superpix_nside or default_superpix_nside(nside)
    order   = np.argsort(disc_sizes)                 # kernel needs increasing radii
    discs_sorted = np.asarray(disc_sizes, dtype = float)[order]
    geo     = _TwoLevelGeometry(nside, mask, nsp_nside, dir_nside, discs_sorted)
    ndir, ndisc = geo.rows.shape[0], len(disc_sizes)
    if batch_size is None:
        batch_size, _, _ = plan_twolevel_batch(nmaps, npix, geo.nsp, ndir, ndisc,
                                               len(measure_flags), max_ram_gb)
    # pixel counts (map independent): all pixels and visible pixels in each disc
    counts = _twolevel_kernel(np.ascontiguousarray(np.vstack([np.ones(npix), geo.vis_nested])),
                              np.stack([np.ones(geo.nsp) * geo.sub,
                                        geo.vis_nested.reshape(geo.nsp, geo.sub).sum(axis = 1)],
                                       axis = 1)[:, :, None],
                              geo.pos_nested, geo.sp_center, geo.rows, geo.cos_r, geo.cos_in,
                              geo.cos_out, 1)[:, :, :, 0]      # (ndisc, ndir, 2)
    n_top, n_vis = counts[:, :, 0], counts[:, :, 1]
    ratio = np.where(n_top > 0, n_vis / np.maximum(n_top, 1), 0.0)
    valid = ratio >= min_pix_ratio                              # (ndisc, ndir)

    results = {flag: np.full((ndisc, nmaps, ndir), np.nan) for flag in measure_flags}
    nbatches = int(np.ceil(nmaps / batch_size))
    for bi in range(nbatches):
        i0, i1 = bi * batch_size, min(nmaps, (bi + 1) * batch_size)
        if tracker is not None:
            tracker.update(bi, label = f"maps {i0}-{i1 - 1} of {nmaps} (batch {bi + 1}/{nbatches})")
        s = geo.sums(stack[i0:i1], _NPOW)                       # (ndisc, ndir, B, 4)
        vals = _measures_from_sums(measure_flags, n_vis[:, :, None], valid[:, :, None],
                                   s[..., 0], s[..., 1], s[..., 2], s[..., 3])
        for flag in measure_flags:
            results[flag][:, i0:i1, :] = np.transpose(vals[flag], (0, 2, 1))
    # back to the caller's disc order
    inv = np.empty_like(order); inv[order] = np.arange(ndisc)
    for flag in measure_flags:
        results[flag] = results[flag][inv]
    results["N"] = n_vis[inv]
    return results


# =====================================================================================
#  Public entry point
# =====================================================================================
def compute_local_measures(maps,
                           mask,
                           disc_sizes,
                           measure_flags,
                           dir_nside = 16,
                           min_pix_ratio = 0.1,
                           method = "auto",
                           max_ram_gb = 12,
                           superpix_nside = None,
                           batch_size = None,
                           dir_block = 512,
                           z_matrix = None,
                           loop_geometry = True,
                           tracker = None):
    '''Local (disc) measures of many maps in every direction.\n
    - maps: (nmaps, npix) array/memmap, or a list of them (e.g. [cmb[None, :], sims_memmap]),
      RING ordering, already preprocessed\n
    - mask: (npix,) bool, True = masked, or None\n
    - disc_sizes: disc radii in degrees\n
    - measure_flags: subset of POWER_SUM_MEASURES (all are computed from the same sums)\n
    - method: "auto" (dense if it fits in max_ram_gb, else twolevel), "dense" or "twolevel"\n
    - max_ram_gb: memory budget used to choose the method and the twolevel batch size\n
    - superpix_nside: twolevel superpixel NSIDE (default: default_superpix_nside(nside))\n
    - loop_geometry (dense only): replay the notebooks' change_pole sequence, so pixels lying exactly on a
      disc edge are classified as in the original code (default; ~1 extra minute at NSIDE 64)\n
    - tracker: optional run_utils.RunTracker; its total is set here\n
    Returns {flag: (ndisc, nmaps, ndir) array, "N": (ndisc, ndir) visible-pixel counts,
             "method": the engine used}.'''
    _check_flags(measure_flags)
    stack = maps if isinstance(maps, MapStack) else MapStack(maps)
    nmaps, npix = len(stack), stack.npix
    ndir  = coords.get_npix(dir_nside)
    if method == "auto":
        need = estimate_dense_ram_gb(nmaps, npix, ndir, len(disc_sizes), len(measure_flags), dir_block)
        method = "dense" if need <= max_ram_gb else "twolevel"
    if method == "dense":
        if tracker is not None:
            tracker.total = len(disc_sizes) * int(np.ceil(ndir / dir_block))
        res = _compute_dense(stack[0:nmaps], mask, disc_sizes, measure_flags, dir_nside,
                             min_pix_ratio, dir_block, z_matrix, tracker, loop_geometry)
    elif method == "twolevel":
        if tracker is not None:
            nside = coords.get_nside(npix)
            nsp   = coords.get_npix(superpix_nside or default_superpix_nside(nside))
            bs    = batch_size or plan_twolevel_batch(nmaps, npix, nsp, ndir, len(disc_sizes),
                                                      len(measure_flags), max_ram_gb)[0]
            tracker.total = int(np.ceil(nmaps / bs))
        res = _compute_twolevel(stack, mask, disc_sizes, measure_flags, dir_nside, min_pix_ratio,
                                superpix_nside, max_ram_gb, batch_size, tracker)
    else:
        raise ValueError(f"unknown method {method!r}")
    if tracker is not None:
        tracker.finish()
    res["method"] = method
    return res


def save_local_measures(results, disc_sizes, base_path, series, n_cmb = 1):
    '''Write results in the notebooks' text format:\n
    {series}_cmb_{flag}_{disc}cap.txt  (ndir,)       -- first map\n
    {series}_sims_{flag}_{disc}cap.txt (nsims, ndir) -- remaining maps'''
    for flag, arr in results.items():
        if flag in ("N", "method"):
            continue
        _mflag = flag.lower()
        for ds_i, disc_size in enumerate(disc_sizes):
            np.savetxt(base_path + f"{series}_cmb_{_mflag}_{disc_size:02}cap.txt", arr[ds_i, 0] if n_cmb == 1 else arr[ds_i, :n_cmb])
            np.savetxt(base_path + f"{series}_sims_{_mflag}_{disc_size:02}cap.txt", arr[ds_i, n_cmb:])

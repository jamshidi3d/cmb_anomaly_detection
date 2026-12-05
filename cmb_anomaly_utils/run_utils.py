import os
import time
import datetime
import numpy as np

from . import const, coords, file_reader as freader, stat_utils
from .dtypes import PixMap


class RunTracker:
    '''Lightweight progress / ETA tracker for long loops.\n
    - total: total number of work units\n
    - fpath: optional text file, overwritten with the latest status (to `cat` it during background runs)\n
    - every_sec: minimum seconds between file writes'''
    def __init__(self, total, fpath = None, every_sec = 10):
        self.total      = int(total)
        self.fpath      = fpath
        self.every_sec  = every_sec
        self.t_start    = time.time()
        self._t_written = 0.0

    @staticmethod
    def _fmt_dt(seconds):
        seconds = int(max(seconds, 0))
        h, rem  = divmod(seconds, 3600)
        m, s    = divmod(rem, 60)
        return f"{h}h{m:02}m" if h else f"{m}m{s:02}s"

    def status(self, done, label = ""):
        elapsed = time.time() - self.t_start
        frac    = done / self.total if self.total else 1.0
        if done > 0:
            eta     = elapsed * (self.total - done) / done
            finish  = datetime.datetime.now() + datetime.timedelta(seconds = eta)
            eta_txt = f"ETA {self._fmt_dt(eta)} | finish ~ {finish:%Y-%m-%d %H:%M}"
        else:
            eta_txt = "ETA --"
        prefix = f"{label} | " if label else ""
        return f"{prefix}{done}/{self.total} | {100 * frac:5.1f}% done | elapsed {self._fmt_dt(elapsed)} | {eta_txt}"

    def _write(self, txt):
        if self.fpath is None:
            return
        with open(self.fpath, 'w') as f:
            f.write(txt + "\n")

    def update(self, done, label = ""):
        txt = self.status(done, label)
        print("\r" + txt + " " * 4, end = "")
        now = time.time()
        if now - self._t_written >= self.every_sec:
            self._write(txt)
            self._t_written = now

    def finish(self, label = "finished"):
        txt = self.status(self.total, label)
        print("\r" + txt)
        self._write(txt)

class MapGenerator:
    '''This class generates PixMap(s) that are used for cap and stripe computation\n
    - kwargs: \n
    observable - nside - is_masked \n
    sims_path - cmb_fpath - mask_fpath'''
    def __init__(self, **kwargs):
        self.observable  = kwargs.get(const.KEY_OBSERVABLE, const.OBS_T)
        self.nside       = kwargs.get(const.KEY_NSIDE, 64)
        self.is_masked   = kwargs.get(const.KEY_IS_MASKED, False)
        self.sims_path   = kwargs.get(const.KEY_SIMS_PATH, None)
        self.sims_fnames = self._list_dir(self.sims_path)
        self.noise_path  = kwargs.get(const.KEY_NOISE_PATH, None)
        self.noise_fnames = self._list_dir(self.noise_path)
        self.cmb_fpath   = kwargs.get(const.KEY_CMB_FPATH, None)
        self.mask_fpath  = kwargs.get(const.KEY_MASK_FPATH, None)
        self.mask        = freader.read_fits_mask(self.mask_fpath, self.nside) if self.is_masked else None
        self._pos        = None

    @property
    def pos(self):
        '''Pixel unit vectors (RING), built on first use (1.2 GB at NSIDE 2048).'''
        if self._pos is None:
            self._pos = coords.get_healpix_xyz(self.nside)
        return self._pos

    @property
    def npix(self):
        return coords.get_npix(self.nside)

    @staticmethod
    def _list_dir(path):
        '''Sorted file names, or [] if the folder is not given / does not exist
        (e.g. a notebook that never reads simulations).'''
        if path is None or not os.path.isdir(path):
            return []
        return sorted(os.listdir(path))

    def create_dummy_map(self):
        return PixMap(np.arange(len(self.pos)), self.pos, self.mask)

    def create_cmb_map(self):
        read_func   = freader.fits_func_dict[self.observable]
        _data       = read_func(self.cmb_fpath, self.nside)
        return PixMap(_data, self.pos, self.mask)

    def create_sim_map_from_txt(self, num, use_noise = False, bad_noise_value = 1e8):
        return PixMap(self.read_sim_data(num, use_noise, bad_noise_value), self.pos, self.mask)

    def read_sim_data(self, num, use_noise = False, bad_noise_value = 1e8):
        '''Simulation `num` (+ noise) as a plain array in muK (no PixMap, no position copy).'''
        fpathname  = self.sims_path + self.sims_fnames[num]
        _data      = freader.read_txt_attr(fpathname)
        if use_noise:
            max_noise_num = len(self.noise_fnames)
            noise_num = num % max_noise_num
            while True:
                fpathname = self.noise_path + self.noise_fnames[noise_num]
                _noise = freader.read_txt_attr(fpathname)
                any_inf_values = np.any(_noise > bad_noise_value) or\
                                    np.any(_noise < -bad_noise_value)
                if(any_inf_values):
                    noise_num = (noise_num + 1) % max_noise_num
                    continue
                break
            _data += _noise
        # if self.observable == const.OBS_T:
        #     _data -= np.nanmean(_data)
        return _data

    def create_sims_array(self, max_sim_num, use_noise = False, preprocess = None,
                          cache_fpath = None, show_progress = True,
                          mmap = False, dtype = np.float64):
        '''All simulations as one (max_sim_num, npix) array.\n
        - preprocess: optional function applied in place to each sim PixMap
          (e.g. monopole/dipole removal + high-pass filter; it only touches raw_data)\n
        - cache_fpath: optional .npy file; used if it exists, otherwise written sim by sim
          (never needs all sims in RAM). Encode every setting that changes the content
          (nside, noise, filter, number of sims, dtype) in its name.\n
        - mmap: return a read-only memmap of the cache instead of loading it (for high NSIDE;
          requires cache_fpath). The local-measure engine reads it in batches.\n
        - dtype: storage dtype of a new cache (float32 halves disk/RAM; float64 reproduces
          earlier results bit for bit).'''
        if cache_fpath is not None and os.path.exists(cache_fpath):
            sims = np.load(cache_fpath, mmap_mode = 'r' if mmap else None)
            if len(sims) >= max_sim_num:
                return sims[:max_sim_num]
        if mmap and cache_fpath is None:
            raise ValueError("mmap=True needs a cache_fpath")
        if cache_fpath is not None:
            os.makedirs(os.path.dirname(os.path.abspath(cache_fpath)), exist_ok = True)
            tmp_fpath = cache_fpath + ".partial.npy"
            sims = np.lib.format.open_memmap(tmp_fpath, mode = 'w+', dtype = dtype,
                                             shape = (max_sim_num, self.npix))
        else:
            sims = np.empty((max_sim_num, self.npix), dtype = dtype)
        no_pos  = np.empty((0, 3))
        tracker = RunTracker(total = max_sim_num) if show_progress else None
        for sim_num in range(max_sim_num):
            if tracker is not None:
                tracker.update(sim_num, label = "reading sims")
            sim_pix_map = PixMap(self.read_sim_data(sim_num, use_noise = use_noise), no_pos)
            if preprocess is not None:
                preprocess(sim_pix_map)
            sims[sim_num] = np.asarray(sim_pix_map.raw_data)
        if tracker is not None:
            tracker.finish("sims read")
        if cache_fpath is not None:
            sims.flush()
            del sims
            os.replace(tmp_fpath, cache_fpath)
            return np.load(cache_fpath, mmap_mode = 'r' if mmap else None)
        return sims


class RunInputs:
    def __init__(self, **kwargs) -> None:
        self.observable:'str'           = kwargs.get(const.KEY_OBSERVABLE,       const.OBS_T)
        self.max_sim_num:'int'          = kwargs.get(const.KEY_MAX_SIM_NUM,      const.MAX_SIM_NUM)
        self.sims_path:'str'            = kwargs.get(const.KEY_SIMS_PATH,        None)
        self.noise_path:'str'           = kwargs.get(const.KEY_NOISE_PATH,       None)
        self.cmb_fpath:'str'            = kwargs.get(const.KEY_CMB_FPATH,        None)
        self.mask_fpath:'str'           = kwargs.get(const.KEY_MASK_FPATH,       None)
        self.nside:'int'                = kwargs.get(const.KEY_NSIDE,            64)
        self.dir_nside:'int'            = kwargs.get(const.KEY_DIRNSIDE,         16)
        self.sims_dir_anom_path:'str'   = kwargs.get(const.KEY_SIMS_ANOM_PATH,   None)
        self.cmb_dir_anom_fpath:'str'   = kwargs.get(const.KEY_CMB_ANOM_FPATH,   None)
        self.use_mask:'bool'           = kwargs.get(const.KEY_IS_MASKED,        False)
        self.tpcf_mode:'str'            = kwargs.get(const.KEY_TPCF_MODE,        const.TPCF_TT)
        self.pole_lat:'float'           = kwargs.get(const.KEY_POLE_LAT,         90)
        self.pole_lon:'float'           = kwargs.get(const.KEY_POLE_LON,         0)
        self.min_pix_ratio:'float'      = kwargs.get(const.KEY_MIN_PIX_RATIO,    1)
        self.max_valid_ang:'float'      = kwargs.get(const.KEY_MAX_VALID_ANG,    0)
        self.corr_full_int:'float'      = kwargs.get(const.KEY_CORR_FULL_INT,    1)
        '''Integral of the 2pcf of the full sky'''
        self.std_full:'float'           = kwargs.get(const.KEY_STD_FULL,         1)
        '''Standard deviation of the full sky'''
        self.measure_flag:'str'         = kwargs.get(const.KEY_MEASURE_FLAG,     const.STD_FLAG)
        self.geom_flag:'str'            = kwargs.get(const.KEY_GEOM_FLAG,        const.CAP_FLAG)
        self._measure_start:'float'     = kwargs.get(const.KEY_MEASURE_START,    0)
        self._measure_stop:'float'      = kwargs.get(const.KEY_MEASURE_STOP,     180)
        self._dmeasure_samples          = kwargs.get(const.KEY_DMEASURE_SAMPLES, 1)
        '''dx of measure x'''
        self.cutoff_ratio:'float'       = kwargs.get(const.KEY_CUTOFF_RATIO,     2/3)
        self.ndata_chunks:'int'         = kwargs.get(const.KEY_NDATA_CHUNKS,     4)
        '''Number of chuncks that the data is divided to. Helpful when trying to compute in parallel'''
        self._geom_start                = kwargs.get(const.KEY_GEOM_START,       0)
        self._geom_stop                 = kwargs.get(const.KEY_GEOM_STOP,        180)
        self._dgeom_samples             = kwargs.get(const.KEY_DGEOM_SAMPLES,    5)
        self.stripe_thickness:'float'   = kwargs.get(const.KEY_STRIPE_THICKNESS, 20)
        self.lmax:'int'                 = kwargs.get(const.KEY_LMAX,             20)
        self.ell_filter:'int'           = kwargs.get(const.KEY_ELL_FILTER,       5)
        '''l0 of the butterworth high-pass filtering'''
        self.set_geom_range()
        self.set_measure_range()

    def get_default():
        return RunInputs()

    def set_geom_range(self):
        self.geom_range     = stat_utils.get_range( self._geom_start,
                                                    self._geom_stop, 
                                                    self._dgeom_samples)

    def set_measure_range(self):
        self.measure_range  = stat_utils.get_range( self._measure_start,
                                                    self._measure_stop, 
                                                    self._dmeasure_samples)
    
    # ------ Geom range ------
    @property
    def geom_start(self):
        return self._geom_start

    @geom_start.setter
    def geom_start(self, value):
        self._geom_start = value
        self.set_geom_range()
    
    @property
    def geom_stop(self):
        return self._geom_stop

    @geom_stop.setter
    def geom_stop(self, value):
        self._geom_stop = value
        self.set_geom_range()

    @property
    def delta_geom_samples(self):
        return self._dgeom_samples
    
    @delta_geom_samples.setter
    def delta_geom_samples(self, value):
        self._dgeom_samples = value
        self.set_geom_range()

    # ------ Measure range ------
    @property
    def measure_start(self):
        return self._measure_start
    
    @measure_start.setter
    def measure_start(self, value):
        self._measure_start = value
        self.set_measure_range()

    @property
    def measure_stop(self):
        return self._measure_stop
    
    @measure_stop.setter
    def measure_stop(self, value):
        self._measure_stop = value
        self.set_measure_range()

    @property
    def delta_measure_samples(self):
        return self._dmeasure_samples
    
    @delta_measure_samples.setter
    def delta_measure_samples(self, value):
        self._dmeasure_samples = value
        self.set_measure_range()

    # ------ Backward compatibility ------
    @property
    def is_masked(self):
        '''Old name of `use_mask` (renamed 2026-06). Kept as an alias so older notebooks
        that set `run_inputs.is_masked = True` still enable the mask.'''
        return self.use_mask

    @is_masked.setter
    def is_masked(self, value):
        self.use_mask = value

    # ------ Utility ------
    @property
    def masked_txt(self):
        return 'masked' if self.use_mask else 'inpainted'

    # ------ Conversion ------
    def to_kwargs(self):
        kwargs = {}
        kwargs.setdefault(const.KEY_OBSERVABLE,       self.observable)
        kwargs.setdefault(const.KEY_MAX_SIM_NUM,      self.max_sim_num)
        kwargs.setdefault(const.KEY_SIMS_PATH,        self.sims_path)
        kwargs.setdefault(const.KEY_NOISE_PATH,       self.noise_path)
        kwargs.setdefault(const.KEY_CMB_FPATH,        self.cmb_fpath)
        kwargs.setdefault(const.KEY_MASK_FPATH,       self.mask_fpath)
        kwargs.setdefault(const.KEY_SIMS_ANOM_PATH,   self.sims_dir_anom_path)
        kwargs.setdefault(const.KEY_CMB_ANOM_FPATH,   self.cmb_dir_anom_fpath)
        kwargs.setdefault(const.KEY_NSIDE,            self.nside)
        kwargs.setdefault(const.KEY_DIRNSIDE,         self.dir_nside)
        kwargs.setdefault(const.KEY_IS_MASKED,        self.use_mask)
        kwargs.setdefault(const.KEY_TPCF_MODE,        self.tpcf_mode)
        kwargs.setdefault(const.KEY_POLE_LON,         self.pole_lon)
        kwargs.setdefault(const.KEY_POLE_LAT,         self.pole_lat)
        kwargs.setdefault(const.KEY_MIN_PIX_RATIO,    self.min_pix_ratio)
        kwargs.setdefault(const.KEY_MAX_VALID_ANG,    self.max_valid_ang)
        kwargs.setdefault(const.KEY_CORR_FULL_INT,    self.corr_full_int)
        kwargs.setdefault(const.KEY_STD_FULL,         self.std_full)
        kwargs.setdefault(const.KEY_MEASURE_FLAG,     self.measure_flag)
        kwargs.setdefault(const.KEY_GEOM_FLAG,        self.geom_flag)
        kwargs.setdefault(const.KEY_GEOM_START,       self.geom_start)
        kwargs.setdefault(const.KEY_GEOM_STOP,        self.geom_stop)
        kwargs.setdefault(const.KEY_DGEOM_SAMPLES,    self.delta_geom_samples)
        kwargs.setdefault(const.KEY_GEOM_RANGE,       self.geom_range)
        kwargs.setdefault(const.KEY_MEASURE_RANGE,    self.measure_range)
        kwargs.setdefault(const.KEY_MEASURE_START,    self.measure_start)
        kwargs.setdefault(const.KEY_MEASURE_STOP,     self.measure_stop)
        kwargs.setdefault(const.KEY_DMEASURE_SAMPLES, self.delta_measure_samples)
        kwargs.setdefault(const.KEY_CUTOFF_RATIO,     self.cutoff_ratio)
        kwargs.setdefault(const.KEY_NDATA_CHUNKS,     self.ndata_chunks)
        kwargs.setdefault(const.KEY_STRIPE_THICKNESS, self.stripe_thickness)
        kwargs.setdefault(const.KEY_LMAX,             self.lmax)
        kwargs.setdefault(const.KEY_ELL_FILTER,       self.ell_filter)
        return kwargs
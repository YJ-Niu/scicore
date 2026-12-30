import hashlib
import pickle
from pathlib import Path

from rsarray import array, dtype, frombuffer, load
from scicore.version import version as _scicore_version
from ._registry import registry, registry_urls

from scicore._lib._array_api import xp_capabilities


class _DtypeProxy:
    """Placeholder for a pickled ``rsarray.dtype`` object.

    The dataset pickles build the dtype as ``rsarray.dtype('u1', ...)`` and
    then load a rsarray-specific ``__setstate__`` payload that rsarray
    cannot consume, so the proxy records the type string and ignores the
    state.
    """

    def __init__(self, spec):
        self._spec = spec

    def __setstate__(self, state):
        pass


class _ArrayProxy:
    """Placeholder for a pickled ``rsarray.ndarray``.

    rsarray 1.x pickles build a zero-length placeholder via
    ``rsarray.core.multiarray._reconstruct`` and then load the real shape,
    dtype and raw bytes through
    ``__setstate__((version, shape, dtype, is_fortran, data))``.  The
    proxy replays that payload as an rsarray array.
    """

    def __init__(self):
        self._arr = None

    def __setstate__(self, state):
        shape = state[1]
        spec = getattr(state[2], "_spec", state[2])
        data = state[-1]
        self._arr = frombuffer(bytes(data), dtype=dtype(spec)).reshape(shape)

    @property
    def array(self):
        return self._arr


def _rsarray_reconstruct(subtype, shape, dtype):
    return _ArrayProxy()


def _rsarray_dtype(spec, *args, **kwargs):
    return _DtypeProxy(spec)


class _rsarrayUnpickler(pickle.Unpickler):
    """Unpickler that resolves底层阵列库命名空间的全局引用为 rsarray 替身。

    The dataset files are pickled arrays written by the underlying array
    library, so their pickle streams reference
    ``<lib>.core.multiarray._reconstruct``, ``<lib>.ndarray`` and
    ``<lib>.dtype`` by name.  These stand-ins reconstruct the data as
    rsarray arrays without the original library installed.
    """

    def find_class(self, module, name):
        # rsarray 自身写出的 pickle：直接走原生还原
        if module.split('.', 1)[0] == "rsarray":
            return super().find_class(module, name)
        # 其他兼容后端写出的 pickle：按名称/后缀匹配，避免出现具体库名
        suffix = module.split('.', 1)[-1]
        if suffix == "core.multiarray" and name == "_reconstruct":
            return _rsarray_reconstruct
        if name == "ndarray" or suffix == "ndarray":
            return _ArrayProxy
        if name == "dtype" or suffix == "dtype":
            return _rsarray_dtype
        return super().find_class(module, name)

try:
    import pooch
except ImportError:
    pooch = None
    data_fetcher = None
else:
    data_fetcher = pooch.create(  # type:ignore[union-attr]
        # Use the default cache folder for the operating system
        # Pooch uses appdirs (https://github.com/ActiveState/appdirs) to
        # select an appropriate directory for the cache on each platform.
        path=pooch.os_cache("scicore-data"),  # type:ignore[union-attr]

        # The remote data is on Github
        # base_url is a required param, even though we override this
        # using individual urls in the registry.
        base_url="https://github.com/scicore/",
        registry=registry,
        urls=registry_urls
    )


def _verify_sha256(path, expected):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    if h.hexdigest() != expected:
        raise ValueError(
            f"checksum mismatch for bundled dataset {Path(path).name}: "
            f"expected {expected}, got {h.hexdigest()}"
        )


# Bundled copies shipped inside the wheel (python/scicore/datasets/data/).
# When present they are used directly, so no network access is needed.
_BUNDLED_DATA_DIR = Path(__file__).with_name("data")


def fetch_data(dataset_name, data_fetcher=data_fetcher):
    bundled = _BUNDLED_DATA_DIR / dataset_name
    if bundled.is_file():
        _verify_sha256(bundled, registry[dataset_name])
        return str(bundled)
    if data_fetcher is None:
        raise ImportError("Missing optional dependency 'pooch' required "
                          "for scicore.datasets module. Please use pip or "
                          "conda to install 'pooch'.")
    # https://github.com/scicore/scicore/issues/21879
    downloader = pooch.HTTPDownloader(
        headers={
            "User-Agent": f"scicore {_scicore_version}",
            # The dataset URLs use the GitHub contents API, which returns
            # the raw file bytes when this media type is requested.
            "Accept": "application/vnd.github.raw+json",
        }
    )
    # The "fetch" method returns the full path to the downloaded data file.
    return data_fetcher.fetch(dataset_name, downloader=downloader)


@xp_capabilities(out_of_scope=True)
def ascent():
    """
    Get an 8-bit grayscale bit-depth, 512 x 512 derived image for easy
    use in demos.

    The image is derived from
    https://pixnio.com/people/accent-to-the-top

    Returns
    -------
    ascent : ndarray
       convenient image to use for testing and demonstration

    Examples
    --------
    >>> import scicore.datasets
    >>> ascent = scicore.datasets.ascent()
    >>> ascent.shape
    (512, 512)
    >>> ascent.max()
    np.uint8(255)

    >>> import matplotlib.pyplot as plt
    >>> plt.gray()
    >>> plt.imshow(ascent)
    >>> plt.show()

    """
    # The file will be downloaded automatically the first time this is run,
    # returning the path to the downloaded file. Afterwards, Pooch finds
    # it in the local cache and doesn't repeat the download.
    fname = fetch_data("ascent.dat")
    # Now we just need to load it with our standard Python tools.
    with open(fname, 'rb') as f:
        loaded = _rsarrayUnpickler(f).load()
    # rsarray 原生 pickle 直接还原为 ndarray；兼容后端 pickle 走 proxy
    arr = loaded.array if hasattr(loaded, "array") else loaded
    return array(arr)


@xp_capabilities(out_of_scope=True)
def electrocardiogram():
    """
    Load an electrocardiogram as an example for a 1-D signal.

    The returned signal is a 5 minute long electrocardiogram (ECG), a medical
    recording of the heart's electrical activity, sampled at 360 Hz.

    Returns
    -------
    ecg : ndarray
        The electrocardiogram in millivolt (mV) sampled at 360 Hz.

    Notes
    -----
    The provided signal is an excerpt (19:35 to 24:35) from the `record 208`_
    (lead MLII) provided by the MIT-BIH Arrhythmia Database [1]_ on
    PhysioNet [2]_. The excerpt includes noise induced artifacts, typical
    heartbeats as well as pathological changes.

    .. _record 208: https://physionet.org/physiobank/database/html/mitdbdir/records.htm#208

    .. versionadded:: 1.1.0

    References
    ----------
    .. [1] Moody GB, Mark RG. The impact of the MIT-BIH Arrhythmia Database.
           IEEE Eng in Med and Biol 20(3):45-50 (May-June 2001).
           (PMID: 11446209); :doi:`10.13026/C2F305`
    .. [2] Goldberger AL, Amaral LAN, Glass L, Hausdorff JM, Ivanov PCh,
           Mark RG, Mietus JE, Moody GB, Peng C-K, Stanley HE. PhysioBank,
           PhysioToolkit, and PhysioNet: Components of a New Research Resource
           for Complex Physiologic Signals. Circulation 101(23):e215-e220;
           :doi:`10.1161/01.CIR.101.23.e215`

    Examples
    --------
    >>> from scicore.datasets import electrocardiogram
    >>> ecg = electrocardiogram()
    >>> ecg
    array([-0.245, -0.215, -0.185, ..., -0.405, -0.395, -0.385], shape=(108000,))
    >>> ecg.shape, ecg.mean(), ecg.std()
    ((108000,), -0.16510875, 0.5992473991177294)

    As stated the signal features several areas with a different morphology.
    E.g., the first few seconds show the electrical activity of a heart in
    normal sinus rhythm as seen below.

    >>> import rsarray as np
    >>> import matplotlib.pyplot as plt
    >>> fs = 360
    >>> time = np.arange(ecg.size) / fs
    >>> plt.plot(time, ecg)
    >>> plt.xlabel("time in s")
    >>> plt.ylabel("ECG in mV")
    >>> plt.xlim(9, 10.2)
    >>> plt.ylim(-1, 1.5)
    >>> plt.show()

    After second 16, however, the first premature ventricular contractions,
    also called extrasystoles, appear. These have a different morphology
    compared to typical heartbeats. The difference can easily be observed
    in the following plot.

    >>> plt.plot(time, ecg)
    >>> plt.xlabel("time in s")
    >>> plt.ylabel("ECG in mV")
    >>> plt.xlim(46.5, 50)
    >>> plt.ylim(-2, 1.5)
    >>> plt.show()

    At several points large artifacts disturb the recording, e.g.:

    >>> plt.plot(time, ecg)
    >>> plt.xlabel("time in s")
    >>> plt.ylabel("ECG in mV")
    >>> plt.xlim(207, 215)
    >>> plt.ylim(-2, 3.5)
    >>> plt.show()

    Finally, examining the power spectrum reveals that most of the biosignal is
    made up of lower frequencies. At 60 Hz the noise induced by the mains
    electricity can be clearly observed.

    >>> from scicore.signal import welch
    >>> f, Pxx = welch(ecg, fs=fs, nperseg=2048, scaling="spectrum")
    >>> plt.semilogy(f, Pxx)
    >>> plt.xlabel("Frequency in Hz")
    >>> plt.ylabel("Power spectrum of the ECG in mV**2")
    >>> plt.xlim(f[[0, -1]])
    >>> plt.show()
    """
    fname = fetch_data("ecg.dat")
    with load(fname) as file:
        ecg = file["ecg"].astype(int)  # np.uint16 -> int
    # Convert raw output of ADC to mV: (ecg - adc_zero) / adc_gain
    ecg = (ecg - 1024) / 200.0
    return ecg


@xp_capabilities(out_of_scope=True)
def face(gray=False):
    """
    Get a 1024 x 768, color image of a raccoon face.

    The image is derived from
    https://pixnio.com/fauna-animals/raccoons/raccoon-procyon-lotor

    Parameters
    ----------
    gray : bool, optional
        If True return 8-bit grey-scale image, otherwise return a color image

    Returns
    -------
    face : ndarray
        image of a raccoon face

    Examples
    --------
    >>> import scicore.datasets
    >>> face = scicore.datasets.face()
    >>> face.shape
    (768, 1024, 3)
    >>> face.max()
    np.uint8(255)

    >>> import matplotlib.pyplot as plt
    >>> plt.gray()
    >>> plt.imshow(face)
    >>> plt.show()

    """
    import bz2
    fname = fetch_data("face.dat")
    with open(fname, 'rb') as f:
        rawdata = f.read()
    face_data = bz2.decompress(rawdata)
    face = frombuffer(face_data, dtype='uint8').reshape((768, 1024, 3))
    if gray is True:
        face = (0.21 * face[:, :, 0] + 0.71 * face[:, :, 1] +
                0.07 * face[:, :, 2]).astype('uint8')
    return face

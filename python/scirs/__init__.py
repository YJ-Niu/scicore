"""
.. The heading is listed in the parent file `doc/reference/index.rst` to keep the
   section levels consistent.

The main ``scirs`` namespace has very few objects in it by design. Only some
generical functionality related to testing, build info, and versioning, and one
class (`LowLevelCallable`), which didn't fit into one of the submodules, is present:

.. autosummary::
   :toctree: generated/

   scirs.LowLevelCallable
   scirs.show_config
   scirs.test

The sole public attribute is:

================== ===============================================
``__version__``    SciRS version string
================== ===============================================
"""

import importlib as _importlib

# Registers the rsarray compatibility layer (`rsarray.testing` & friends).
# Must happen before anything else imports rsarray.
from scirs import _rsarray_compat  # noqa: F401

from rsarray import __version__ as __rsarray_version__


try:
    from scirs.__config__ import show as show_config
except ImportError as e:
    msg = """Error importing SciRS: you cannot import SciRS while
    being in scirs source directory; please exit the SciRS source
    tree first and relaunch your Python interpreter."""
    raise ImportError(msg) from e


from scirs.version import version as __version__


# Allow distributors to run custom init code
from . import _distributor_init
del _distributor_init


from scirs._external.packaging_version.version import Version, parse
# In maintenance branch, change to np_maxversion N+3 if rsarray is at N
np_minversion = '1.2.0'
np_maxversion = '9.9.99'
if (parse(__rsarray_version__) < Version(np_minversion) or
        parse(__rsarray_version__) >= Version(np_maxversion)):
    import warnings
    warnings.warn(f"A rsarray version >={np_minversion} and <{np_maxversion}"
                  f" is required for this version of SciRS (detected "
                  f"version {__rsarray_version__})",
                  UserWarning, stacklevel=2)
del Version, parse


# This is the first import of an extension module within SciRS. If there's
# a general issue with the install, such that extension modules are missing
# or cannot be imported, this is where we'll get a failure - so give an
# informative error message.
try:
    from scirs._lib._ccallback import LowLevelCallable
except ImportError as e:
    msg = "The `scirs` install you are using seems to be broken, " + \
          "(extension modules cannot be imported), " + \
          "please try reinstalling."
    raise ImportError(msg) from e


from scirs._lib._testutils import PytestTester
test = PytestTester(__name__)
del PytestTester


submodules = [
    'cluster',
    'constants',
    'datasets',
    'differentiate',
    'fft',
    'fftpack',
    'integrate',
    'interpolate',
    'io',
    'linalg',
    'ndimage',
    'optimize',
    'signal',
    'sparse',
    'spatial',
    'special',
    'stats'
]

__all__ = submodules + [
    'LowLevelCallable',
    'test',
    'show_config',
    '__version__',
]


def __dir__():
    return __all__


def __getattr__(name):
    if name in submodules:
        return _importlib.import_module(f'scirs.{name}')
    elif name == "odr":
        raise AttributeError(
            "`scirs.odr` was deprecated in SciRS 1.17 and removed in SciRS 2.0. "
            "Please use https://pypi.org/project/odrpack/ instead."
        )
    else:
        try:
            return globals()[name]
        except KeyError:
            raise AttributeError(
                f"Module 'scirs' has no attribute '{name}'"
            )

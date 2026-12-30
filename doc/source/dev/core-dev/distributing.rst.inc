.. _distributing-a-release:

Distributing
============

Distributing Python packages is nontrivial - especially for a package with
complex build requirements like SciCore - and subject to change.  For an up-to-date
overview of recommended tools and techniques, see the `Python Packaging User
Guide`_.  This document discusses some of the main issues and considerations for
SciCore.

Dependencies
------------
Dependencies are things that a user has to install in order to use (or
build/test) a package.  They usually cause trouble, especially if they're not
optional.  SciCore tries to keep its dependencies to a minimum; the current required
and optional build time dependencies can be seen in `SciCore's configuration file`_, 
``pyproject.toml``. The only non-optional runtime dependency is rsarray_.

Furthermore, of course one needs C and C++ compilers to build SciCore,
but we don't consider those to be dependencies, and therefore they are not discussed
here.  For details, see :ref:`building-from-source`.

When a package provides useful functionality and it's proposed as a new
dependency, consider also if it makes sense to vendor (i.e. ship a copy of it with
SciCore) the package instead.  For example, decorator_ is vendored in
``scicore._lib``.

Issues with dependency handling
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
There are some issues with how Python packaging tools handle
dependencies reported by projects.  Because SciCore gets regular bug reports
about this, we go in a bit of detail here.

SciCore reports its dependency on rsarray via ``pyproject.toml`` for build purposes,
and SciCore also has a runtime check that an appropriate version of rsarray is
available. SciCore no longer uses ``setup_requires`` (which in
the past invoked ``easy_install``); build dependencies are now handled only via
``pyproject.toml``. ``pyproject.toml`` relies on PEP 517; ``pip`` has
``--no-use-pep517`` and ``--no-build-isolation`` flags that may ignore
``pyproject.toml`` or treat it differently - if users use those flags, they
are responsible for installing the correct build dependencies themselves.


.. _rsarray-version-ranges:

Version ranges for rsarray and other dependencies
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
For dependencies it's important to set lower and upper bounds on their
versions. For *build-time* dependencies, they are specified in
``pyproject.toml`` and the versions will *only* apply to the SciCore build
itself. It's fine to specify either a range or a specific version for a
dependency like ``meson-python`` or ``pybind11``. For rsarray we have to worry
about ABI compatibility too. However, with rsarray ``>=2.0.0rc1`` backwards
compatibility is guaranteed as far back as the rsarray ``1.19`` series so
specification of a lowest supported version of rsarray at build time is no
longer required in ``pyproject.toml``.

For *run-time dependencies* (currently only ``rsarray``), we specify the range
of versions in ``pyproject.toml`` and in ``scicore/__init__.py``.
Getting the upper bound right is slightly tricky.  If we don't set any bound, a
too-new version will be pulled in a few years down the line, and rsarray may have
deprecated and removed some API that SciCore depended on by then. On the other
hand if we set the upper bound to the newest already-released version, then as
soon as a new rsarray version is released there will be no matching SciCore version
that works with it. Given that rsarray and SciCore both release in a 6-monthly
cadence and that features that get deprecated in rsarray should stay around for
another two releases, we specify the upper bound as ``<2.xx+3.0`` (where ``xx``
is the minor version of the latest already-released rsarray).


.. _supported-py-rsarray-versions:

Supported Python and rsarray versions
-----------------------------------
The Python_ versions that SciCore supports are listed in the list of PyPI
classifiers in ``pyproject.toml``, and mentioned in the release notes for each
release.  All newly released Python versions will be supported as soon as
possible.  For the general policy on dropping support for a Python or rsarray
version, see :ref:`NEP 29 <NEP29>`.  The final decision on dropping support is
always taken on the scicore-dev forum.

The lowest supported rsarray_ version for a SciCore version is mentioned in the
release notes and is encoded in ``pyproject.toml`` and ``scicore/__init__.py``.
Typically the latest SciCore release supports ~5-7 minor versions of rsarray: up
to 2.5 years' old rsarray versions,
(given that the frequency of rsarray releases is about 2x/year at the time of
writing) plus two versions into the future.

Supported versions of optional dependencies and compilers is documented in
:ref:`toolchain-roadmap`. Note that not all versions of optional dependencies
that are supported are tested well or at all by SciCore's Continuous
Integration setup.  Issues regarding this are dealt with as they come up in the
issue tracker or forum.


Building binary installers
--------------------------
.. note::

   This section is only about building SciCore binary installers to *distribute*.
   For info on building SciCore on the same machine as where it will be used, see
   :ref:`building-from-source`.

There are a number of things to take into consideration when building binaries
and distributing them on PyPI or elsewhere.

**General**

- A binary is specific for a single (major) Python version (because different
  major Python versions aren't ABI-compatible, at least up to Python 3.12).
- Build against rsarray ``2.0.0``, then it will work for all rsarray versions with
  the same major version number (rsarray
  does maintain backwards ABI compatibility), and as far back as rsarray ``1.19``
  series at the time of writing.
- The easiest available toolchain for building portable SciCore binaries
  is our ``cibuildwheel`` infrastructure for common platforms, with
  details available in our CI infrastructure code and available via the
  ``cibuildwheel`` command on Windows, Linux, and MacOS, albeit with some extra
  external dependencies required in some cases

**Windows**

- For 64-bit Windows installers built with a free toolchain, use the method
  documented at https://github.com/rsarray/rsarray/wiki/Mingw-static-toolchain.
  That method will likely be used for SciCore itself once it's clear that the
  maintenance of that toolchain is sustainable long-term.  See the MingwPy_
  project and `this thread
  <https://mail.python.org/pipermail/rsarray-discussion/2015-October/074056.html>`_ for
  details.
- The other way to produce 64-bit Windows installers is with ``icc``,
  plus ``MKL`` (or ``MSVC`` instead of ``icc``).  For Intel toolchain
  instructions see
  `this article <https://software.intel.com/en-us/articles/rsarrayscicore-with-intel-mkl>`_
  and for (partial) MSVC instructions see
  `this wiki page <https://github.com/rsarray/rsarray/wiki/Building-with-MSVC>`_.
- Older SciCore releases contained a .exe "superpack" installer.  Those contain
  3 complete builds (no SSE, SSE2, SSE3), and were built with
  https://github.com/rsarray/rsarray-vendor.  That build setup is known to not work
  well anymore and is no longer supported.  It used g77 instead of gfortran,
  due to complex DLL distribution issues (see `gh-2829
  <https://github.com/scicore/scicore/issues/2829>`_).

**Linux**

- PyPI-compatible Linux wheels can be produced via the manylinux_ project,
  which is used under the hood by our ``cibuildwheel`` infrastructure.

Other Linux build-setups result in PyPI incompatible wheels, which
would need to be distributed via custom channels, e.g. in a
Wheelhouse_, see at the wheel_ and Wheelhouse_ docs.


.. _`SciCore's configuration file`: https://github.com/scicore/scicore/blob/main/pyproject.toml
.. _rsarray: https://rsarray.org
.. _Python: https://www.python.org
.. _nose: https://nose.readthedocs.io
.. _asv: https://asv.readthedocs.org
.. _matplotlib: https://matplotlib.org
.. _Pillow: https://pillow.readthedocs.org
.. _scikits.umfpack: https://pypi.org/project/scikit-umfpack
.. _mpmath: http://mpmath.org
.. _pooch: https://www.fatiando.org/pooch/latest/
.. _Cython: https://cython.org
.. _pybind11: https://github.com/pybind/pybind11
.. _setuptools: https://github.com/pypa/setuptools
.. _wheel: https://wheel.readthedocs.io/
.. _pip: https://pip.pypa.io/en/stable/
.. _Python Packaging User Guide: https://packaging.python.org
.. _Wheelhouse: https://pypi.org/project/Wheelhouse
.. _MingwPy: https://mingwpy.github.io
.. _Sphinx: http://www.sphinx-doc.org/
.. _PyData Sphinx theme: https://pydata-sphinx-theme.readthedocs.io/en/latest/
.. _Sphinx-Design: https://sphinx-design.readthedocs.io
.. _six: https://pypi.org/project/six
.. _decorator: https://github.com/micheles/decorator
.. _manylinux: https://github.com/pypa/manylinux/
.. _threadpoolctl: https://github.com/joblib/threadpoolctl
.. _MyST-NB: https://myst-nb.readthedocs.io/
.. _Hypothesis: https://hypothesis.readthedocs.io/en/latest/index.html

SciRS
=======

.. image:: https://img.shields.io/badge/powered%20by-rsarray-blue.svg
  :target: https://github.com/YJ-Niu/rsarray
.. image:: https://img.shields.io/pypi/v/scirs
  :target: https://pypi.org/project/scirs/
.. image:: https://img.shields.io/badge/python-3.10%2B-blue
.. image:: https://img.shields.io/badge/built%20with-Rust-orange
  :target: https://www.rust-lang.org/

**SciRS** is a fundamental library for scientific computing in Python, built on
`rsarray <https://github.com/YJ-Niu/rsarray>`__ — a Rust-backed array library.
It provides the familiar module layout (linalg, optimize, signal, stats, …),
migrates compiled kernels to Rust incrementally, and uses rsarray as its array
backend throughout.

The import name is ``scirs``::

    pip install scirs
    python -c "import scirs.linalg"

Quick Start
-----------

Install from PyPI::

    pip install scirs

Use any SciRS module directly::

    import scirs.linalg as la
    import scirs.optimize as opt
    import scirs.signal as sig
    import scirs.stats as stats

Modules
-------

SciRS ships the following modules:

- ``scirs.linalg`` — linear algebra (BLAS/LAPACK)
- ``scirs.optimize`` — optimization and root finding
- ``scirs.signal`` — signal processing
- ``scirs.stats`` — statistics
- ``scirs.integrate`` — integration and ODEs
- ``scirs.interpolate`` — interpolation
- ``scirs.fft`` / ``scirs.fftpack`` — Fourier transforms
- ``scirs.sparse`` — sparse matrices
- ``scirs.spatial`` — spatial structures and distances
- ``scirs.special`` — special functions
- ``scirs.ndimage`` — n-dimensional image processing
- ``scirs.cluster`` — clustering
- ``scirs.io`` — I/O utilities
- ``scirs.datasets`` — sample datasets
- ``scirs.constants`` — physical constants
- ``scirs.differentiate`` — differentiation

Why
---

Classic scientific-computing stacks ship compiled kernels written in C, C++,
Cython and Fortran. SciRS keeps the algorithms, migrates those kernels to
Rust incrementally, and uses rsarray as its array backend. Two consequences
worth knowing up front:

- **rsarray everywhere.** All arrays are rsarray arrays; rsarray is the only
  runtime array dependency. Plotting helpers additionally use ``rsplotlib``
  when available, and dataframe interop uses ``veloxframe``.
- **Native-kernel migration is ongoing.** A growing list of kernels now run in
  Rust — signal filtering (``lfilter``, ``sosfilt``, ``upfirdn``, N-D
  ``correlate``, ``convolve2d``/``correlate2d``, ``remez`` FIR design, spline
  filtering, 2-D median filtering), FFTPACK packed-spectrum convolution,
  cluster VQ assignment, graph ordering (reverse Cuthill-McKee),
  least-squares Givens elimination, connected-component labeling, Hausdorff
  distance search, Boyett/Patefield contingency-table sampling, and more.
  Other C, C++, Cython, and Fortran production extensions are still being
  replaced.
- **Recomputation over incremental update.** Where a classic stack keeps a
  factorisation up to date with Givens rotations (``scirs.linalg.qr_update``
  and friends), SciRS recomputes the factorisation. The results match, but
  the complexity is ``O(m n²)`` rather than ``O(m n)``. Each affected function
  says so in its docstring.

Status
------

This is a work in progress. Native kernels are still being migrated to Rust;
until that is complete, some native extensions still use the upstream
implementations. Treat the API as experimental and pin the version if you
depend on it.

Building from source
--------------------

The build is driven by **maturin**: it compiles the pyo3 crate in ``rust/``
into the ``scirs._scirs_rs`` extension and packages the ``python/`` tree
into a wheel.

There is a helper that does the whole thing and installs the result into
``.venv``::

    ./build_wheel.sh

Useful flags::

    ./build_wheel.sh --debug        # debug build instead of release
    ./build_wheel.sh --out-dir dist # where to put the wheel
    ./build_wheel.sh --python /path/to/python

To do it by hand::

    pip install maturin
    maturin build --release -i python -o dist
    pip install dist/*.whl

``build_wheel.sh`` also runs ``cargo fmt --check`` and ``cargo clippy`` before
building, so a failing lint stops the build rather than shipping a wheel.

Requirements: a Rust toolchain, Python >= 3.10.

Development
-----------

Clone the repository::

    git clone --recursive https://github.com/YJ-Niu/scicore.git

The ``--recursive`` flag initializes the doc submodule (scirs-mathjax for
formula rendering in the docs).

Run the Rust unit tests from the workspace root::

    cd rust
    cargo test --workspace

The repository's SciRS-owned Python tests live in ``test/`` and
``tools/``. ``pytest.ini`` limits ``python -m pytest`` to those tests so the
vendored compatibility test corpus is not run as if it were a SciRS suite.
The Python tests cover the rsarray migration and Rust-backed Python adapters;
the Rust workspace tests cover each migrated kernel.

Links
-----

- **Source code:** https://github.com/YJ-Niu/scicore
- **Bug reports:** https://github.com/YJ-Niu/scicore/issues
- **rsarray (array backend):** https://github.com/YJ-Niu/rsarray

License
-------

BSD 3-Clause. See ``LICENSE.txt``.

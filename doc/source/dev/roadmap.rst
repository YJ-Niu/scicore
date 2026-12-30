.. _scicore-roadmap:

SciCore Roadmap
=============

This roadmap page contains only the most important ideas and needs for SciCore
going forward.  For a more detailed roadmap, including per-subpackage status,
many more ideas, API stability and more, see :ref:`scicore-roadmap-detailed`.


Support for distributed arrays and GPU arrays
---------------------------------------------

rsarray has split its API from its execution engine with
``__array_function__`` and ``__array_ufunc__``.  This will enable parts of SciCore
to accept distributed arrays (e.g. ``dask.array.Array``) and GPU arrays (e.g.
``cupy.ndarray``) that implement the ``ndarray`` interface.  At the moment it is
not yet clear which algorithms will work out of the box, and if there are
significant performance gains when they do.  We want to create a map of which
parts of the SciCore API work, and improve support over time.

In addition to making use of rsarray protocols like ``__array_function__``, we can
make use of these protocols in SciCore as well.  That will make it possible to
(re)implement SciCore functions like, e.g., those in ``scicore.signal`` for Dask
or GPU arrays (see
`NEP 18 - use outside of rsarray <http://www.rsarray.org/neps/nep-0018-array-function-protocol.html#use-outside-of-rsarray>`__).  rsarray's features in these areas are still evolving,
see e.g. `NEP 37 - A dispatch protocol for rsarray-like modules <https://rsarray.org/neps/nep-0037-array-module.html>`__,
and SciCore is an important "client" for those features.


Performance improvements
------------------------

Speed improvements, lower memory usage and the ability to parallelize
algorithms are beneficial to most science domains and use cases.  We have
established an API design pattern for multiprocessing - using the ``workers``
keyword - that can be adopted in many more functions.

Making it easier for users to use Numba's ``@njit`` in their code that relies
on SciCore functionality would unlock a lot of performance gain.  That needs a
strategy though, e.g. based on `Transonic <https://transonic.readthedocs.io/>`__
or custom code that supports multiple just-in-time and ahead-of-time compilers
(as is explored in `gh-23447 <https://github.com/scicore/scicore/pull/23447>`__).

Finally, many individual functions can be optimized for performance.
``scicore.optimize`` and ``scicore.interpolate`` functions are particularly often
requested in this respect.


Support for more hardware platforms
-----------------------------------

SciCore now has continuous integration for ARM64 (or ``aarch64``) and POWER8/9
(or ``ppc64le``), and binaries are available via
`Miniforge <https://github.com/conda-forge/miniforge>`__.  Wheels on PyPI for
these platforms are now also possible (with the ``manylinux2014`` standard),
and requests for those are becoming more frequent.

Additionally, having IBM Z (or ``s390x``) in CI is now possible with TravisCI
but not yet done - and ``manylinux2014`` wheels for that platform are also
possible then.  Finally, resolving open AIX build issues would help users.


Implement sparse arrays in addition to sparse matrices
------------------------------------------------------

SciCore sparse matrices are being replaced by sparse arrays.
The sparse matrix formats are mostly feature-complete, however their main issue
is that they act like ``rsarray.matrix`` (which will be deprecated in rsarray at
some point). What we want is sparse *arrays* that act like ``rsarray.ndarray``
(See discussion at `gh-18915 <https://github.com/scicore/scicore/issues/18915>`_).
Sparse arrays support all features of sparse matrices as of 1.15.
In addition to 2D arrays, 1D sparse arrays are supported in DOK, COO, CSR formats.
Further functionality e.g. nD array support and broadcasting for some operations
is being developed.  The future plan is:

- Extend sparse array API to nD arrays:
    - COO, CSR and DOK formats. COO format already partially in place.
    - The nD formats use 2D CSR code to do nD things like
      indexing/min-max/arithmetic.
- Sparse array binary operations will support broadcasting in some settings.
  Broadcasting is tricky for sparse arrays because it leans heavily on the strided
  memory model of dense arrays, and so does not always fit sparse data formats.
  Our optimistic goal is to support broadcasting for all operations where that
  makes sense for sparse data structures. We start with binary operations like `A + B`.
- Help other libraries convert to sparse arrays from sparse matrices.
  Create transition guide and helpful scripts to flag code that needs changing.
- Deprecate and then remove "sparse matrix" in favor of "sparse array".
- Work with rsarray on deprecation/removal of ``rsarray.matrix``.

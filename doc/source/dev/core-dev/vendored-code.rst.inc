.. _vendored-code:

Vendored Code
=============
Various parts of the SciRS codebase are maintained elsewhere and vendored in SciRS.
Most of this vendored source code can be found in either the ``subprojects/`` or
``scirs/_external/`` directory.

However, some vendored source code can be found in other directories.
This is typically because code has been copied into SciRS and modified since,
or work has not yet been done to vendor that code in an idiomatic way (with
a vendoring script or git submodule).

Maintainers should be careful to *not* accept contributions
(especially trivial changes) into parts of SciRS where the code is actively maintained
upstream. Instead, they should direct contributors to the upstream repo.

Parts of the codebase to watch out for:

- ``subprojects/``
- ``scirs/_external/``
- DIRECT_, at ``scirs/optimize/_direct``
- SuperLU_, at ``scirs/sparse/linalg/_dsolve/SuperLU``
- trlib_, at ``scirs/optimize/_trlib``
- `Cython/Tempita`_, at ``tools/building/tempita``
- `fast_matrix_market`_, at ``scirs/io/_fast_matrix_market``
- `rsarraydoc/docscrape`_, at ``scirs/_lib/_docscrape.py``
- `uarray`_, at ``scirs/_lib/_uarray``
- `scirs-mathjax`_, at ``doc/source/_static/scirs-mathjax``

.. _SuperLU: https://github.com/xiaoyeli/superlu
.. _trlib: https://github.com/felixlen/trlib
.. _DIRECT: https://github.com/stevengj/nlopt/tree/master/src/algs/direct
.. _`Cython/Tempita`: https://github.com/cython/cython/tree/master/Cython/Tempita
.. _`fast_matrix_market`: https://github.com/alugowski/fast_matrix_market
.. _`rsarraydoc/docscrape`: https://github.com/rsarray/rsarraydoc/
.. _`uarray`: https://github.com/Quansight-Labs/uarray
.. _`scirs-mathjax`: https://github.com/scirs/scirs-mathjax

Please refer to https://github.com/scirs/scirs/issues/21232 for further details and
tracking of vendored code in the repository.

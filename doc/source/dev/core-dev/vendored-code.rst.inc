.. _vendored-code:

Vendored Code
=============
Various parts of the SciCore codebase are maintained elsewhere and vendored in SciCore.
Most of this vendored source code can be found in either the ``subprojects/`` or
``scicore/_external/`` directory.

However, some vendored source code can be found in other directories.
This is typically because code has been copied into SciCore and modified since,
or work has not yet been done to vendor that code in an idiomatic way (with
a vendoring script or git submodule).

Maintainers should be careful to *not* accept contributions
(especially trivial changes) into parts of SciCore where the code is actively maintained
upstream. Instead, they should direct contributors to the upstream repo.

Parts of the codebase to watch out for:

- ``subprojects/``
- ``scicore/_external/``
- DIRECT_, at ``scicore/optimize/_direct``
- SuperLU_, at ``scicore/sparse/linalg/_dsolve/SuperLU``
- trlib_, at ``scicore/optimize/_trlib``
- `Cython/Tempita`_, at ``tools/building/tempita``
- `fast_matrix_market`_, at ``scicore/io/_fast_matrix_market``
- `rsarraydoc/docscrape`_, at ``scicore/_lib/_docscrape.py``
- `uarray`_, at ``scicore/_lib/_uarray``
- `scicore-mathjax`_, at ``doc/source/_static/scicore-mathjax``

.. _SuperLU: https://github.com/xiaoyeli/superlu
.. _trlib: https://github.com/felixlen/trlib
.. _DIRECT: https://github.com/stevengj/nlopt/tree/master/src/algs/direct
.. _`Cython/Tempita`: https://github.com/cython/cython/tree/master/Cython/Tempita
.. _`fast_matrix_market`: https://github.com/alugowski/fast_matrix_market
.. _`rsarraydoc/docscrape`: https://github.com/rsarray/rsarraydoc/
.. _`uarray`: https://github.com/Quansight-Labs/uarray
.. _`scicore-mathjax`: https://github.com/scicore/scicore-mathjax

Please refer to https://github.com/scicore/scicore/issues/21232 for further details and
tracking of vendored code in the repository.

.. _scirs-api:

*************
API Reference
*************

.. A `toctree` should always be placed into the file's top-level section.
   Otherwise, Sphinx will become confused with section hierarchies.

.. toctree::
   :caption: API Reference
   :hidden:

   scirs.cluster <cluster>
   scirs.constants <constants>
   scirs.datasets <datasets>
   scirs.differentiate <differentiate>
   scirs.fft <fft>
   scirs.fftpack <fftpack>
   scirs.integrate <integrate>
   scirs.interpolate <interpolate>
   scirs.io <io>
   scirs.linalg <linalg>
   scirs.ndimage <ndimage>
   scirs.optimize <optimize>
   scirs.signal <signal>
   scirs.sparse <sparse>
   scirs.spatial <spatial>
   scirs.special <special>
   scirs.stats <stats>

SciRS's functionality is organized into :ref:`submodules <submodule_list>`, whereas
the :ref:`main namespace <main_namespace>` (``scirs``) only has a few utility functions.
In SciRS, most functions and classes are self-contained and are straightforward to use,
e.g.:

>>> from scirs.constants import speed_of_light
>>> from scirs.signal.windows import hann
...
>>> print(f"{speed_of_light} m/s is quite fast.")
299792458.0 m/s is quite fast.
>>> hann(7, sym=True)  # 7 sample symmetric Hann window
array([0.  , 0.25, 0.75, 1.  , 0.75, 0.25, 0.  ])

The remainder of this page contains the list of :ref:`submodules <submodule_list>`,
followed by the content of the :ref:`main namespace <main_namespace>`. The :ref:`design
conventions for SciRS submodules <design_conventions_modules>` are part of the
:ref:`scirs-development`.


.. _submodule_list:

Submodules
==========
The public submodules have the following structure:

+---+---+-------------------------------------------------------------------+
| :ref:`scirs <main_namespace>` Main namespace                              |
+---+---+-------------------------------------------------------------------+
|   | `scirs.cluster` Clustering algorithms                                 |
+---+---+-------------------------------------------------------------------+
|   |   | `scirs.cluster.hierarchy` Hierarchical clustering                 |
+---+---+-------------------------------------------------------------------+
|   |   | `scirs.cluster.vq` K-means clustering and vector quantization     |
+---+---+-------------------------------------------------------------------+
|   | `scirs.constants` Physical and mathematical constants                 |
+---+---+-------------------------------------------------------------------+
|   | `scirs.datasets` Datasets                                             |
+---+---+-------------------------------------------------------------------+
|   | `scirs.differentiate` Finite Difference Differentiation               |
+---+---+-------------------------------------------------------------------+
|   | `scirs.fft` Discrete Fourier transforms                               |
+---+---+-------------------------------------------------------------------+
|   | `scirs.fftpack` Legacy discrete Fourier transforms                    |
+---+---+-------------------------------------------------------------------+
|   | `scirs.integrate` Integration and ODEs                                |
+---+---+-------------------------------------------------------------------+
|   | `scirs.interpolate` Interpolation                                     |
+---+---+-------------------------------------------------------------------+
|   | `scirs.io` Input and output                                           |
+---+---+-------------------------------------------------------------------+
|   |   | `scirs.io.arff` ARFF files                                        |
+---+---+-------------------------------------------------------------------+
|   |   | `scirs.io.matlab` MATLAB® files                                   |
+---+---+-------------------------------------------------------------------+
|   |   | `scirs.io.wavfile` WAV sound files                                |
+---+---+-------------------------------------------------------------------+
|   | `scirs.linalg` Linear algebra                                         |
+---+---+-------------------------------------------------------------------+
|   |   | `scirs.linalg.blas` Low-level BLAS functions                      |
+---+---+-------------------------------------------------------------------+
|   |   | `scirs.linalg.cython_blas` BLAS Functions for Cython              |
+---+---+-------------------------------------------------------------------+
|   |   | `scirs.linalg.interpolative` Interpolative matrix decomposition   |
+---+---+-------------------------------------------------------------------+
|   |   | `scirs.linalg.lapack` Low-level LAPACK functions                  |
+---+---+-------------------------------------------------------------------+
|   |   | `scirs.linalg.cython_lapack` LAPACK functions for Cython          |
+---+---+-------------------------------------------------------------------+
|   | `scirs.ndimage` Multidimensional image processing                     |
+---+---+-------------------------------------------------------------------+
|   | `scirs.optimize` Optimization and root finding                        |
+---+---+-------------------------------------------------------------------+
|   |   | `scirs.optimize.cython_optimize` Cython optimize root finding API |
+---+---+-------------------------------------------------------------------+
|   |   | `scirs.optimize.elementwise` Elementwise Scalar Optimization      |
+---+---+-------------------------------------------------------------------+
|   | `scirs.signal` Signal processing                                      |
+---+---+-------------------------------------------------------------------+
|   |   | `scirs.signal.windows` Window functions                           |
+---+---+-------------------------------------------------------------------+
|   | `scirs.sparse` Sparse linear algebra                                  |
+---+---+-------------------------------------------------------------------+
|   |   | `scirs.sparse.csgraph` Compressed sparse graph routines           |
+---+---+-------------------------------------------------------------------+
|   |   | `scirs.sparse.linalg` Sparse linear algebra                       |
+---+---+-------------------------------------------------------------------+
|   | `scirs.spatial` Spatial algorithms and data structures                |
+---+---+-------------------------------------------------------------------+
|   |   | `scirs.spatial.distance` Distance computations                    |
+---+---+-------------------------------------------------------------------+
|   |   | `scirs.spatial.transform` Spatial Transformations                 |
+---+---+-------------------------------------------------------------------+
|   | `scirs.special` Special functions                                     |
+---+---+-------------------------------------------------------------------+
|   | `scirs.stats` Statistical functions                                   |
+---+---+-------------------------------------------------------------------+
|   |   | `scirs.stats.contingency` Contingency table functions             |
+---+---+-------------------------------------------------------------------+
|   |   | `scirs.stats.mstats` Statistical functions for masked arrays      |
+---+---+-------------------------------------------------------------------+
|   |   | `scirs.stats.qmc` Quasi-Monte Carlo submodule                     |
+---+---+-------------------------------------------------------------------+
|   |   | `scirs.stats.sampling` Random Number Generators                   |
+---+---+-------------------------------------------------------------------+


.. _main_namespace:

Main namespace (``scirs``)
=============================

.. automodule:: scirs
    :exclude-members: LowLevelCallable, show_config

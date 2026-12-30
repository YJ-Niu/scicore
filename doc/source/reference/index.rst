.. _scicore-api:

*************
API Reference
*************

.. A `toctree` should always be placed into the file's top-level section.
   Otherwise, Sphinx will become confused with section hierarchies.

.. toctree::
   :caption: API Reference
   :hidden:

   scicore.cluster <cluster>
   scicore.constants <constants>
   scicore.datasets <datasets>
   scicore.differentiate <differentiate>
   scicore.fft <fft>
   scicore.fftpack <fftpack>
   scicore.integrate <integrate>
   scicore.interpolate <interpolate>
   scicore.io <io>
   scicore.linalg <linalg>
   scicore.ndimage <ndimage>
   scicore.optimize <optimize>
   scicore.signal <signal>
   scicore.sparse <sparse>
   scicore.spatial <spatial>
   scicore.special <special>
   scicore.stats <stats>

SciCore's functionality is organized into :ref:`submodules <submodule_list>`, whereas
the :ref:`main namespace <main_namespace>` (``scicore``) only has a few utility functions.
In SciCore, most functions and classes are self-contained and are straightforward to use,
e.g.:

>>> from scicore.constants import speed_of_light
>>> from scicore.signal.windows import hann
...
>>> print(f"{speed_of_light} m/s is quite fast.")
299792458.0 m/s is quite fast.
>>> hann(7, sym=True)  # 7 sample symmetric Hann window
array([0.  , 0.25, 0.75, 1.  , 0.75, 0.25, 0.  ])

The remainder of this page contains the list of :ref:`submodules <submodule_list>`,
followed by the content of the :ref:`main namespace <main_namespace>`. The :ref:`design
conventions for SciCore submodules <design_conventions_modules>` are part of the
:ref:`scicore-development`.


.. _submodule_list:

Submodules
==========
The public submodules have the following structure:

+---+---+-------------------------------------------------------------------+
| :ref:`scicore <main_namespace>` Main namespace                              |
+---+---+-------------------------------------------------------------------+
|   | `scicore.cluster` Clustering algorithms                                 |
+---+---+-------------------------------------------------------------------+
|   |   | `scicore.cluster.hierarchy` Hierarchical clustering                 |
+---+---+-------------------------------------------------------------------+
|   |   | `scicore.cluster.vq` K-means clustering and vector quantization     |
+---+---+-------------------------------------------------------------------+
|   | `scicore.constants` Physical and mathematical constants                 |
+---+---+-------------------------------------------------------------------+
|   | `scicore.datasets` Datasets                                             |
+---+---+-------------------------------------------------------------------+
|   | `scicore.differentiate` Finite Difference Differentiation               |
+---+---+-------------------------------------------------------------------+
|   | `scicore.fft` Discrete Fourier transforms                               |
+---+---+-------------------------------------------------------------------+
|   | `scicore.fftpack` Legacy discrete Fourier transforms                    |
+---+---+-------------------------------------------------------------------+
|   | `scicore.integrate` Integration and ODEs                                |
+---+---+-------------------------------------------------------------------+
|   | `scicore.interpolate` Interpolation                                     |
+---+---+-------------------------------------------------------------------+
|   | `scicore.io` Input and output                                           |
+---+---+-------------------------------------------------------------------+
|   |   | `scicore.io.arff` ARFF files                                        |
+---+---+-------------------------------------------------------------------+
|   |   | `scicore.io.matlab` MATLAB® files                                   |
+---+---+-------------------------------------------------------------------+
|   |   | `scicore.io.wavfile` WAV sound files                                |
+---+---+-------------------------------------------------------------------+
|   | `scicore.linalg` Linear algebra                                         |
+---+---+-------------------------------------------------------------------+
|   |   | `scicore.linalg.blas` Low-level BLAS functions                      |
+---+---+-------------------------------------------------------------------+
|   |   | `scicore.linalg.cython_blas` BLAS Functions for Cython              |
+---+---+-------------------------------------------------------------------+
|   |   | `scicore.linalg.interpolative` Interpolative matrix decomposition   |
+---+---+-------------------------------------------------------------------+
|   |   | `scicore.linalg.lapack` Low-level LAPACK functions                  |
+---+---+-------------------------------------------------------------------+
|   |   | `scicore.linalg.cython_lapack` LAPACK functions for Cython          |
+---+---+-------------------------------------------------------------------+
|   | `scicore.ndimage` Multidimensional image processing                     |
+---+---+-------------------------------------------------------------------+
|   | `scicore.optimize` Optimization and root finding                        |
+---+---+-------------------------------------------------------------------+
|   |   | `scicore.optimize.cython_optimize` Cython optimize root finding API |
+---+---+-------------------------------------------------------------------+
|   |   | `scicore.optimize.elementwise` Elementwise Scalar Optimization      |
+---+---+-------------------------------------------------------------------+
|   | `scicore.signal` Signal processing                                      |
+---+---+-------------------------------------------------------------------+
|   |   | `scicore.signal.windows` Window functions                           |
+---+---+-------------------------------------------------------------------+
|   | `scicore.sparse` Sparse linear algebra                                  |
+---+---+-------------------------------------------------------------------+
|   |   | `scicore.sparse.csgraph` Compressed sparse graph routines           |
+---+---+-------------------------------------------------------------------+
|   |   | `scicore.sparse.linalg` Sparse linear algebra                       |
+---+---+-------------------------------------------------------------------+
|   | `scicore.spatial` Spatial algorithms and data structures                |
+---+---+-------------------------------------------------------------------+
|   |   | `scicore.spatial.distance` Distance computations                    |
+---+---+-------------------------------------------------------------------+
|   |   | `scicore.spatial.transform` Spatial Transformations                 |
+---+---+-------------------------------------------------------------------+
|   | `scicore.special` Special functions                                     |
+---+---+-------------------------------------------------------------------+
|   | `scicore.stats` Statistical functions                                   |
+---+---+-------------------------------------------------------------------+
|   |   | `scicore.stats.contingency` Contingency table functions             |
+---+---+-------------------------------------------------------------------+
|   |   | `scicore.stats.mstats` Statistical functions for masked arrays      |
+---+---+-------------------------------------------------------------------+
|   |   | `scicore.stats.qmc` Quasi-Monte Carlo submodule                     |
+---+---+-------------------------------------------------------------------+
|   |   | `scicore.stats.sampling` Random Number Generators                   |
+---+---+-------------------------------------------------------------------+


.. _main_namespace:

Main namespace (``scicore``)
=============================

.. automodule:: scicore
    :exclude-members: LowLevelCallable, show_config

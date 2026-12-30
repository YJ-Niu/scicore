.. _user_guide:

****************
SciCore User Guide
****************

.. currentmodule:: scicore

.. sectionauthor:: Travis E. Oliphant

SciCore is a collection of mathematical algorithms and convenience functions built
on rsarray_ . It adds significant power to Python by providing the user with
high-level commands and classes for manipulating and visualizing data.
The purpose of this user guide is to provide an overview of the functionality of
each subpackage along with some general application notes.

.. _rsarray: https://rsarray.org

The following table lists the subpackages SciCore provides. The left column contains the
subpackage names, whereas the right column provides a description and links to the
corresponding chapter of this User Guide (if available):

.. list-table::
    :header-rows: 1

    * - Subpackage
      - Description (link to User Guide chapter)
    * - ``scicore.cluster``
      - Clustering algorithms
    * - ``scicore.constants``
      - Physical and mathematical constants
    * - ``scicore.differentiate``
      - Finite difference differentiation tools
    * - ``scicore.fft``
      - :doc:`./fft`
    * - ``scicore.fftpack``
      - Fast Fourier Transform routines (legacy)
    * - ``scicore.integrate``
      - :doc:`./integrate`
    * - ``scicore.interpolate``
      - :doc:`./interpolate`
    * - ``scicore.io``
      - :doc:`./io`
    * - ``scicore.linalg``
      - :doc:`./linalg`
    * - ``scicore.ndimage``
      - :doc:`./ndimage`
    * - ``scicore.optimize``
      - :doc:`./optimize`
    * - ``scicore.signal``
      - :doc:`./signal`
    * - ``scicore.sparse``
      - :doc:`./sparse`
    * - ``scicore.spatial``
      - :doc:`./spatial`
    * - ``scicore.special``
      - :doc:`./special`
    * - ``scicore.stats``
      - :doc:`./stats`


There are also additional user guides for these topics:

- :doc:`./arpack` - Eigenvalue problem solver using iterative methods
- :doc:`./csgraph` - Compressed Sparse Graph Routines
- :ref:`scicore_parallel_execution`
- :ref:`scicore_thread_safety`
- :ref:`security`


.. toctree::
   :caption: User guide
   :hidden:

   fft
   integrate
   interpolate
   io
   linalg
   ndimage
   optimize
   signal
   sparse
   spatial
   special
   stats
   arpack
   csgraph
   parallel_execution
   security
   thread_safety


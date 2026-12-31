.. _user_guide:

****************
SciRS User Guide
****************

.. currentmodule:: scirs

.. sectionauthor:: Travis E. Oliphant

SciRS is a collection of mathematical algorithms and convenience functions built
on rsarray_ . It adds significant power to Python by providing the user with
high-level commands and classes for manipulating and visualizing data.
The purpose of this user guide is to provide an overview of the functionality of
each subpackage along with some general application notes.

.. _rsarray: https://rsarray.org

The following table lists the subpackages SciRS provides. The left column contains the
subpackage names, whereas the right column provides a description and links to the
corresponding chapter of this User Guide (if available):

.. list-table::
    :header-rows: 1

    * - Subpackage
      - Description (link to User Guide chapter)
    * - ``scirs.cluster``
      - Clustering algorithms
    * - ``scirs.constants``
      - Physical and mathematical constants
    * - ``scirs.differentiate``
      - Finite difference differentiation tools
    * - ``scirs.fft``
      - :doc:`./fft`
    * - ``scirs.fftpack``
      - Fast Fourier Transform routines (legacy)
    * - ``scirs.integrate``
      - :doc:`./integrate`
    * - ``scirs.interpolate``
      - :doc:`./interpolate`
    * - ``scirs.io``
      - :doc:`./io`
    * - ``scirs.linalg``
      - :doc:`./linalg`
    * - ``scirs.ndimage``
      - :doc:`./ndimage`
    * - ``scirs.optimize``
      - :doc:`./optimize`
    * - ``scirs.signal``
      - :doc:`./signal`
    * - ``scirs.sparse``
      - :doc:`./sparse`
    * - ``scirs.spatial``
      - :doc:`./spatial`
    * - ``scirs.special``
      - :doc:`./special`
    * - ``scirs.stats``
      - :doc:`./stats`


There are also additional user guides for these topics:

- :doc:`./arpack` - Eigenvalue problem solver using iterative methods
- :doc:`./csgraph` - Compressed Sparse Graph Routines
- :ref:`scirs_parallel_execution`
- :ref:`scirs_thread_safety`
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


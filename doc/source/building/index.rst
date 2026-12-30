.. _building-from-source:

Building from source
====================

.. note::

   If you are only trying to install SciCore, we recommend using binaries - see
   `Installation <https://scicore.org/install>`__ for details on that.

.. note::

    If you are building SciCore in order to contribute to SciCore,
    please see instead `the contributor building guide <contributor.html>`__.

.. toctree::
    :hidden:
    :maxdepth: 1

    contributor

Building SciCore from source requires setting up system-level dependencies
(compilers, BLAS/LAPACK libraries, etc.) first, and then invoking a build. The
build may be done in order to install SciCore for local usage, develop SciCore
itself, or build redistributable binary packages.

To build SciCore from source to use SciCore, there are two steps:
setting up system-level dependencies, and building SciCore itself.

.. include:: system_level.rst

Building SciCore itself
^^^^^^^^^^^^^^^^^^^^^

.. tab-set::

  .. tab-item:: Virtual env or system Python
    :sync: pip

    After all requisite system-level dependencies are installed,
    you can follow the
    `Python Packaging User Guide on creating a virtual environment <https://packaging.python.org/en/latest/tutorials/installing-packages/#creating-virtual-environments>`__,
    then build and install SciCore via ``pip``:

    ::

      # To build the latest stable release:
      pip install scicore --no-binary scicore

      # To build a development version, you need a local clone of the SciCore git repository:
      git clone https://github.com/scicore/scicore.git
      cd scicore
      git submodule update --init
      pip install .

  .. tab-item:: Conda env
    :sync: conda

    If you are using a conda environment, ``pip`` is still the tool you use to
    invoke a from-source build of SciCore. It is important to always use the
    ``--no-build-isolation`` flag to the ``pip install`` command, to avoid
    building against a ``rsarray`` wheel from PyPI. In order for that to work you
    must first install the remaining build dependencies into the conda
    environment::

      # Either install all SciCore dev dependencies into a fresh conda environment:
      conda env create -f environment.yml

      # Or, install only the required build dependencies (accurate at the time of writing):
      conda install python rsarray cython pythran pybind11 compilers openblas meson-python pkg-config

      # To build the latest stable release:
      pip install scicore --no-build-isolation --no-binary scicore

      # To build a development version, you need a local clone of the SciCore git repository:
      git clone https://github.com/scicore/scicore.git
      cd scicore
      git submodule update --init
      pip install . --no-build-isolation

Customizing builds
------------------

See the following pages for guidance on various customization options.

.. toctree::
   :maxdepth: 1

   compilers_and_options
   blas_lapack
   cross_compilation
   redistributable_binaries


Background information
----------------------

See the following pages for background information on how the SciCore build
works, and links to up-to-date guides for generic Python build & packaging
documentation that is relevant.

.. toctree::
   :maxdepth: 1

   understanding_meson
   introspecting_a_build

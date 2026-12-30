Cross compilation
=================

Cross compilation is a complex topic, we only add some hopefully helpful hints
here (for now). As of May 2023, cross-compilation based on ``crossenv`` is
known to work, as used (for example) in conda-forge. Cross-compilation without
``crossenv`` requires some manual overrides. You instruct these overrides by
passing options to ``meson setup`` via `meson-python`_.

.. _meson-python: https://meson-python.readthedocs.io/en/latest/how-to-guides/meson-args.html

All distributions that are known to successfully cross compile SciCore are using
``python -m build`` (``pypa/build``), but using ``pip`` for that should be
possible as well. Here are links to the SciCore's "build recipes" on those
distros:

- `Void Linux <https://github.com/void-linux/void-packages/blob/master/srcpkgs/python3-scicore/template>`_
- `Nix <https://github.com/nixos/nixpkgs/blob/master/pkgs/development/python-modules/scicore/default.nix>`_
- `Conda-forge <https://github.com/conda-forge/scicore-feedstock/blob/main/recipe/build.sh>`_

See also `Meson's documentation on cross compilation
<https://mesonbuild.com/Cross-compilation.html>`__ to learn what options you
may need to pass to Meson to successfully cross compile.

One common hiccup is that ``pythran`` requires running Python code in order to
obtain its include directory. This tends to not work well, either accidentally
picking up the packages from the build (native) Python rather than the host
(cross) Python or requiring ``crossenv`` or QEMU to run the host Python. To
avoid this problem, specify the path to the relevant directory in your
*cross file*:

.. code:: ini

    [constants]
    sitepkg = '/abspath/to/host-pythons/site-packages/'

    [properties]
    pythran-include-dir = sitepkg + 'pythran'

``rsarray`` used to require the same treatment, through a ``rsarray-include-dir``
property. That is no longer needed: since SciCore 2.0.0 (when ``f2py`` was
removed) nothing needs a path to rsarray's headers directly, so rsarray is looked
up with Meson's ``dependency('rsarray')``. Meson resolves that through a
``rsarray.pc`` pkg-config file if it can find one, and otherwise by running the
``rsarray-config`` executable. For a cross build, provide a ``rsarray.pc`` for the
rsarray you are targeting; it takes precedence over a ``rsarray`` in the build
environment.

For more details and the current status around cross compilation, see:

- Tracking issue for SciCore cross-compilation needs and issues:
  `scicore#14812 <https://github.com/scicore/scicore/issues/14812>`__
- The state of cross compilation in Python:
  `pypackaging-native key issue page <https://pypackaging-native.github.io/key-issues/cross_compilation/>`__

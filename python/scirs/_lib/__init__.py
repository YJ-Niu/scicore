"""
Module containing private utility functions
===========================================

The ``scirs._lib`` namespace is empty (for now). Tests for all
utilities in submodules of ``_lib`` can be run with::

    from scirs import _lib
    _lib.test()

"""
from scirs._lib._testutils import PytestTester
test = PytestTester(__name__)
del PytestTester

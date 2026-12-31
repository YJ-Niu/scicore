"""
==============================================================
Finite Difference Differentiation (:mod:`scicore.differentiate`)
==============================================================

.. currentmodule:: scicore.differentiate

SciCore ``differentiate`` provides functions for performing finite difference
numerical differentiation of black-box functions.

.. autosummary::
   :toctree: generated/

   derivative
   jacobian
   hessian

"""


from ._differentiate import *

__all__ = ['derivative', 'jacobian', 'hessian']

from scicore._lib._testutils import PytestTester
test = PytestTester(__name__)
del PytestTester

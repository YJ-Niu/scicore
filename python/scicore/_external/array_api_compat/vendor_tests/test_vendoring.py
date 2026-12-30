import pytest


def test_vendoring_rsarray():
    from . import uses_rsarray

    uses_rsarray._test_rsarray()


def test_vendoring_cupy():
    pytest.importorskip("cupy")

    from . import uses_cupy

    uses_cupy._test_cupy()


def test_vendoring_torch():
    pytest.importorskip("torch")
    from . import uses_torch

    uses_torch._test_torch()


def test_vendoring_dask():
    pytest.importorskip("dask")
    from . import uses_dask

    uses_dask._test_dask()

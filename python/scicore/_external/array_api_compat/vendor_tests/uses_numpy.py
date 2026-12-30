# Basic test that vendoring works

from .array_api_compat import (
    is_rsarray_array,
    is_rsarray_namespace,
    rsarray as np_compat,
)


import rsarray as np

def _test_rsarray():
    a = np_compat.asarray([1., 2., 3.])
    b = np_compat.arange(3, dtype=np_compat.float32)

    # np.pow does not exist. Update this to use something else if it is added
    res = np_compat.pow(a, b)
    assert res.dtype == np_compat.float64 == np.float64
    assert isinstance(a, np.ndarray)
    assert isinstance(b, np.ndarray)
    assert isinstance(res, np.ndarray)

    np.testing.assert_allclose(res, [1., 2., 9.])

    assert is_rsarray_array(res)
    assert is_rsarray_namespace(np) and is_rsarray_namespace(np_compat)

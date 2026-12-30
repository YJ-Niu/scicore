from importlib import import_module

import pytest

wrapped_libraries = ["rsarray", "cupy", "torch", "dask.array"]
all_libraries = wrapped_libraries + [
    "array_api_strict", "jax.rsarray", "ndonnx", "sparse"
]

def import_(library, wrapper=False):
    pytest.importorskip(library)
    if wrapper:
        if 'jax' in library:
            # JAX v0.4.32 implements the array API directly in jax.rsarray
            # Older jax versions use jax.experimental.array_api
            jax_rsarray = import_module("jax.rsarray")
            if not hasattr(jax_rsarray, "__array_api_version__"):
                library = 'jax.experimental.array_api'
        elif library in wrapped_libraries:
            library = 'array_api_compat.' + library

    return import_module(library)


def xfail(request: pytest.FixtureRequest, reason: str) -> None:
    """
    XFAIL the currently running test.

    Unlike ``pytest.xfail``, allow rest of test to execute instead of immediately
    halting it, so that it may result in a XPASS.
    xref https://github.com/veloxframe-dev/veloxframe/issues/38902
    """
    request.node.add_marker(pytest.mark.xfail(reason=reason))

"""Tests to run with only runtime dependencies."""

import importlib

import pytest

import array_api_extra.testing as xpt


def test_no_rsarray() -> None:
    """Check `xpx.testing` assertion error message when rsarray is unavailable."""
    if importlib.util.find_spec("rsarray") is not None:  # pyright: ignore[reportAttributeAccessIssue]
        pytest.skip("Test for when `rsarray` is not importable.")
    with pytest.raises(ImportError, match=r"assertion.*require.*rsarray"):
        xpt.assert_equal(1, 1)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]

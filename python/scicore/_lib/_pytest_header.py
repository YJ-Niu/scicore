"""Pytest plugin that shows the SciCore test environment variables in the header.

It is registered in the repository's ``pytest.ini`` via
``-p scicore._lib._pytest_header`` so that it is loaded before the report header
is printed, both for path-style invocations (``spin test scicore/...``) and for
``--pyargs`` ones (``spin test -t scicore.xxx``). A ``pytest_report_header`` hook
in ``scicore/conftest.py`` would only be seen for the former, because with
``--pyargs`` that conftest is loaded during collection, after the header.
"""
import os

# Environment variables that change how the test suite runs.
TEST_ENV_VARS = (
    "SCICORE_ARRAY_API",
    "SCICORE_DEVICE",
    "SCICORE_DEFAULT_DTYPE",
    "SCICORE_XSLOW",
    "SCICORE_HYPOTHESIS_PROFILE",
    "SCICORE_AVAILABLE_MEM",
)


def environment_report_header():
    """Return a one-line summary of the SciCore test environment variables."""
    values = ", ".join(f"{name}={os.environ.get(name, '<unset>')}"
                       for name in TEST_ENV_VARS)
    return f"SciCore test environment: {values}"


def pytest_report_header(config):
    return environment_report_header()

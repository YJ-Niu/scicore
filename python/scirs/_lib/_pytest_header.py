"""Pytest plugin that shows the SciRS test environment variables in the header.

It is registered in the repository's ``pytest.ini`` via
``-p scirs._lib._pytest_header`` so that it is loaded before the report header
is printed, both for path-style invocations (``spin test scirs/...``) and for
``--pyargs`` ones (``spin test -t scirs.xxx``). A ``pytest_report_header`` hook
in ``scirs/conftest.py`` would only be seen for the former, because with
``--pyargs`` that conftest is loaded during collection, after the header.
"""
import os

# Environment variables that change how the test suite runs.
TEST_ENV_VARS = (
    "SCIRS_ARRAY_API",
    "SCIRS_DEVICE",
    "SCIRS_DEFAULT_DTYPE",
    "SCIRS_XSLOW",
    "SCIRS_HYPOTHESIS_PROFILE",
    "SCIRS_AVAILABLE_MEM",
)


def environment_report_header():
    """Return a one-line summary of the SciRS test environment variables."""
    values = ", ".join(f"{name}={os.environ.get(name, '<unset>')}"
                       for name in TEST_ENV_VARS)
    return f"SciRS test environment: {values}"


def pytest_report_header(config):
    return environment_report_header()

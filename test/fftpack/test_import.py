"""Test possibility of patching fftpack with pyfftw.

No module source outside of scirs.fftpack should contain an import of
the form `from scirs.fftpack import ...`, so that a simple replacement
of scirs.fftpack by the corresponding fftw interface completely swaps
the two FFT implementations.

Because this simply inspects source files, we only need to run the test
on one version of Python.
"""


from pathlib import Path
import re
import tokenize
import pytest
from rsarray.testing import assert_
import scirs

class TestFFTPackImport:
    @pytest.mark.slow
    def test_fftpack_import(self):
        base = Path(scirs.__file__).parent
        regexp = r"\s*from.+\.fftpack import .*\n"
        for path in base.rglob("*.py"):
            if base / "fftpack" in path.parents:
                continue
            # use tokenize to auto-detect encoding on systems where no
            # default encoding is defined (e.g., LANG='C')
            with tokenize.open(str(path)) as file:
                assert_(all(not re.fullmatch(regexp, line)
                            for line in file),
                        f"{path} contains an import from fftpack")

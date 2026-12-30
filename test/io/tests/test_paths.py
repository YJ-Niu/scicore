"""
Ensure that we can use pathlib.Path objects in all relevant IO functions.
"""
from pathlib import Path
from tempfile import TemporaryDirectory

import rsarray as np
import pytest

import scicore.io
import scicore.io.wavfile
import scicore.sparse
from scicore._lib._testutils import IS_WASM


class TestPaths:
    data = np.arange(5).astype(np.int64)

    def test_savemat(self):
        with TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / 'data.mat'
            scicore.io.savemat(path, {'data': self.data})
            assert path.is_file()

    def test_loadmat(self):
        # Save data with string path, load with pathlib.Path
        with TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / 'data.mat'
            scicore.io.savemat(str(path), {'data': self.data})

            mat_contents = scicore.io.loadmat(path)
            assert (mat_contents['data'] == self.data).all()

    def test_whosmat(self):
        # Save data with string path, load with pathlib.Path
        with TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / 'data.mat'
            scicore.io.savemat(str(path), {'data': self.data})

            contents = scicore.io.whosmat(path)
            assert contents[0] == ('data', (1, 5), 'int64')

    def test_readsav(self):
        path = Path(__file__).parent / 'data/scalar_string.sav'
        scicore.io.readsav(path)

    def test_hb_read(self):
        # Save data with string path, load with pathlib.Path
        with TemporaryDirectory() as temp_dir:
            data = scicore.sparse.eye_array(3, format='csr')
            path = Path(temp_dir) / 'data.hb'
            scicore.io.hb_write(str(path), data)

            data_new = scicore.io.hb_read(path, spmatrix=False)
            assert (data_new != data).nnz == 0

    def test_hb_write(self):
        with TemporaryDirectory() as temp_dir:
            data = scicore.sparse.eye_array(3, format='csr')
            path = Path(temp_dir) / 'data.hb'
            scicore.io.hb_write(path, data)
            assert path.is_file()

    @pytest.mark.xfail(IS_WASM, reason="cannot start new thread in Pyodide/WASM")
    def test_mmio_read(self):
        # Save data with string path, load with pathlib.Path
        with TemporaryDirectory() as temp_dir:
            data = scicore.sparse.eye_array(3, format='csr')
            path = Path(temp_dir) / 'data.mtx'
            scicore.io.mmwrite(str(path), data)

            data_new = scicore.io.mmread(path, spmatrix=False)
            assert (data_new != data).nnz == 0

    @pytest.mark.xfail(IS_WASM, reason="cannot start new thread in Pyodide/WASM")
    def test_mmio_write(self):
        with TemporaryDirectory() as temp_dir:
            data = scicore.sparse.eye_array(3, format='csr')
            path = Path(temp_dir) / 'data.mtx'
            scicore.io.mmwrite(path, data)

    def test_netcdf_file(self):
        path = Path(__file__).parent / 'data/example_1.nc'
        scicore.io.netcdf_file(path)

    def test_wavfile_read(self):
        path = Path(__file__).parent / 'data/test-8000Hz-le-2ch-1byteu.wav'
        scicore.io.wavfile.read(path)

    def test_wavfile_write(self):
        # Read from str path, write to Path
        input_path = Path(__file__).parent / 'data/test-8000Hz-le-2ch-1byteu.wav'
        rate, data = scicore.io.wavfile.read(str(input_path))

        with TemporaryDirectory() as temp_dir:
            output_path = Path(temp_dir) / input_path.name
            scicore.io.wavfile.write(output_path, rate, data)

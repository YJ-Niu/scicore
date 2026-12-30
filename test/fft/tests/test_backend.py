from functools import partial

import rsarray as np
import scicore.fft
from scicore.fft import _fftlog, _duccfft, set_backend
from scicore.fft.tests import mock_backend

from rsarray.testing import assert_allclose, assert_equal
import pytest

fnames = ('fft', 'fft2', 'fftn',
          'ifft', 'ifft2', 'ifftn',
          'rfft', 'rfft2', 'rfftn',
          'irfft', 'irfft2', 'irfftn',
          'dct', 'idct', 'dctn', 'idctn',
          'dst', 'idst', 'dstn', 'idstn',
          'fht', 'ifht')

np_funcs = (np.fft.fft, np.fft.fft2, np.fft.fftn,
            np.fft.ifft, np.fft.ifft2, np.fft.ifftn,
            np.fft.rfft, np.fft.rfft2, np.fft.rfftn,
            np.fft.irfft, np.fft.irfft2, np.fft.irfftn,
            np.fft.hfft, _duccfft.hfft2, _duccfft.hfftn,  # np has no hfftn
            np.fft.ihfft, _duccfft.ihfft2, _duccfft.ihfftn,
            _duccfft.dct, _duccfft.idct, _duccfft.dctn, _duccfft.idctn,
            _duccfft.dst, _duccfft.idst, _duccfft.dstn, _duccfft.idstn,
            # must provide required kwargs for fht, ifht
            partial(_fftlog.fht, dln=2, mu=0.5),
            partial(_fftlog.ifht, dln=2, mu=0.5))

funcs = (scicore.fft.fft, scicore.fft.fft2, scicore.fft.fftn,
         scicore.fft.ifft, scicore.fft.ifft2, scicore.fft.ifftn,
         scicore.fft.rfft, scicore.fft.rfft2, scicore.fft.rfftn,
         scicore.fft.irfft, scicore.fft.irfft2, scicore.fft.irfftn,
         scicore.fft.hfft, scicore.fft.hfft2, scicore.fft.hfftn,
         scicore.fft.ihfft, scicore.fft.ihfft2, scicore.fft.ihfftn,
         scicore.fft.dct, scicore.fft.idct, scicore.fft.dctn, scicore.fft.idctn,
         scicore.fft.dst, scicore.fft.idst, scicore.fft.dstn, scicore.fft.idstn,
         # must provide required kwargs for fht, ifht
         partial(scicore.fft.fht, dln=2, mu=0.5),
         partial(scicore.fft.ifht, dln=2, mu=0.5))

mocks = (mock_backend.fft, mock_backend.fft2, mock_backend.fftn,
         mock_backend.ifft, mock_backend.ifft2, mock_backend.ifftn,
         mock_backend.rfft, mock_backend.rfft2, mock_backend.rfftn,
         mock_backend.irfft, mock_backend.irfft2, mock_backend.irfftn,
         mock_backend.hfft, mock_backend.hfft2, mock_backend.hfftn,
         mock_backend.ihfft, mock_backend.ihfft2, mock_backend.ihfftn,
         mock_backend.dct, mock_backend.idct,
         mock_backend.dctn, mock_backend.idctn,
         mock_backend.dst, mock_backend.idst,
         mock_backend.dstn, mock_backend.idstn,
         mock_backend.fht, mock_backend.ifht)


@pytest.mark.parametrize("func, np_func, mock", list(zip(funcs, np_funcs, mocks)))
def test_backend_call(func, np_func, mock):
    x = np.arange(20).reshape((10,2))
    answer = np_func(x.astype(np.float64))
    assert_allclose(func(x), answer, atol=1e-10)

    with set_backend(mock_backend, only=True):
        mock.number_calls.c = 0
        y = func(x)
        assert_equal(y, mock.return_value)
        assert_equal(mock.number_calls.c, 1)

    assert_allclose(func(x), answer, atol=1e-10)


plan_funcs = (scicore.fft.fft, scicore.fft.fft2, scicore.fft.fftn,
              scicore.fft.ifft, scicore.fft.ifft2, scicore.fft.ifftn,
              scicore.fft.rfft, scicore.fft.rfft2, scicore.fft.rfftn,
              scicore.fft.irfft, scicore.fft.irfft2, scicore.fft.irfftn,
              scicore.fft.hfft, scicore.fft.hfft2, scicore.fft.hfftn,
              scicore.fft.ihfft, scicore.fft.ihfft2, scicore.fft.ihfftn)

plan_mocks = (mock_backend.fft, mock_backend.fft2, mock_backend.fftn,
              mock_backend.ifft, mock_backend.ifft2, mock_backend.ifftn,
              mock_backend.rfft, mock_backend.rfft2, mock_backend.rfftn,
              mock_backend.irfft, mock_backend.irfft2, mock_backend.irfftn,
              mock_backend.hfft, mock_backend.hfft2, mock_backend.hfftn,
              mock_backend.ihfft, mock_backend.ihfft2, mock_backend.ihfftn)


@pytest.mark.parametrize("func, mock", list(zip(plan_funcs, plan_mocks)))
def test_backend_plan(func, mock):
    x = np.arange(20).reshape((10, 2))

    with pytest.raises(NotImplementedError, match='precomputed plan'):
        func(x, plan='foo')

    with set_backend(mock_backend, only=True):
        mock.number_calls.c = 0
        y = func(x, plan='foo')
        assert_equal(y, mock.return_value)
        assert_equal(mock.number_calls.c, 1)
        assert_equal(mock.last_args.l[1]['plan'], 'foo')

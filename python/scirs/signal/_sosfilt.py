"""Python adapter for the Rust second-order-sections filtering kernel."""

import rsarray as np

from scicore._scicore_rs import signal as _rust_signal
_sosfilt_complex = _rust_signal._sosfilt_complex
_sosfilt_float = _rust_signal._sosfilt_float

__all__ = ['_sosfilt']


def _sosfilt(sos, x, zi):
    if x.dtype.kind == 'c':
        x_real, x_imag, zi_real, zi_imag = _sosfilt_complex(
            np.reshape(sos, (-1,)).tolist(),
            np.reshape(x, (-1,)).tolist(),
            np.reshape(zi, (-1,)).tolist(),
            sos.shape[0],
            x.shape[0],
            x.shape[1],
        )
        x_result = (
            np.asarray(x_real).reshape(x.shape)
            + 1j * np.asarray(x_imag).reshape(x.shape)
        )
        zi_result = (
            np.asarray(zi_real).reshape(zi.shape)
            + 1j * np.asarray(zi_imag).reshape(zi.shape)
        )
    else:
        # rsarray 的元素可能与 dtype 元数据不一致（object/complex 值泄漏进
        # float64 元数据的数组，如 butter/zpk2sos 的输出），因此统一在
        # Python 侧把平铺值规整为实数 float（float/int 的 .real 即自身）。
        # 平铺 tolist + 显式形状：rsarray 在 <3.12 上没有缓冲协议
        # （CPython 纯 Python 类自 3.12 才支持 __buffer__），Rust 侧
        # 改用与 _sosfilt_complex 相同的平铺列表 + 形状参数设计。
        sos_flat = [complex(v).real for v in np.reshape(sos, (-1,)).tolist()]
        x_flat = [complex(v).real for v in np.reshape(x, (-1,)).tolist()]
        zi_flat = [complex(v).real for v in np.reshape(zi, (-1,)).tolist()]
        x_result, zi_result = _sosfilt_float(
            sos_flat,
            x_flat,
            zi_flat,
            sos.shape[0],
            x.shape[0],
            x.shape[1],
        )
    x[...] = np.asarray(x_result, dtype=x.dtype).reshape(x.shape)
    zi[...] = np.asarray(zi_result, dtype=zi.dtype).reshape(zi.shape)

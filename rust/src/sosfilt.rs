//! Rust port of `scicore/signal/_sosfilt.pyx`.
//!
//! Second-order sections (SOS) filter. The Python adapter writes the returned
//! arrays back to `x` and `zi`.
//!
//! For each signal `i` and sample `n`:
//!   x_cur = x[i, n]
//!   for each section `s`:
//!     x_new = sos[s, 0] * x_cur + zi[s, 0]
//!     zi[s, 0] = sos[s, 1] * x_cur - sos[s, 4] * x_new + zi[s, 1]
//!     zi[s, 1] = sos[s, 2] * x_cur - sos[s, 5] * x_new
//!     x_cur = x_new
//!   x[i, n] = x_cur

use pyo3::buffer::PyBuffer;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyList;

// ---------------------------------------------------------------------------
// helpers
// ---------------------------------------------------------------------------

/// Extract a flat C-order `Vec<f64>` from an rsarray array (or nested list).
/// rsarray 数组在 <3.12 上没有缓冲协议（CPython 纯 Python 类自 3.12 起
/// 才支持 __buffer__），因此统一走 tolist → 嵌套列表平铺，全版本可用。
fn extract_f64_flat(obj: &Bound<'_, PyAny>) -> PyResult<Vec<f64>> {
    if let Ok(buf) = PyBuffer::<f64>::get(obj) {
        let n = buf.item_count();
        return Ok(unsafe { std::slice::from_raw_parts(buf.buf_ptr() as *const f64, n) }.to_vec());
    }
    if obj.hasattr("tolist")? {
        let lst = obj.call_method0("tolist")?;
        let mut out = Vec::new();
        flatten_f64_into(&lst, &mut out)?;
        return Ok(out);
    }
    let mut out = Vec::new();
    flatten_f64_into(obj, &mut out)?;
    Ok(out)
}

fn flatten_f64_into(v: &Bound<'_, PyAny>, out: &mut Vec<f64>) -> PyResult<()> {
    if let Ok(list) = v.cast::<PyList>() {
        for item in list.iter() {
            flatten_f64_into(&item, out)?;
        }
    } else {
        out.push(v.extract::<f64>()?);
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// _sosfilt_float (f64)
// ---------------------------------------------------------------------------

/// Second-order sections filter for float64.
///
/// Inputs are flat C-order lists plus explicit dimensions (与 _sosfilt_complex
/// 相同的设计，避免依赖缓冲协议——rsarray 在 <3.12 上无法导出缓冲区):
/// `sos_flat` has `n_sections * 6` elements, `x_flat` has
/// `n_signals * n_samples`, `zi_flat` has `n_signals * n_sections * 2`.
#[pyfunction]
fn _sosfilt_float<'py>(
    sos_flat: &Bound<'py, PyAny>,
    x_flat: &Bound<'py, PyAny>,
    zi_flat: &Bound<'py, PyAny>,
    n_sections: usize,
    n_signals: usize,
    n_samples: usize,
) -> PyResult<(Vec<f64>, Vec<f64>)> {
    let sos_data = extract_f64_flat(sos_flat)?;
    let mut x_data = extract_f64_flat(x_flat)?;
    let mut zi_data = extract_f64_flat(zi_flat)?;

    if n_sections == 0 || sos_data.len() != n_sections * 6 {
        return Err(PyValueError::new_err("sos must have shape (n_sections, 6)"));
    }
    if x_data.len() != n_signals * n_samples {
        return Err(PyValueError::new_err(
            "x shape does not match n_signals and n_samples",
        ));
    }
    if zi_data.len() != n_signals * n_sections * 2 {
        return Err(PyValueError::new_err(
            "zi must have shape (n_signals, n_sections, 2)",
        ));
    }

    for i in 0..n_signals {
        for n in 0..n_samples {
            let mut x_cur = x_data[i * n_samples + n];

            for s in 0..n_sections {
                let sos_base = s * 6;
                let zi_base = i * n_sections * 2 + s * 2;
                let x_new = sos_data[sos_base] * x_cur + zi_data[zi_base];

                zi_data[zi_base] = sos_data[sos_base + 1] * x_cur - sos_data[sos_base + 4] * x_new
                    + zi_data[zi_base + 1];
                zi_data[zi_base + 1] =
                    sos_data[sos_base + 2] * x_cur - sos_data[sos_base + 5] * x_new;

                x_cur = x_new;
            }

            x_data[i * n_samples + n] = x_cur;
        }
    }

    Ok((x_data, zi_data))
}

#[derive(Clone, Copy)]
struct ComplexValue {
    re: f64,
    im: f64,
}

type ComplexFilterOutput = (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>);

fn extract_complex_values(obj: &Bound<'_, PyAny>) -> PyResult<Vec<ComplexValue>> {
    let values = obj.cast::<PyList>()?;
    values
        .iter()
        .map(|value| {
            Ok(ComplexValue {
                re: value.getattr("real")?.extract()?,
                im: value.getattr("imag")?.extract()?,
            })
        })
        .collect()
}

fn multiply(a: ComplexValue, b: ComplexValue) -> ComplexValue {
    ComplexValue {
        re: a.re * b.re - a.im * b.im,
        im: a.re * b.im + a.im * b.re,
    }
}

fn add(a: ComplexValue, b: ComplexValue) -> ComplexValue {
    ComplexValue {
        re: a.re + b.re,
        im: a.im + b.im,
    }
}

fn subtract(a: ComplexValue, b: ComplexValue) -> ComplexValue {
    ComplexValue {
        re: a.re - b.re,
        im: a.im - b.im,
    }
}

#[pyfunction]
fn _sosfilt_complex<'py>(
    sos: &Bound<'py, PyAny>,
    x: &Bound<'py, PyAny>,
    zi: &Bound<'py, PyAny>,
    n_sections: usize,
    n_signals: usize,
    n_samples: usize,
) -> PyResult<ComplexFilterOutput> {
    let sos_data = extract_complex_values(sos)?;
    let mut x_data = extract_complex_values(x)?;
    let mut zi_data = extract_complex_values(zi)?;

    if sos_data.len() != n_sections * 6 {
        return Err(PyValueError::new_err("sos must have shape (n_sections, 6)"));
    }
    if x_data.len() != n_signals * n_samples {
        return Err(PyValueError::new_err(
            "x shape does not match n_signals and n_samples",
        ));
    }
    if zi_data.len() != n_signals * n_sections * 2 {
        return Err(PyValueError::new_err(
            "zi must have shape (n_signals, n_sections, 2)",
        ));
    }

    for signal in 0..n_signals {
        for sample in 0..n_samples {
            let mut x_cur = x_data[signal * n_samples + sample];
            for section in 0..n_sections {
                let sos_base = section * 6;
                let zi_base = signal * n_sections * 2 + section * 2;
                let x_new = add(multiply(sos_data[sos_base], x_cur), zi_data[zi_base]);
                zi_data[zi_base] = add(
                    subtract(
                        multiply(sos_data[sos_base + 1], x_cur),
                        multiply(sos_data[sos_base + 4], x_new),
                    ),
                    zi_data[zi_base + 1],
                );
                zi_data[zi_base + 1] = subtract(
                    multiply(sos_data[sos_base + 2], x_cur),
                    multiply(sos_data[sos_base + 5], x_new),
                );
                x_cur = x_new;
            }
            x_data[signal * n_samples + sample] = x_cur;
        }
    }

    let x_real = x_data.iter().map(|value| value.re).collect();
    let x_imag = x_data.iter().map(|value| value.im).collect();
    let zi_real = zi_data.iter().map(|value| value.re).collect();
    let zi_imag = zi_data.iter().map(|value| value.im).collect();
    Ok((x_real, x_imag, zi_real, zi_imag))
}

// ---------------------------------------------------------------------------
// module
// ---------------------------------------------------------------------------

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(_sosfilt_float, m)?)?;
    m.add_function(wrap_pyfunction!(_sosfilt_complex, m)?)?;
    Ok(())
}

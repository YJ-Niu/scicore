use std::ops::{Add, Div, Mul, Sub};

use pyo3::buffer::PyBuffer;
use pyo3::prelude::*;
use pyo3::wrap_pyfunction;

// Borrow a C-contiguous f64 buffer as a slice, zero-copy.
fn as_f64_slice(view: &PyBuffer<f64>) -> PyResult<&[f64]> {
    if !view.is_c_contiguous() {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "expected a C-contiguous buffer",
        ));
    }
    let n = view.item_count();
    // SAFETY: `PyBuffer<f64>` validated the format/itemsize, the view lives
    // at least as long as this call, and the slice is never written through.
    Ok(unsafe { std::slice::from_raw_parts(view.buf_ptr() as *const f64, n) })
}

// --- Elementwise unary functions ---

macro_rules! unary_math {
    ($name:ident, $func:path) => {
        #[pyfunction]
        fn $name(x: PyBuffer<f64>) -> Vec<f64> {
            let xs = as_f64_slice(&x).expect("buffer must be C-contiguous");
            xs.iter().map(|&v| $func(v)).collect()
        }
    };
}

unary_math!(rs_sin, f64::sin);
unary_math!(rs_cos, f64::cos);
unary_math!(rs_tan, f64::tan);
unary_math!(rs_exp, f64::exp);
unary_math!(rs_log, f64::ln);
unary_math!(rs_log10, f64::log10);
unary_math!(rs_exp2, f64::exp2);
unary_math!(rs_expm1, f64::exp_m1);
unary_math!(rs_log1p, f64::ln_1p);
unary_math!(rs_cbrt, f64::cbrt);
unary_math!(rs_sqrt, f64::sqrt);
unary_math!(rs_abs, f64::abs);

// erf uses Abramowitz & Stegun 7.1.26 approximation (~1.5e-7 accuracy)
#[pyfunction]
fn rs_erf(x: PyBuffer<f64>) -> Vec<f64> {
    let xs = as_f64_slice(&x).expect("buffer must be C-contiguous");
    xs.iter().map(|&v| erf_single(v)).collect()
}

#[pyfunction]
fn rs_erfc(x: PyBuffer<f64>) -> Vec<f64> {
    let xs = as_f64_slice(&x).expect("buffer must be C-contiguous");
    xs.iter().map(|&v| 1.0 - erf_single(v)).collect()
}

fn erf_single(v: f64) -> f64 {
    let sign = if v < 0.0 { -1.0 } else { 1.0 };
    let x = v.abs();
    let t = 1.0 / (1.0 + 0.3275911 * x);
    let a1 = 0.254829592;
    let a2 = -0.284496736;
    let a3 = 1.421413741;
    let a4 = -1.453152027;
    let a5 = 1.061405429;
    let poly = ((((a5 * t + a4) * t + a3) * t + a2) * t + a1) * t;
    sign * (1.0 - poly * (-x * x).exp())
}

// --- Elementwise binary functions ---

macro_rules! binary_math {
    ($name:ident, $func:path) => {
        #[pyfunction]
        fn $name(x: PyBuffer<f64>, y: PyBuffer<f64>) -> Vec<f64> {
            let xs = as_f64_slice(&x).expect("buffer must be C-contiguous");
            let ys = as_f64_slice(&y).expect("buffer must be C-contiguous");
            assert_eq!(xs.len(), ys.len());
            xs.iter()
                .zip(ys.iter())
                .map(|(&a, &b)| $func(a, b))
                .collect()
        }
    };
}

binary_math!(rs_add, f64::add);
binary_math!(rs_sub, f64::sub);
binary_math!(rs_mul, f64::mul);
binary_math!(rs_div, f64::div);
binary_math!(rs_pow, f64::powf); // --- Register the module ---

pub fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    // Unary functions
    module.add_function(wrap_pyfunction!(rs_sin, module)?)?;
    module.add_function(wrap_pyfunction!(rs_cos, module)?)?;
    module.add_function(wrap_pyfunction!(rs_tan, module)?)?;
    module.add_function(wrap_pyfunction!(rs_exp, module)?)?;
    module.add_function(wrap_pyfunction!(rs_log, module)?)?;
    module.add_function(wrap_pyfunction!(rs_log10, module)?)?;
    module.add_function(wrap_pyfunction!(rs_exp2, module)?)?;
    module.add_function(wrap_pyfunction!(rs_expm1, module)?)?;
    module.add_function(wrap_pyfunction!(rs_log1p, module)?)?;
    module.add_function(wrap_pyfunction!(rs_cbrt, module)?)?;
    module.add_function(wrap_pyfunction!(rs_sqrt, module)?)?;
    module.add_function(wrap_pyfunction!(rs_abs, module)?)?;
    module.add_function(wrap_pyfunction!(rs_erf, module)?)?;
    module.add_function(wrap_pyfunction!(rs_erfc, module)?)?;

    // Binary functions
    module.add_function(wrap_pyfunction!(rs_add, module)?)?;
    module.add_function(wrap_pyfunction!(rs_sub, module)?)?;
    module.add_function(wrap_pyfunction!(rs_mul, module)?)?;
    module.add_function(wrap_pyfunction!(rs_div, module)?)?;
    module.add_function(wrap_pyfunction!(rs_pow, module)?)?;

    Ok(())
}

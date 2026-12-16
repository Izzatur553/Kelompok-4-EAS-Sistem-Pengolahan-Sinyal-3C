use pyo3::prelude::*;
use std::f64::consts::PI;

/// Filter IIR Exponential Moving Average (EMA) orde-1:
/// e[k] = (1 - alpha) * e[k-1] + alpha * diff_signal[k]
#[pyfunction]
fn ema_iir_filter(diff_signal: Vec<f64>, alpha: f64) -> PyResult<Vec<f64>> {
    let mut out = Vec::with_capacity(diff_signal.len());
    let mut prev = 0.0_f64;
    let one_minus_alpha = 1.0 - alpha;
    for &x in &diff_signal {
        let y = one_minus_alpha * prev + alpha * x;
        out.push(y);
        prev = y;
    }
    Ok(out)
}

/// Menghitung konstanta waktu tau (detik) dan frekuensi potong fc (Hz) filter IIR EMA.
#[pyfunction]
fn ema_parameters(alpha: f64, fs: f64) -> PyResult<(f64, f64, f64)> {
    let ts = 1.0 / fs;
    let tau_samples = -1.0 / (1.0 - alpha).ln();
    let tau_sec = tau_samples * ts;
    let cos_arg = (1.0 - (alpha * alpha) / (2.0 * (1.0 - alpha))).clamp(-1.0, 1.0);
    let fc = (fs / (2.0 * PI)) * cos_arg.acos();
    Ok((tau_samples, tau_sec, fc))
}

/// Respons tangga orde-1 asimetris untuk simulasi dinamika sensor MOX.
#[pyfunction]
fn step_response_first_order(t: Vec<f64>, t_step: f64, tau_up: f64, gain: f64) -> PyResult<Vec<f64>> {
    let mut out = Vec::with_capacity(t.len());
    for &ti in &t {
        if ti < t_step {
            out.push(0.0);
        } else {
            let val = gain * (1.0 - (-(ti - t_step) / tau_up).exp());
            out.push(val);
        }
    }
    Ok(out)
}

/// Rasio magnitudo teoretis orde-1 pada frekuensi modulasi fb:
/// |H(j * 2 * pi * fb)| / K = 1 / sqrt(1 + (2 * pi * fb * tau)^2)
#[pyfunction]
fn pinn_freq_gain_theory(fb: f64, taus: Vec<f64>) -> PyResult<Vec<f64>> {
    let omega = 2.0 * PI * fb;
    let ratios = taus
        .into_iter()
        .map(|tau| 1.0 / (1.0 + (omega * tau).powi(2)).sqrt())
        .collect();
    Ok(ratios)
}

/// Menghitung rRMSE dan RMSE_ln_c untuk evaluasi regresi konsentrasi gas.
#[pyfunction]
fn compute_concentration_metrics(y_true: Vec<f64>, y_pred: Vec<f64>) -> PyResult<(f64, f64)> {
    let n = y_true.len().min(y_pred.len());
    if n == 0 {
        return Ok((0.0, 0.0));
    }
    let mut sum_rel_sq = 0.0;
    let mut sum_ln_sq = 0.0;
    for i in 0..n {
        let yt = y_true[i].max(1e-9);
        let yp = y_pred[i].max(1e-9);
        let rel = (yp - yt) / yt;
        let ln_err = yp.ln() - yt.ln();
        sum_rel_sq += rel * rel;
        sum_ln_sq += ln_err * ln_err;
    }
    let nf = n as f64;
    Ok(((sum_rel_sq / nf).sqrt(), (sum_ln_sq / nf).sqrt()))
}

#[pymodule]
fn enose_rust_core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(ema_iir_filter, m)?)?;
    m.add_function(wrap_pyfunction!(ema_parameters, m)?)?;
    m.add_function(wrap_pyfunction!(step_response_first_order, m)?)?;
    m.add_function(wrap_pyfunction!(pinn_freq_gain_theory, m)?)?;
    m.add_function(wrap_pyfunction!(compute_concentration_metrics, m)?)?;
    Ok(())
}

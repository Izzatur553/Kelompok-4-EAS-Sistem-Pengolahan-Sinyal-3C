"""Wrapper backend DSP: otomatis memakai modul Rust (PyO3) jika sudah dikompilasi,
atau fallback ke Python murni agar dashboard berjalan tanpa dependensi eksternal."""

import math

try:
    import enose_rust_core as _rust
    USING_RUST = True
except ImportError:
    _rust = None
    USING_RUST = False


def backend_status() -> str:
    if USING_RUST:
        return "Rust Core (enose_rust_core / PyO3)"
    return "Python Pure Fallback (jalankan maturin develop --release di rust_core/ untuk mode Rust)"


def ema_iir_filter(diff_signal: list[float], alpha: float) -> list[float]:
    if USING_RUST:
        return _rust.ema_iir_filter(list(diff_signal), float(alpha))
    out = []
    prev = 0.0
    one_minus_alpha = 1.0 - alpha
    for x in diff_signal:
        y = one_minus_alpha * prev + alpha * x
        out.append(y)
        prev = y
    return out


def ema_parameters(alpha: float, fs: float = 100.0) -> tuple[float, float, float]:
    if USING_RUST:
        return _rust.ema_parameters(float(alpha), float(fs))
    ts = 1.0 / fs
    tau_samples = -1.0 / math.log(1.0 - alpha)
    tau_sec = tau_samples * ts
    cos_arg = max(-1.0, min(1.0, 1.0 - (alpha * alpha) / (2.0 * (1.0 - alpha))))
    fc = (fs / (2.0 * math.pi)) * math.acos(cos_arg)
    return (tau_samples, tau_sec, fc)


def step_response_first_order(t: list[float], t_step: float, tau_up: float, gain: float = 1.0) -> list[float]:
    if USING_RUST:
        return _rust.step_response_first_order(list(t), float(t_step), float(tau_up), float(gain))
    return [0.0 if ti < t_step else gain * (1.0 - math.exp(-(ti - t_step) / tau_up)) for ti in t]


def pinn_freq_gain_theory(fb: float, taus: list[float]) -> list[float]:
    if USING_RUST:
        return _rust.pinn_freq_gain_theory(float(fb), [float(x) for x in taus])
    omega = 2.0 * math.pi * fb
    return [1.0 / math.sqrt(1.0 + (omega * tau) ** 2) for tau in taus]


def compute_concentration_metrics(y_true: list[float], y_pred: list[float]) -> tuple[float, float]:
    if USING_RUST:
        return _rust.compute_concentration_metrics(list(y_true), list(y_pred))
    n = min(len(y_true), len(y_pred))
    if n == 0:
        return 0.0, 0.0
    sum_rel_sq = 0.0
    sum_ln_sq = 0.0
    for i in range(n):
        yt = max(float(y_true[i]), 1e-9)
        yp = max(float(y_pred[i]), 1e-9)
        rel = (yp - yt) / yt
        ln_err = math.log(yp) - math.log(yt)
        sum_rel_sq += rel * rel
        sum_ln_sq += ln_err * ln_err
    return math.sqrt(sum_rel_sq / n), math.sqrt(sum_ln_sq / n)

"""Engine visualisasi Gnuplot untuk Dashboard EAS SPS (Kelompok 4).
Menghasilkan grafik PNG resolusi tinggi langsung melalui subprocess gnuplot."""

import os
import subprocess
import tempfile
from pathlib import Path
import numpy as np

from data_store import (
    UCI322_P1_CO,
    UCI322_P1_CH4,
    UCI322_P2_GRID,
    UCI308_SENSORS,
    UCI308_TAU,
    UCI308_CV,
    UCI308_FB,
    UCI308_FREQ_MEASURED_ETH1,
    UCI270_RESULTS,
)
from dsp_backend import ema_iir_filter, step_response_first_order, pinn_freq_gain_theory

ASSETS_DIR = Path(__file__).parent / "assets"
ASSETS_DIR.mkdir(parents=True, exist_ok=True)


def _run_gnuplot(script: str) -> None:
    proc = subprocess.run(
        ["gnuplot"],
        input=script,
        text=True,
        capture_output=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"Gnuplot error:\n{proc.stderr}\nScript:\n{script}")


def plot_uci322_p1_r2(dataset_key: str = "CO") -> str:
    """Plot R2 latih vs R2 uji per sensor untuk UCI 322 P1."""
    out_path = str(ASSETS_DIR / f"uci322_p1_r2_{dataset_key}.png")
    data = UCI322_P1_CO if dataset_key == "CO" else UCI322_P1_CH4

    with tempfile.NamedTemporaryFile("w", suffix=".dat", delete=False) as tf:
        for ch, r_tr, r_te in zip(data["CH"], data["r2_train"], data["r2_test"]):
            # Klip visual bawah -1.5 agar sensor lain tetap terbaca jelas
            r_te_vis = max(r_te, -1.5)
            tf.write(f"CH{ch}\t{r_tr:.4f}\t{r_te_vis:.4f}\n")
        dat_path = tf.name

    try:
        script = f"""
set terminal pngcairo size 1100,480 enhanced font 'Sans,11'
set output '{out_path}'
set datafile separator "\t"
set title 'UCI 322 P1 ({dataset_key}): Perbandingan R^2 Latih vs R^2 Uji per Sensor' font 'Sans Bold,13'
set xlabel 'Kanal Sensor'
set ylabel 'Koefisien Determinasi (R^2)'
set yrange [-1.6:1.1]
set grid ytics lt 0 lw 1 lc rgb '#cccccc'
set style data histograms
set style histogram cluster gap 1
set style fill solid 0.85 border -1
set boxwidth 0.8
set key top right
set xtics rotate by -30
plot '{dat_path}' using 2:xtic(1) title 'R^2 Latih' lc rgb '#1f77b4', \
     '' using 3 title 'R^2 Uji (klip >= -1,5)' lc rgb '#ff7f0e'
"""
        _run_gnuplot(script)
    finally:
        os.unlink(dat_path)
    return out_path


def plot_uci322_p2_lambda(gas_choice: str = "CO (ppm)") -> str:
    """Plot RMSE uji P2 terhadap lambda untuk 3 fraksi label."""
    safe_name = gas_choice.split()[0].lower()
    out_path = str(ASSETS_DIR / f"uci322_p2_lambda_{safe_name}.png")

    idx_map = {
        "CO (ppm)": (2, 3),
        "C2H4 pada CO (ppm)": (4, 5),
        "CH4 (ppm)": (6, 7),
        "C2H4 pada CH4 (ppm)": (8, 9),
    }
    m_idx, s_idx = idx_map[gas_choice]
    lambdas = [0.0, 0.001, 0.01, 0.1, 1.0]
    x_pos = [0, 1, 2, 3, 4]

    by_frac = {1.0: {}, 0.1: {}, 0.03: {}}
    for row in UCI322_P2_GRID:
        by_frac[row[0]][row[1]] = (row[m_idx], row[s_idx])

    with tempfile.NamedTemporaryFile("w", suffix=".dat", delete=False) as tf:
        for xp, lam in zip(x_pos, lambdas):
            m1, s1 = by_frac[1.0][lam]
            m01, s01 = by_frac[0.1][lam]
            m003, s003 = by_frac[0.03][lam]
            lbl = "0 (Data)" if lam == 0.0 else str(lam)
            tf.write(f"{xp}\t{lbl}\t{m1:.2f}\t{m01:.2f}\t{m003:.2f}\n")
        dat_path = tf.name

    try:
        script = f"""
set terminal pngcairo size 1100,480 enhanced font 'Sans,11'
set output '{out_path}'
set datafile separator "\t"
set title 'UCI 322 P2 ({gas_choice}): Pengaruh Bobot Fisika (lambda) pada 3 Fraksi Label' font 'Sans Bold,13'
set xlabel 'Bobot Regularisasi Fisika (lambda)'
set ylabel 'RMSE Uji (ppm)'
set grid ytics xtics lt 0 lw 1 lc rgb '#cccccc'
set key top right
plot '{dat_path}' using 1:3:xtic(2) with linespoints lw 2.5 pt 7 ps 1.4 lc rgb '#2ca02c' title 'Fraksi Label 1,0 (Penuh)', \
     '' using 1:4 with linespoints lw 2.5 pt 5 ps 1.4 lc rgb '#1f77b4' title 'Fraksi Label 0,1 (10%)', \
     '' using 1:5 with linespoints lw 2.5 pt 9 ps 1.4 lc rgb '#d62728' title 'Fraksi Label 0,03 (3%)'
"""
        _run_gnuplot(script)
    finally:
        os.unlink(dat_path)
    return out_path


def plot_uci308_freq_validation(sample_name: str = "eth-1") -> str:
    """Plot validasi domain frekuensi UCI 308: rasio terukur vs teori orde-1 (via Rust/Python)."""
    out_path = str(ASSETS_DIR / f"uci308_freq_{sample_name}.png")
    taus = UCI308_TAU[sample_name]
    theory = pinn_freq_gain_theory(UCI308_FB, taus)
    measured = UCI308_FREQ_MEASURED_ETH1

    with tempfile.NamedTemporaryFile("w", suffix=".dat", delete=False) as tf:
        for s, meas, th in zip(UCI308_SENSORS, measured, theory):
            tf.write(f"{s}\t{meas:.4f}\t{th:.4f}\n")
        dat_path = tf.name

    try:
        script = f"""
set terminal pngcairo size 1100,480 enhanced font 'Sans,11'
set output '{out_path}'
set datafile separator "\t"
set title 'UCI 308 P3 ({sample_name}): Validasi Domain Frekuensi pada fb = {UCI308_FB:.4f} Hz' font 'Sans Bold,13'
set xlabel 'Kanal Sensor'
set ylabel 'Rasio Amplitudo |Y(fb)| / (K |U(fb)|)'
set yrange [0:0.75]
set grid ytics lt 0 lw 1 lc rgb '#cccccc'
set style data histograms
set style histogram cluster gap 1
set style fill solid 0.85 border -1
set boxwidth 0.8
set key top right
plot '{dat_path}' using 2:xtic(1) title 'Rasio Terukur (DFT HP, eth-1)' lc rgb '#1f77b4', \
     '' using 3 title 'Teori Orde-1: 1/sqrt(1+(2*pi*fb*tau)^2)' lc rgb '#d62728'
"""
        _run_gnuplot(script)
    finally:
        os.unlink(dat_path)
    return out_path


def plot_uci308_tau_stability() -> str:
    """Plot kestabilan konstanta waktu tau_i lintas 3 kelas UCI 308."""
    out_path = str(ASSETS_DIR / "uci308_tau_stability.png")
    with tempfile.NamedTemporaryFile("w", suffix=".dat", delete=False) as tf:
        for i, s in enumerate(UCI308_SENSORS):
            t1 = UCI308_TAU["eth-1"][i]
            t2 = UCI308_TAU["ace-1"][i]
            t3 = UCI308_TAU["ace-0.3-eth-0.1"][i]
            tf.write(f"{s}\t{t1:.2f}\t{t2:.2f}\t{t3:.2f}\n")
        dat_path = tf.name

    try:
        script = f"""
set terminal pngcairo size 1100,480 enhanced font 'Sans,11'
set output '{out_path}'
set datafile separator "\t"
set title 'UCI 308 P3: Kestabilan Konstanta Waktu tau_i Lintas 3 Kelas (Rerata CV = 2,95%)' font 'Sans Bold,13'
set xlabel 'Kanal Sensor'
set ylabel 'Konstanta Waktu tau_i (detik)'
set yrange [0:40]
set grid ytics lt 0 lw 1 lc rgb '#cccccc'
set style data histograms
set style histogram cluster gap 1
set style fill solid 0.85 border -1
set boxwidth 0.85
set key top left
plot '{dat_path}' using 2:xtic(1) title 'eth-1 (Etanol)' lc rgb '#1f77b4', \
     '' using 3 title 'ace-1 (Aseton)' lc rgb '#2ca02c', \
     '' using 4 title 'ace-0.3-eth-0.1 (Campuran)' lc rgb '#9467bd'
"""
        _run_gnuplot(script)
    finally:
        os.unlink(dat_path)
    return out_path


def plot_uci270_ema_sim(alpha: float = 0.001) -> str:
    """Simulasi respons tangga sensor MOX dan keluaran filter IIR EMA (via Rust/Python) + Gnuplot."""
    out_path = str(ASSETS_DIR / f"uci270_ema_{alpha}.png")
    fs = 100.0
    n_pts = 3000  # 30 detik @ 100 Hz
    t = [k / fs for k in range(n_pts)]
    r = step_response_first_order(t, t_step=2.0, tau_up=10.0, gain=1.0)
    dr = [0.0] + [r[k] - r[k - 1] for k in range(1, n_pts)]
    e = ema_iir_filter(dr, alpha)
    e_scaled = [val / alpha for val in e]

    with tempfile.NamedTemporaryFile("w", suffix=".dat", delete=False) as tf:
        for k in range(0, n_pts, 10):  # downsample 10x untuk plot cepat & rapi
            tf.write(f"{t[k]:.2f}\t{r[k]:.4f}\t{e_scaled[k]:.4f}\n")
        dat_path = tf.name

    try:
        script = f"""
set terminal pngcairo size 1100,460 enhanced font 'Sans,11'
set output '{out_path}'
set datafile separator "\t"
set title 'UCI 270 B.1: Simulasi Respons Tangga MOX vs Keluaran IIR EMA Ternormalisasi (alpha = {alpha})' font 'Sans Bold,13'
set xlabel 'Waktu (detik @ 100 Hz)'
set ylabel 'Amplitudo Ternormalisasi'
set yrange [-0.05:1.15]
set grid ytics xtics lt 0 lw 1 lc rgb '#cccccc'
set key bottom right
plot '{dat_path}' using 1:2 with lines lw 2.5 lc rgb '#1f77b4' title 'Respons Tangga Sensor r(t) (tau=10 s)', \
     '' using 1:3 with lines lw 2.5 lc rgb '#d62728' title 'Keluaran Filter EMA e(t)/alpha'
"""
        _run_gnuplot(script)
    finally:
        os.unlink(dat_path)
    return out_path


def plot_uci270_rrmse_comparison() -> str:
    """Plot perbandingan rRMSE dan RMSE_ln_c Data-Saja vs PowerLawDriftPINN pada UCI 270."""
    out_path = str(ASSETS_DIR / "uci270_rrmse_comp.png")
    with tempfile.NamedTemporaryFile("w", suffix=".dat", delete=False) as tf:
        for row in UCI270_RESULTS:
            tf.write(f"{row['Gas']}\t{row['Data_rRMSE']:.3f}\t{row['PINN_rRMSE']:.3f}\t{row['Data_RMSE_lnc']:.3f}\t{row['PINN_RMSE_lnc']:.3f}\n")
        dat_path = tf.name

    try:
        script = f"""
set terminal pngcairo size 1100,480 enhanced font 'Sans,11'
set output '{out_path}'
set datafile separator "\t"
set title 'UCI 270 Bonus: Data-Saja vs PowerLawDriftPINN pada Batch Uji 3-10' font 'Sans Bold,13'
set xlabel 'Jenis Gas'
set ylabel 'Galat Regresi'
set grid ytics lt 0 lw 1 lc rgb '#cccccc'
set style data histograms
set style histogram cluster gap 1
set style fill solid 0.85 border -1
set boxwidth 0.85
set key top right
plot '{dat_path}' using 2:xtic(1) title 'Data-Saja rRMSE' lc rgb '#d62728', \
     '' using 3 title 'PINN rRMSE (-41,8%)' lc rgb '#1f77b4', \
     '' using 4 title 'Data-Saja RMSE ln(c)' lc rgb '#ff9896', \
     '' using 5 title 'PINN RMSE ln(c) (-67,8%)' lc rgb '#aec7e8'
"""
        _run_gnuplot(script)
    finally:
        os.unlink(dat_path)
    return out_path


def pregenerate_all() -> list[str]:
    paths = [
        plot_uci322_p1_r2("CO"),
        plot_uci322_p1_r2("CH4"),
        plot_uci322_p2_lambda("CO (ppm)"),
        plot_uci308_freq_validation("eth-1"),
        plot_uci308_tau_stability(),
        plot_uci270_ema_sim(0.001),
        plot_uci270_rrmse_comparison(),
    ]
    return paths


if __name__ == "__main__":
    generated = pregenerate_all()
    for p in generated:
        print("Generated:", p)

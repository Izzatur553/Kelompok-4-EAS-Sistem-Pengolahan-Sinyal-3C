#!/usr/bin/env python3
"""
Implementasi Mandiri Algoritma Pengolahan Sinyal Digital (Materi 1-3)
untuk EAS Sistem Pengolahan Sinyal - Departemen Teknik Instrumentasi ITS.
SciPy hanya digunakan pada fungsi verifikasi untuk melaporkan selisih galat.
"""

import numpy as np
from scipy import signal as sp_signal


def my_hann_window(n: int) -> np.ndarray:
    """Jendela Hann simetris (periodic=False)."""
    k = np.arange(n, dtype=float)
    return 0.5 * (1.0 - np.cos(2.0 * np.pi * k / (n - 1)))


def my_hamming_window(n: int) -> np.ndarray:
    """Jendela Hamming simetris."""
    k = np.arange(n, dtype=float)
    return 0.54 - 0.46 * np.cos(2.0 * np.pi * k / (n - 1))


def my_dft_spectrum(x: np.ndarray, fs: float, window: str = "hann"):
    """
    Menghitung spektrum magnitudo satu-sisi menggunakan FFT dengan jendela.
    Mengembalikan (freqs, mag).
    """
    n = len(x)
    if window == "hann":
        w = my_hann_window(n)
    elif window == "hamming":
        w = my_hamming_window(n)
    else:
        w = np.ones(n, dtype=float)

    xw = (x - np.mean(x)) * w
    spec = np.fft.rfft(xw)
    freqs = np.fft.rfftfreq(n, d=1.0 / fs)
    coherent_gain = np.sum(w) / n
    mag = (2.0 / (n * coherent_gain)) * np.abs(spec)
    mag[0] *= 0.5
    if n % 2 == 0:
        mag[-1] *= 0.5
    return freqs, mag


def my_welch_psd(x: np.ndarray, fs: float, nperseg: int = 2048, noverlap: int = 1024):
    """Implementasi mandiri estimasi Power Spectral Density metode Welch."""
    step = nperseg - noverlap
    w = my_hann_window(nperseg)
    scale = 1.0 / (fs * np.sum(w ** 2))
    n = len(x)
    segments = []
    for start in range(0, n - nperseg + 1, step):
        seg = x[start : start + nperseg]
        seg = (seg - np.mean(seg)) * w
        ft = np.fft.rfft(seg)
        psd_seg = (np.abs(ft) ** 2) * scale
        psd_seg[1:-1] *= 2.0
        segments.append(psd_seg)

    if not segments:
        raise ValueError("Panjang sinyal lebih pendek daripada nperseg.")
    psd = np.mean(segments, axis=0)
    freqs = np.fft.rfftfreq(nperseg, d=1.0 / fs)
    return freqs, psd


def my_fir_lowpass_window(numtaps: int, cutoff_hz: float, fs: float) -> np.ndarray:
    """
    Merancang filter FIR lolos-rendah menggunakan metode jendela (sinc * Hamming).
    numtaps harus ganjil agar simetris (fasa linear, tunda grup (numtaps-1)/2).
    """
    if numtaps % 2 == 0:
        raise ValueError("numtaps harus ganjil untuk simetri tipe-I.")
    fc_norm = cutoff_hz / fs  # siklus per sampel (0 .. 0.5)
    m = np.arange(numtaps) - (numtaps - 1) / 2.0
    # Ideal sinc: 2 * fc_norm * sinc(2 * fc_norm * m)
    h_ideal = 2.0 * fc_norm * np.sinc(2.0 * fc_norm * m)
    w = my_hamming_window(numtaps)
    h = h_ideal * w
    h /= np.sum(h)  # normalisasi penguatan DC = 1
    return h


def my_fir_freq_response(h: np.ndarray, fs: float, n_freqs: int = 1024):
    """Menghitung respons frekuensi H(f) dari koefisien FIR h."""
    freqs = np.linspace(0.0, fs / 2.0, n_freqs)
    omega = 2.0 * np.pi * freqs / fs
    k = np.arange(len(h))[:, None]
    H = np.sum(h[:, None] * np.exp(-1j * k * omega[None, :]), axis=0)
    mag_db = 20.0 * np.log10(np.maximum(np.abs(H), 1e-12))
    return freqs, mag_db


def my_decimate_fir(x: np.ndarray, factor: int = 5, fs: float = 25.0, numtaps: int = 101):
    """
    Desimasi dengan filter anti-aliasing FIR fasa-nol (konvolusi maju-mundur atau kompensasi tunda)
    diikuti downsampling dengan faktor integer.
    """
    new_nyq = (fs / factor) * 0.5
    cutoff = 0.72 * new_nyq  # 1.8 Hz untuk fs_baru = 5 Hz (Nyquist 2.5 Hz)
    h = my_fir_lowpass_window(numtaps, cutoff_hz=cutoff, fs=fs)
    pad = (numtaps - 1) // 2
    x_pad = np.pad(x, (pad, pad), mode="edge")
    # Konvolusi langsung (valid pada x_pad mengembalikan panjang len(x) tanpa tunda fasa)
    y_filt = np.convolve(x_pad, h, mode="valid")
    return y_filt[::factor], h, cutoff


def my_butterworth_3rd_coeffs(cutoff_hz: float, fs: float, btype: str = "low"):
    """
    Merancang filter IIR Butterworth orde-3 secara analitik melalui:
    1) Prewarping frekuensi bilinear transform
    2) Kutub analog ternormalisasi Butterworth orde-3: s = -1, -0.5 +/- j*sqrt(3)/2
    3) Transformasi LP->LP atau LP->HP + Bilinear Transform s = 2*fs*(1 - z^-1)/(1 + z^-1)
    """
    wa = 2.0 * fs * np.tan(np.pi * cutoff_hz / fs)
    # Kutub analog prototipe orde-3: p_k
    poles_proto = np.array([
        -1.0 + 0.0j,
        -0.5 + 1j * np.sqrt(3.0) / 2.0,
        -0.5 - 1j * np.sqrt(3.0) / 2.0,
    ])

    if btype == "low":
        poles_s = wa * poles_proto
        # Bilinear: z_k = (2*fs + p_k) / (2*fs - p_k), semua zero di z = -1
        poles_z = (2.0 * fs + poles_s) / (2.0 * fs - poles_s)
        zeros_z = np.array([-1.0, -1.0, -1.0])
        a = np.real(np.poly(poles_z))
        b = np.real(np.poly(zeros_z))
        # Normalisasi agar penguatan DC (z=1) = 1
        gain = np.sum(a) / np.sum(b)
        b = b * gain
    elif btype == "high":
        # Transformasi LP->HP: s_hp = wa / s_proto
        poles_s = wa / poles_proto
        poles_z = (2.0 * fs + poles_s) / (2.0 * fs - poles_s)
        zeros_z = np.array([1.0, 1.0, 1.0])
        a = np.real(np.poly(poles_z))
        b = np.real(np.poly(zeros_z))
        # Normalisasi agar penguatan Nyquist (z=-1) = 1
        alt = np.array([1.0, -1.0, 1.0, -1.0])
        gain = np.sum(a * alt) / np.sum(b * alt)
        b = b * gain
    else:
        raise ValueError("btype harus 'low' atau 'high'.")

    return b, a


def my_lfilter_zi(b: np.ndarray, a: np.ndarray) -> np.ndarray:
    """Menghitung kondisi awal tunak zi untuk Direct Form II Transposed (Gustafsson, 1996)."""
    b = np.asarray(b, dtype=float) / a[0]
    a = np.asarray(a, dtype=float) / a[0]
    n = max(len(b), len(a)) - 1
    if n == 0:
        return np.zeros(0, dtype=float)
    b_pad = np.pad(b, (0, n + 1 - len(b)))
    a_pad = np.pad(a, (0, n + 1 - len(a)))
    I_minus_A = np.eye(n) - np.vstack([
        np.hstack([-a_pad[1:n, None], np.eye(n - 1)]),
        np.hstack([-a_pad[n:n+1, None], np.zeros((1, n - 1))])
    ])
    B = b_pad[1:] - a_pad[1:] * b_pad[0]
    return np.linalg.solve(I_minus_A, B)


def my_lfilter(b: np.ndarray, a: np.ndarray, x: np.ndarray, zi: np.ndarray = None) -> np.ndarray:
    """Implementasi Direct Form II Transposed untuk filter IIR kausal (a[0] == 1)."""
    b = np.asarray(b, dtype=float) / a[0]
    a = np.asarray(a, dtype=float) / a[0]
    order = max(len(b), len(a)) - 1
    y = np.zeros_like(x, dtype=float)
    z = np.zeros(order + 1, dtype=float)
    if zi is not None:
        z[:order] = zi

    for n in range(len(x)):
        xn = x[n]
        yn = b[0] * xn + z[0]
        y[n] = yn
        for i in range(1, order + 1):
            bi = b[i] if i < len(b) else 0.0
            ai = a[i] if i < len(a) else 0.0
            z[i - 1] = bi * xn - ai * yn + z[i]
    return y


def my_filtfilt(b: np.ndarray, a: np.ndarray, x: np.ndarray, padlen: int = 30) -> np.ndarray:
    """
    Filter fasa-nol maju-mundur dengan refleksi ganjil (odd padding) di kedua ujung
    untuk menekan transien tepi (Gustafsson, 1996).
    """
    n = len(x)
    padlen = min(padlen, n - 1)
    left_pad = 2.0 * x[0] - x[padlen:0:-1]
    right_pad = 2.0 * x[-1] - x[-2 : -padlen - 2 : -1]
    x_ext = np.concatenate([left_pad, x, right_pad])

    zi = my_lfilter_zi(b, a)
    y_fwd = my_lfilter(b, a, x_ext, zi=zi * x_ext[0])
    y_rev = my_lfilter(b, a, y_fwd[::-1], zi=zi * y_fwd[-1])[::-1]
    return y_rev[padlen : padlen + n]


def verify_against_scipy(x: np.ndarray, fs: float = 25.0) -> dict:
    """Memverifikasi implementasi mandiri terhadap pustaka SciPy."""
    # 1. Verifikasi Butterworth Low-Pass 0.01 Hz + filtfilt
    b_lp, a_lp = my_butterworth_3rd_coeffs(0.01, fs, btype="low")
    y_my_lp = my_filtfilt(b_lp, a_lp, x, padlen=30)
    b_sp_lp, a_sp_lp = sp_signal.butter(3, 0.01 / (0.5 * fs), btype="low")
    y_sp_lp = sp_signal.filtfilt(b_sp_lp, a_sp_lp, x, padlen=30)

    # 2. Verifikasi Butterworth High-Pass 0.07 Hz + filtfilt
    b_hp, a_hp = my_butterworth_3rd_coeffs(0.07, fs, btype="high")
    y_my_hp = my_filtfilt(b_hp, a_hp, x, padlen=30)
    b_sp_hp, a_sp_hp = sp_signal.butter(3, 0.07 / (0.5 * fs), btype="high")
    y_sp_hp = sp_signal.filtfilt(b_sp_hp, a_sp_hp, x, padlen=30)

    # 3. Verifikasi Welch PSD
    f_my, p_my = my_welch_psd(x, fs, nperseg=2048, noverlap=1024)
    f_sp, p_sp = sp_signal.welch(x, fs=fs, window="hann", nperseg=2048, noverlap=1024)

    # 4. Verifikasi FIR Anti-Aliasing & Desimasi 25 -> 5 Hz
    y_my_dec, h_my, fc_dec = my_decimate_fir(x, factor=5, fs=fs, numtaps=65)
    y_sp_dec = sp_signal.decimate(x, 5, ftype="fir", zero_phase=True)

    return {
        "butter_lp_coeff_max_err": float(max(np.max(np.abs(b_lp - b_sp_lp)), np.max(np.abs(a_lp - a_sp_lp)))),
        "butter_lp_filtfilt_mae": float(np.mean(np.abs(y_my_lp - y_sp_lp))),
        "butter_lp_filtfilt_max_err": float(np.max(np.abs(y_my_lp - y_sp_lp))),
        "butter_hp_coeff_max_err": float(max(np.max(np.abs(b_hp - b_sp_hp)), np.max(np.abs(a_hp - a_sp_hp)))),
        "butter_hp_filtfilt_mae": float(np.mean(np.abs(y_my_hp - y_sp_hp))),
        "butter_hp_filtfilt_max_err": float(np.max(np.abs(y_my_hp - y_sp_hp))),
        "welch_psd_rel_err": float(np.max(np.abs(p_my - p_sp)) / (np.max(p_sp) + 1e-12)),
        "decimate_25_to_5_corr": float(np.corrcoef(y_my_dec, y_sp_dec)[0, 1]),
        "decimate_25_to_5_mae": float(np.mean(np.abs(y_my_dec - y_sp_dec))),
    }

#!/usr/bin/env python3
"""
Bagian 1.6 (UCI 308): Prapemrosesan, DFT/PSD, Desimasi Anti-Aliasing 25->5 Hz,
Filter Butterworth Orde-3 Fasa Nol (Mandiri), dan Rekonstruksi Fitur Alf/Ahf.
"""

import os
import json
import numpy as np
import pandas as pd
from scipy.signal import medfilt

from dsp_custom import (
    my_dft_spectrum,
    my_decimate_fir,
    my_fir_freq_response,
    my_butterworth_3rd_coeffs,
    my_filtfilt,
    verify_against_scipy,
)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_PATH = os.path.join(BASE_DIR, "data", "rawdata.csv.gz")
FEAT_PATH = os.path.join(BASE_DIR, "data", "features.csv")
OUT_DATA = os.path.join(BASE_DIR, "data_processed")
OUT_RES = os.path.join(BASE_DIR, "results")
os.makedirs(OUT_DATA, exist_ok=True)
os.makedirs(OUT_RES, exist_ok=True)

FS = 25.0
N_POINTS = 7500


def main():
    raw = pd.read_csv(RAW_PATH, compression="gzip")
    feat = pd.read_csv(FEAT_PATH)
    time_cols = [f"dR_t{i}" for i in range(1, N_POINTS + 1)]
    t = np.arange(N_POINTS) / FS

    # Pilih sampel representatif eth-1 (seperti Gambar 4 pada panduan EAS)
    sub_eth = raw[raw["lab"] == "eth-1"].sort_values("sensor")
    sample_id = int(sub_eth["sample"].iloc[0])
    sub_eth = sub_eth[sub_eth["sample"] == sample_id].sort_values("sensor")
    Y_eth = sub_eth[time_cols].to_numpy(dtype=float)  # (16, 7500)

    # 1. Verifikasi algoritma mandiri pada Sensor 1 (sampel eth-1)
    s1_med = medfilt(Y_eth[0], kernel_size=5)
    verif = verify_against_scipy(s1_med, fs=FS)

    # 2. DFT jendela paparan (40 - 170 s) rata-rata ternormalisasi pada 16 sensor
    i0, i1 = int(40 * FS), int(170 * FS)
    mags = []
    for s in range(16):
        sig_hp_detrend = Y_eth[s, i0:i1]
        freqs, mag = my_dft_spectrum(sig_hp_detrend, fs=FS, window="hann")
        mags.append(mag / (np.max(mag) + 1e-12))
    mean_mag = np.mean(mags, axis=0)
    df_hz = float(freqs[1] - freqs[0])

    # Cari puncak fundamental fb di pita [0.05, 0.12] Hz dan harmoniknya
    mask_fb = (freqs >= 0.05) & (freqs <= 0.12)
    fb_est = float(freqs[mask_fb][np.argmax(mean_mag[mask_fb])])
    mask_2fb = (freqs >= 1.7 * fb_est) & (freqs <= 2.3 * fb_est)
    f2_est = float(freqs[mask_2fb][np.argmax(mean_mag[mask_2fb])])
    mask_3fb = (freqs >= 2.7 * fb_est) & (freqs <= 3.3 * fb_est)
    f3_est = float(freqs[mask_3fb][np.argmax(mean_mag[mask_3fb])])

    mask_plot = freqs <= 0.6
    pd.DataFrame({
        "freq_hz": freqs[mask_plot],
        "mean_norm_mag": mean_mag[mask_plot],
    }).to_csv(os.path.join(OUT_DATA, "fig1_uci308_dft.dat"), sep="\t", index=False)

    # 3. Filter Anti-Aliasing FIR + Desimasi 25 Hz -> 5 Hz
    s1_dec5, h_fir, fc_fir = my_decimate_fir(s1_med, factor=5, fs=FS, numtaps=101)
    f_fir, mag_fir_db = my_fir_freq_response(h_fir, fs=FS, n_freqs=1024)
    atten_above_nyq = float(np.max(mag_fir_db[f_fir >= 2.5]))

    pd.DataFrame({
        "freq_hz": f_fir,
        "mag_db": mag_fir_db,
    }).to_csv(os.path.join(OUT_DATA, "fig2_fir_response.dat"), sep="\t", index=False)

    t5 = np.arange(len(s1_dec5)) / 5.0
    pd.DataFrame({
        "time_s": t5,
        "s1_25hz_sub": s1_med[::5],
        "s1_5hz_dec": s1_dec5,
    }).to_csv(os.path.join(OUT_DATA, "fig2_decimation.dat"), sep="\t", index=False)

    # 4. Pemisahan LP (0.01 Hz) & HP (0.07 Hz) Butterworth Orde-3 Fasa Nol Mandiri
    b_lp, a_lp = my_butterworth_3rd_coeffs(0.01, FS, btype="low")
    b_hp, a_hp = my_butterworth_3rd_coeffs(0.07, FS, btype="high")
    s1_lp = my_filtfilt(b_lp, a_lp, s1_med, padlen=30)
    s1_hp = my_filtfilt(b_hp, a_hp, s1_med, padlen=30)

    pd.DataFrame({
        "time_s": t[::5],
        "raw_med": s1_med[::5],
        "lowpass": s1_lp[::5],
        "highpass": s1_hp[::5],
    }).to_csv(os.path.join(OUT_DATA, "fig3_butterworth.dat"), sep="\t", index=False)

    # 5. Rekonstruksi fitur Alf & Ahf 13 siklus respirasi pertama pada Sensor 1 (eth-1)
    # Siklus respirasi pada ~0.075 - 0.083 Hz (~12-13.3 s per siklus), paparan dimulai ~t=15-20 s
    feat_row = feat[feat["exp"] == int(sub_eth["exp"].iloc[0])].iloc[0]
    alf_ref = np.array([feat_row[f"S1_r{k}_Alf"] for k in range(1, 14)], dtype=float)
    ahf_ref = np.array([feat_row[f"S1_r{k}_Ahf"] for k in range(1, 14)], dtype=float)

    # Deteksi puncak osilasi HP pada rentang paparan (t = 15..185 s)
    from scipy.signal import find_peaks
    hp_win = s1_hp[int(15 * FS) : int(185 * FS)]
    peaks, _ = find_peaks(hp_win, distance=int(10.0 * FS), prominence=0.0005)
    peaks = peaks[:13] + int(15 * FS)
    # Jika kurang dari 13 puncak terdeteksi, fallback grid periodik berpusat pada fb_est
    if len(peaks) < 13:
        period_pts = int(round(FS / fb_est))
        start_p = peaks[0] if len(peaks) > 0 else int(22 * FS)
        peaks = np.array([start_p + k * period_pts for k in range(13)])
        peaks = np.clip(peaks, 0, N_POINTS - 1)

    alf_rec = s1_lp[peaks]
    # Amplitudo osilasi HP per siklus (setengah puncak-ke-lembah di sekitar puncak)
    half_w = int(0.5 * FS / fb_est)
    ahf_rec = []
    for p in peaks:
        lo = max(0, p - half_w)
        hi = min(N_POINTS, p + half_w)
        ahf_rec.append(0.5 * (np.max(s1_hp[lo:hi]) - np.min(s1_hp[lo:hi])))
    ahf_rec = np.array(ahf_rec, dtype=float)

    pd.DataFrame({
        "cycle": np.arange(1, 14),
        "alf_csv": alf_ref,
        "alf_rec": alf_rec,
        "ahf_csv": ahf_ref,
        "ahf_rec": ahf_rec,
    }).to_csv(os.path.join(OUT_DATA, "fig3_alf_ahf.dat"), sep="\t", index=False)

    part1_metrics = {
        "sample_used": {"lab": "eth-1", "sample_id": sample_id, "exp": int(sub_eth["exp"].iloc[0])},
        "dft": {
            "window": "hann",
            "duration_s": 130.0,
            "freq_resolution_hz": df_hz,
            "fb_hz": fb_est,
            "f2_hz": f2_est,
            "f3_hz": f3_est,
        },
        "anti_aliasing_fir": {
            "numtaps": 101,
            "cutoff_hz": fc_fir,
            "new_nyquist_hz": 2.5,
            "max_gain_above_nyquist_db": atten_above_nyq,
        },
        "scipy_verification": verif,
        "feature_reconstruction_s1": {
            "alf_corr": float(np.corrcoef(alf_ref, alf_rec)[0, 1]),
            "alf_mae": float(np.mean(np.abs(alf_ref - alf_rec))),
            "ahf_corr": float(np.corrcoef(ahf_ref, ahf_rec)[0, 1]),
            "ahf_mae": float(np.mean(np.abs(ahf_ref - ahf_rec))),
        },
    }

    with open(os.path.join(OUT_RES, "part1_metrics.json"), "w") as f:
        json.dump(part1_metrics, f, indent=2)

    print("Part 1.6 (UCI 308) selesai:")
    print(json.dumps(part1_metrics, indent=2))


if __name__ == "__main__":
    main()

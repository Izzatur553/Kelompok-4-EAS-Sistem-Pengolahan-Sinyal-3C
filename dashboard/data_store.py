"""Data terverifikasi hasil eksperimen Kelompok 4 pada UCI 322, UCI 308, dan UCI 270."""

DATASET_SUMMARY = [
    {
        "Dataset": "UCI 322 (Dynamic Gas Mixtures)",
        "Ukuran Terverifikasi": "CO: 4.208.261 baris | CH4: 4.178.504 baris (16 sensor)",
        "Laju Cuplik": "100 Hz -> 1 Hz (FIR 2 tahap)",
        "Audit Kualitas Data": "CH2 CO dibuang (19,826% nonpositif); warm-up <1200 s dibuang; 122.672 duplikat CO dirata-rata; interferensi 39,97 Hz ditapis (-52,42 dB).",
        "DOI": "10.24432/C5WP4C",
    },
    {
        "Dataset": "UCI 308 (Flow Modulation)",
        "Ukuran Terverifikasi": "58 x 16 x 7.500 titik (rawdata) | 58 x 439 (features)",
        "Laju Cuplik": "25 Hz -> 5 Hz (FIR 101-tap)",
        "Audit Kualitas Data": "0 nilai hilang; 12 kelas campuran aseton/etanol; frekuensi napas fb = 0,0769 Hz; galat Butterworth vs SciPy <= 8,93e-9.",
        "DOI": "10.24432/C5BG7G",
    },
    {
        "Dataset": "UCI 270 (Sensor Drift 36 Bulan)",
        "Ukuran Terverifikasi": "13.910 sampel x 128 fitur (10 berkas batchK.dat)",
        "Laju Cuplik": "Fitur ringkasan (EMA @100 Hz)",
        "Audit Kualitas Data": "60/60 sel cocok Vergara dkk.; 845 entri dR <= 0 (573 di Batch 10) ditangani via masking biner; 0 NaN.",
        "DOI": "10.24432/C5MK6M",
    },
]

# ---------------- UCI 322 ----------------
UCI322_CHANNELS_CO = [1, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]
UCI322_STEP_CO = {
    "CH": UCI322_CHANNELS_CO,
    "tau_up": [42.19, 12.46, 12.46, 9.59, 8.79, 9.59, 9.59, 38.67, 46.03, 13.59, 13.59, 10.47, 11.42, 12.46, 10.47],
    "tau_down": [120.00, 42.19, 46.03, 27.29, 22.93, 32.49, 32.49, 77.63, 92.40, 44.11, 42.19, 29.78, 29.78, 28.53, 29.78],
    "td": [26, 18, 18, 16, 16, 16, 16, 22, 22, 18, 18, 16, 16, 16, 16],
    "lag_CO": [47, 25, 26, 21, 21, 22, 22, 49, 50, 27, 26, 23, 23, 22, 22],
    "lag_E": [60, 39, 39, 34, 32, 34, 34, 61, 63, 40, 38, 34, 35, 35, 34],
}

UCI322_P1_CO = {
    "CH": UCI322_CHANNELS_CO,
    "r2_train": [0.964, 0.864, 0.868, 0.880, 0.882, 0.881, 0.883, 0.597, 0.694, 0.861, 0.873, 0.782, 0.855, 0.869, 0.882],
    "r2_test": [0.933, 0.856, 0.862, 0.775, 0.756, 0.876, 0.877, -1.095, -0.231, 0.791, 0.829, -0.082, 0.470, 0.811, 0.839],
    "tau_up": [52.91, 28.85, 28.94, 17.60, 13.61, 23.76, 23.59, 167.85, 147.71, 32.09, 28.50, 17.84, 17.44, 26.69, 23.42],
    "tau_down": [49.22, 35.25, 34.69, 34.77, 35.61, 30.97, 30.82, 52.89, 48.99, 38.41, 34.88, 59.71, 47.12, 35.30, 30.61],
}

UCI322_P1_CH4 = {
    "CH": list(range(1, 17)),
    "r2_train": [0.801, -0.460, 0.910, 0.909, 0.922, 0.936, 0.916, 0.913, 0.788, 0.750, 0.921, 0.913, 0.921, 0.922, 0.930, 0.923],
    "r2_test": [0.476, -9.389, 0.907, 0.906, 0.924, 0.938, 0.916, 0.913, 0.411, 0.320, 0.916, 0.911, 0.922, 0.922, 0.929, 0.924],
    "tau_up": [74.84, 42.43, 32.30, 32.09, 19.47, 16.71, 26.03, 24.54, 55.37, 55.06, 37.66, 31.79, 18.28, 19.24, 29.75, 27.32],
    "tau_down": [89.81, 70.99, 32.40, 32.39, 34.34, 31.57, 29.65, 29.23, 75.41, 77.13, 35.73, 32.35, 33.89, 34.28, 32.72, 30.75],
}

UCI322_P1_ABLATION = [
    {"Konfigurasi": "Asimetris, W=80 (Default)", "CO": 0.5511, "CH4": 0.1779},
    {"Konfigurasi": "Simetris, W=80", "CO": 0.5330, "CH4": 0.1135},
    {"Konfigurasi": "Tanpa chamber", "CO": 0.5422, "CH4": 0.1296},
    {"Konfigurasi": "Asimetris, W=160", "CO": 0.5201, "CH4": 0.1636},
]

UCI322_P2_GRID = [
    # frac, lambda, co_mean, co_sd, c2h4_co_mean, c2h4_co_sd, ch4_mean, ch4_sd, c2h4_ch4_mean, c2h4_ch4_sd
    (1.0, 0.0, 81.34, 6.62, 2.32, 0.16, 15.47, 1.42, 1.68, 0.16),
    (1.0, 0.001, 80.40, 6.64, 2.29, 0.13, 15.74, 0.53, 1.70, 0.14),
    (1.0, 0.01, 80.62, 9.68, 2.18, 0.44, 17.54, 0.85, 1.70, 0.12),
    (1.0, 0.1, 90.35, 12.17, 2.97, 0.14, 26.18, 1.12, 2.26, 0.12),
    (1.0, 1.0, 108.07, 9.67, 3.96, 0.07, 34.54, 1.06, 2.74, 0.20),
    (0.1, 0.0, 109.99, 25.68, 4.39, 0.42, 32.47, 5.89, 3.78, 0.97),
    (0.1, 0.001, 102.26, 31.97, 4.24, 0.03, 29.68, 3.16, 3.33, 0.71),
    (0.1, 0.01, 99.16, 23.65, 4.06, 0.37, 29.03, 2.49, 2.50, 0.60),
    (0.1, 0.1, 103.57, 15.09, 3.76, 0.30, 31.90, 4.21, 2.44, 0.27),
    (0.1, 1.0, 107.26, 10.01, 3.98, 0.20, 36.31, 1.62, 2.76, 0.25),
    (0.03, 0.0, 139.45, 11.25, 8.83, 4.54, 135.00, 54.51, 9.09, 4.42),
    (0.03, 0.001, 119.22, 28.19, 4.11, 0.76, 43.21, 3.80, 4.35, 0.85),
    (0.03, 0.01, 119.64, 25.31, 4.20, 0.59, 35.03, 3.17, 3.40, 0.41),
    (0.03, 0.1, 111.85, 16.37, 3.99, 0.49, 38.50, 1.56, 2.79, 0.21),
    (0.03, 1.0, 109.54, 7.97, 4.07, 0.24, 36.42, 1.50, 2.88, 0.24),
]

# ---------------- UCI 308 ----------------
UCI308_SENSORS = [f"S{i}" for i in range(1, 17)]
UCI308_TAU = {
    "eth-1": [28.79, 27.56, 25.34, 24.64, 24.68, 20.63, 18.00, 22.41, 34.37, 32.56, 22.75, 25.70, 34.35, 26.87, 24.38, 30.87],
    "ace-1": [27.90, 25.94, 22.66, 22.93, 25.07, 20.13, 18.84, 20.91, 34.05, 31.77, 21.38, 23.54, 32.96, 24.16, 21.48, 34.01],
    "ace-0.3-eth-0.1": [28.87, 27.31, 23.76, 24.38, 26.19, 21.57, 18.67, 22.88, 34.13, 32.88, 22.45, 24.92, 33.52, 25.02, 22.66, 34.24],
}
UCI308_CV = [1.55, 2.65, 4.62, 3.08, 2.53, 2.86, 1.96, 3.84, 0.40, 1.44, 2.61, 3.61, 1.70, 4.47, 5.20, 5.21]
UCI308_R2 = {"eth-1": 0.9999, "ace-1": 0.9998, "ace-0.3-eth-0.1": 0.9999}
UCI308_FB = 0.076923
UCI308_FREQ_MEASURED_ETH1 = [0.2403, 0.0680, 0.0880, 0.1232, 0.1319, 0.5585, 0.6548, 0.2133, 0.0710, 0.0823, 0.0561, 0.1201, 0.0768, 0.1977, 0.1371, 0.0668]

# ---------------- UCI 270 ----------------
UCI270_RESULTS = [
    {"Gas": "Etanol", "Data_rRMSE": 2.521, "PINN_rRMSE": 0.689, "Data_RMSE_lnc": 1.030, "PINN_RMSE_lnc": 0.727, "Batch_Memburuk": "B10"},
    {"Gas": "Etilena", "Data_rRMSE": 0.501, "PINN_rRMSE": 0.546, "Data_RMSE_lnc": 0.597, "PINN_RMSE_lnc": 0.591, "Batch_Memburuk": "B4, B7, B8, B10"},
    {"Gas": "Amonia", "Data_rRMSE": 0.715, "PINN_rRMSE": 1.145, "Data_RMSE_lnc": 1.670, "PINN_RMSE_lnc": 0.681, "Batch_Memburuk": "B5, B6, B7, B8"},
    {"Gas": "Asetaldehida", "Data_rRMSE": 0.882, "PINN_rRMSE": 0.404, "Data_RMSE_lnc": 4.048, "PINN_RMSE_lnc": 0.771, "Batch_Memburuk": "Tidak ada"},
    {"Gas": "Aseton", "Data_rRMSE": 0.832, "PINN_rRMSE": 0.389, "Data_RMSE_lnc": 3.647, "PINN_RMSE_lnc": 0.522, "Batch_Memburuk": "Tidak ada"},
    {"Gas": "Toluena", "Data_rRMSE": 0.862, "PINN_rRMSE": 0.500, "Data_RMSE_lnc": 2.168, "PINN_RMSE_lnc": 0.940, "Batch_Memburuk": "B9"},
]

UCI270_ABLATION = [
    {"Model": "MLP Data-Saja (lambda_p=0)", "Mean_rRMSE": 1.052, "Med_rRMSE": 0.847, "Mean_RMSE_lnc": 2.194},
    {"Model": "PINN Tanpa Kehalusan (1.0; 0)", "Mean_rRMSE": 0.627, "Med_rRMSE": 0.547, "Mean_RMSE_lnc": 0.726},
    {"Model": "PINN Fisika Rendah (0.2; 0.25)", "Mean_rRMSE": 0.672, "Med_rRMSE": 0.563, "Mean_RMSE_lnc": 0.654},
    {"Model": "PINN Default (1.0; 0.25)", "Mean_rRMSE": 0.612, "Med_rRMSE": 0.523, "Mean_RMSE_lnc": 0.705},
    {"Model": "PINN Kehalusan Tinggi (1.0; 1.0)", "Mean_rRMSE": 0.656, "Med_rRMSE": 0.537, "Mean_RMSE_lnc": 0.708},
]

UCI270_EMA_EMPIRICAL = {
    0.001: {"pearson_r": 0.9334, "sd": 0.032, "ratio": 0.332},
    0.01: {"pearson_r": 0.7697, "sd": 0.124, "ratio": 0.061},
    0.1: {"pearson_r": 0.6202, "sd": 0.237, "ratio": 0.009},
}

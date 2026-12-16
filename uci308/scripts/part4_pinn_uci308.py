#!/usr/bin/env python3
"""
Bagian 4 - P3: PINN Waktu-Kontinu dengan torch.autograd pada Dataset UCI 308.
Memenuhi sub-bagian 4.1 - 4.6 dan skema Lampiran A (part4_results.json).
"""

import os
import json
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.signal import medfilt

from dsp_custom import (
    my_decimate_fir,
    my_butterworth_3rd_coeffs,
    my_filtfilt,
    my_dft_spectrum,
)

SEED = 2026
FS_RAW = 25.0
FS_DEC = 5.0
T_MAX = 300.0
N_RAW = 7500

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_PATH = os.path.join(BASE_DIR, "data", "rawdata.csv.gz")
OUT_DATA = os.path.join(BASE_DIR, "data_processed")
OUT_RES = os.path.join(BASE_DIR, "results")
os.makedirs(OUT_DATA, exist_ok=True)
os.makedirs(OUT_RES, exist_ok=True)


class FourierNet(nn.Module):
    """Jaringan t_norm -> [y_hat_1..16, u_raw] dengan embedding Fourier."""

    def __init__(self, n_sensors: int = 16, max_freq_k: int = 30, hidden: int = 128):
        super().__init__()
        self.register_buffer("ks", torch.arange(1, max_freq_k + 1, dtype=torch.float32))
        in_dim = 1 + 2 * max_freq_k
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
            nn.Linear(hidden, n_sensors + 1),
        )
        self.softplus = nn.Softplus()

    def forward(self, t_norm: torch.Tensor):
        # t_norm shape: (N, 1) in [0, 1]
        angles = 2.0 * np.pi * t_norm * self.ks[None, :]
        emb = torch.cat([t_norm, torch.sin(angles), torch.cos(angles)], dim=1)
        out = self.net(emb)
        y_hat = out[:, :-1]
        u_raw = self.softplus(out[:, -1:])
        return y_hat, u_raw


def preprocess_sample(raw_df: pd.DataFrame, lab_name: str):
    """4.1: Desimasi anti-aliasing 25 -> 5 Hz dan normalisasi tiap sensor."""
    time_cols = [f"dR_t{i}" for i in range(1, N_RAW + 1)]
    sub = raw_df[raw_df["lab"] == lab_name].sort_values(["sample", "sensor"])
    sample_id = int(sub["sample"].iloc[0])
    sub = sub[sub["sample"] == sample_id].sort_values("sensor")
    Y_raw = sub[time_cols].to_numpy(dtype=float)  # (16, 7500)

    Y_dec = []
    for i in range(16):
        med = medfilt(Y_raw[i], kernel_size=5)
        dec, _, _ = my_decimate_fir(med, factor=5, fs=FS_RAW, numtaps=101)
        Y_dec.append(dec)
    Y_dec = np.array(Y_dec, dtype=float)  # (16, 1500)

    scales = np.max(np.abs(Y_dec), axis=1) + 1e-6
    Y_norm = (Y_dec / scales[:, None]).T  # (1500, 16)
    t_sec = np.arange(Y_norm.shape[0], dtype=float) / FS_DEC
    return sample_id, t_sec, Y_norm, scales


def train_pinn_sample(
    t_sec: np.ndarray,
    Y_norm: np.ndarray,
    tau_min: float = 1.0,
    n_iters: int = 2500,
    lr: float = 1.5e-3,
    lam_phys: float = 1.0,
    n_col: int = 512,
):
    """4.2 - 4.4: Latih PINN waktu-kontinu dengan torch.autograd.grad."""
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    t_norm_np = (t_sec / T_MAX).astype(np.float32)[:, None]
    t_data = torch.tensor(t_norm_np, dtype=torch.float32)
    y_data = torch.tensor(Y_norm, dtype=torch.float32)

    model = FourierNet(n_sensors=16, max_freq_k=30, hidden=128)
    # Parameter fisis: tau_i = tau_min + exp(theta_i), K_i = softplus(kappa_i)
    theta = nn.Parameter(torch.full((16,), np.log(20.0), dtype=torch.float32))
    kappa = nn.Parameter(torch.ones(16, dtype=torch.float32))

    optimizer = torch.optim.Adam(
        list(model.parameters()) + [theta, kappa], lr=lr
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=n_iters, eta_min=1e-4)
    softplus = nn.Softplus()

    t0_wall = time.time()
    for it in range(1, n_iters + 1):
        optimizer.zero_grad()

        # Data loss pada grid 5 Hz
        y_hat_d, u_raw_d = model(t_data)
        u_max = torch.max(u_raw_d).detach() + 1e-8  # skala max u = 1
        loss_data = torch.mean((y_hat_d - y_data) ** 2)

        # Titik kolokasi acak pada [0, 1] tiap iterasi
        t_col = torch.rand((n_col, 1), dtype=torch.float32, requires_grad=True)
        y_hat_c, u_raw_c = model(t_col)
        u_c = u_raw_c / u_max

        # Turunan eksak dy_hat_i / dt menggunakan torch.autograd.grad
        dy_dt_list = []
        for i in range(16):
            grad_i = torch.autograd.grad(
                y_hat_c[:, i].sum(),
                t_col,
                create_graph=True,
                retain_graph=True,
            )[0]
            dy_dt_list.append(grad_i / T_MAX)
        dy_dt = torch.cat(dy_dt_list, dim=1)  # (n_col, 16)

        tau = tau_min + torch.exp(theta)  # >= tau_min
        K = softplus(kappa)

        # Residual ODE (Persamaan 4): tau_i * dy_i/dt - (K_i * u(t) - y_i) = 0
        # Dinormalisasi oleh tau_i agar skala gradien seimbang
        res = dy_dt - (K[None, :] * u_c - y_hat_c) / tau[None, :]
        loss_phys = torch.mean(res ** 2)

        loss = loss_data + lam_phys * loss_phys
        loss.backward()
        optimizer.step()
        scheduler.step()

    elapsed = time.time() - t0_wall

    # Evaluasi akhir pada grid 5 Hz
    with torch.no_grad():
        y_hat_f, u_raw_f = model(t_data)
        u_max_f = torch.max(u_raw_f) + 1e-8
        u_f = (u_raw_f / u_max_f).squeeze(1).numpy()
        y_hat_np = y_hat_f.numpy()
        tau_np = (tau_min + torch.exp(theta)).numpy()
        K_np = softplus(kappa).numpy()

    # R2 dan RMSE per sensor
    r2_list = []
    rmse_list = []
    for i in range(16):
        yi = Y_norm[:, i]
        yhi = y_hat_np[:, i]
        ss_res = np.sum((yi - yhi) ** 2)
        ss_tot = np.sum((yi - np.mean(yi)) ** 2) + 1e-12
        r2_list.append(float(1.0 - ss_res / ss_tot))
        rmse_list.append(float(np.sqrt(np.mean((yi - yhi) ** 2))))

    return {
        "tau": tau_np,
        "K": K_np,
        "u": u_f,
        "y_hat": y_hat_np,
        "r2_per_sensor": r2_list,
        "rmse_per_sensor": rmse_list,
        "mean_r2": float(np.mean(r2_list)),
        "mean_rmse": float(np.mean(rmse_list)),
        "elapsed_s": float(elapsed),
    }


def frequency_validation(Y_norm: np.ndarray, u: np.ndarray, tau: np.ndarray, K: np.ndarray, fb_target: float = 0.075):
    """
    4.5: Dari DFT komponen high-pass pada jendela paparan (40-170 s),
    hitung |Y_i(fb)| / (K_i |U(fb)|) dan bandingkan dengan 1 / sqrt(1 + (2*pi*fb*tau_i)^2).
    """
    b_hp, a_hp = my_butterworth_3rd_coeffs(0.06, FS_DEC, btype="high")
    i0, i1 = int(40 * FS_DEC), int(170 * FS_DEC)

    u_hp = my_filtfilt(b_hp, a_hp, u, padlen=30)
    freqs, mag_u = my_dft_spectrum(u_hp[i0:i1], fs=FS_DEC, window="hann")
    idx_fb = int(np.argmin(np.abs(freqs - fb_target)))
    fb_actual = float(freqs[idx_fb])
    U_fb = float(mag_u[idx_fb]) + 1e-12

    ratio_measured = []
    for i in range(16):
        yi_hp = my_filtfilt(b_hp, a_hp, Y_norm[:, i], padlen=30)
        _, mag_y = my_dft_spectrum(yi_hp[i0:i1], fs=FS_DEC, window="hann")
        Y_fb = float(mag_y[idx_fb])
        ratio_measured.append(float(Y_fb / (K[i] * U_fb)))

    ratio_theory = [float(1.0 / np.sqrt(1.0 + (2.0 * np.pi * fb_actual * tau[i]) ** 2)) for i in range(16)]
    return fb_actual, ratio_measured, ratio_theory


def main():
    raw_df = pd.read_csv(RAW_PATH, compression="gzip")
    target_labels = ["eth-1", "ace-1", "ace-0.3-eth-0.1"]

    results_json = {}
    tau_matrix = []

    for lab in target_labels:
        print(f"Melatih PINN waktu-kontinu pada sampel '{lab}'...")
        sample_id, t_sec, Y_norm, scales = preprocess_sample(raw_df, lab)
        res = train_pinn_sample(t_sec, Y_norm, tau_min=1.0, n_iters=2500)
        fb_actual, r_meas, r_theo = frequency_validation(Y_norm, res["u"], res["tau"], res["K"], fb_target=0.075)

        tau_matrix.append(res["tau"])
        results_json[lab] = {
            "sample_id": sample_id,
            "tau": [float(v) for v in res["tau"]],
            "K": [float(v) for v in res["K"]],
            "fb": fb_actual,
            "ratio_measured": r_meas,
            "ratio_theory": r_theo,
            "mean_r2": res["mean_r2"],
            "mean_rmse": res["mean_rmse"],
            "elapsed_s": res["elapsed_s"],
        }
        print(f"  -> Selesai {res['elapsed_s']:.1f}s | Mean R2={res['mean_r2']:.4f} | Mean tau={np.mean(res['tau']):.2f}s")

        # Simpan file .dat untuk plot GNU Plot jika ini eth-1
        if lab == "eth-1":
            pd.DataFrame({
                "time_s": t_sec,
                "u_latent": res["u"],
                "y1_true": Y_norm[:, 0],
                "y1_hat": res["y_hat"][:, 0],
                "y3_true": Y_norm[:, 2],
                "y3_hat": res["y_hat"][:, 2],
                "y10_true": Y_norm[:, 9],
                "y10_hat": res["y_hat"][:, 9],
            }).to_csv(os.path.join(OUT_DATA, "fig4_pinn_fit_eth1.dat"), sep="\t", index=False)

            pd.DataFrame({
                "sensor_id": np.arange(1, 17),
                "sensor": [f"S{i}" for i in range(1, 17)],
                "ratio_measured": r_meas,
                "ratio_theory": r_theo,
                "tau_s": res["tau"],
            }).to_csv(os.path.join(OUT_DATA, "fig5_freq_validation.dat"), sep="\t", index=False)

    # 4.6: Stabilitas tau_i antar-sampel (koefisien variasi)
    tau_mat = np.array(tau_matrix)  # (3, 16)
    tau_mean = np.mean(tau_mat, axis=0)
    tau_std = np.std(tau_mat, axis=0)
    tau_cv = tau_std / (tau_mean + 1e-12)

    pd.DataFrame({
        "sensor_id": np.arange(1, 17),
        "sensor": [f"S{i}" for i in range(1, 17)],
        "tau_eth1": tau_mat[0],
        "tau_ace1": tau_mat[1],
        "tau_mix": tau_mat[2],
        "tau_mean": tau_mean,
        "tau_cv": tau_cv,
    }).to_csv(os.path.join(OUT_DATA, "fig6_tau_stability.dat"), sep="\t", index=False)

    # Ablasi cepat tau_min pada eth-1 (4.3)
    _, t_eth, Y_eth, _ = preprocess_sample(raw_df, "eth-1")
    tau_min_ablation = {}
    for tmin in [0.5, 1.0, 5.0]:
        r_ab = train_pinn_sample(t_eth, Y_eth, tau_min=tmin, n_iters=1500)
        tau_min_ablation[str(tmin)] = {
            "mean_r2": r_ab["mean_r2"],
            "min_tau": float(np.min(r_ab["tau"])),
            "mean_tau": float(np.mean(r_ab["tau"])),
        }

    results_json["stability_summary"] = {
        "mean_cv_across_sensors": float(np.mean(tau_cv)),
        "min_cv_sensor": float(np.min(tau_cv)),
        "max_cv_sensor": float(np.max(tau_cv)),
        "tau_cv_per_sensor": [float(v) for v in tau_cv],
    }
    results_json["tau_min_ablation_eth1"] = tau_min_ablation

    with open(os.path.join(OUT_RES, "part4_results.json"), "w") as f:
        json.dump(results_json, f, indent=2)

    print("Part 4 (PINN UCI 308) selesai! Rata-rata CV tau antar-sampel:", f"{np.mean(tau_cv):.4f}")


if __name__ == "__main__":
    main()

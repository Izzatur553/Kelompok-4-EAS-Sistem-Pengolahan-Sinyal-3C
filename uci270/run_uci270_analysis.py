"""
run_uci270_analysis.py - Analisis Prapemrosesan, Verifikasi Metadata,
Filter IIR EMA (Bagian 4.4 & B.1), dan Karakterisasi Drift (Gambar 5).

Semua algoritma inti DSP (filter IIR EMA orde-1, respons frekuensi DFT/DTFT,
dan PCA via SVD) diimplementasikan sendiri dan diverifikasi terhadap SciPy/scikit-learn.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy import signal
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from eas_data import (
    BATCH_MID_MONTH,
    BATCH_MONTHS,
    GAS_MAP,
    GAS_MAP_ID,
    VERGARA_TABLE_COUNTS,
    load_uci270,
    verify_dataset,
)

SEED = 2026


def my_ema_iir(r: np.ndarray, alpha: float) -> np.ndarray:
    """
    Implementasi mandiri filter IIR EMA (Persamaan Bagian 4.4):
        e[k] = (1 - alpha) * e[k-1] + alpha * (r[k] - r[k-1]), e[0] = 0.
    """
    r = np.asarray(r, dtype=np.float64)
    n = r.shape[0]
    e = np.zeros(n, dtype=np.float64)
    one_minus_a = 1.0 - alpha
    for k in range(1, n):
        e[k] = one_minus_a * e[k - 1] + alpha * (r[k] - r[k - 1])
    return e


def my_pca_svd(X: np.ndarray, n_components: int = 2):
    """Implementasi mandiri PCA menggunakan SVD (tanpa pustaka sklearn)."""
    mean = np.mean(X, axis=0, keepdims=True)
    Xc = X - mean
    U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
    components = Vt[:n_components]
    scores = Xc @ components.T
    var = (S ** 2) / (X.shape[0] - 1)
    explained_ratio = var[:n_components] / np.sum(var)
    return scores, components, explained_ratio


def analyze_ema_iir_and_verify() -> dict:
    """Bagian B.1: Turunkan tau(alpha), analisis respons step, dan verifikasi terhadap SciPy."""
    alphas = [0.001, 0.01, 0.1]
    fs = 100.0  # Laju cuplik asli akuisisi Vergara et al. (2012) [5]
    ts = 1.0 / fs

    # Sinyal uji sintetis: respons sensor MOX orde-1 terhadap paparan tangga 100 s + pemulihan 200 s
    # r(t) = DeltaR * (1 - exp(-t/tau_s)) saat naik, lalu meluruh eksponensial saat turun
    t = np.arange(0, 300.0, ts)  # 30.000 titik pada 100 Hz
    r = np.zeros_like(t)
    delta_r_true = 10000.0  # Ohm
    tau_rise = 15.0  # detik
    tau_fall = 30.0  # detik
    idx_exp = (t >= 20.0) & (t < 140.0)
    idx_rec = t >= 140.0
    r[idx_exp] = delta_r_true * (1.0 - np.exp(-(t[idx_exp] - 20.0) / tau_rise))
    r_peak = r[idx_exp][-1]
    r[idx_rec] = r_peak * np.exp(-(t[idx_rec] - 140.0) / tau_fall)

    ema_theoretical = {}
    verification = {}
    for a in alphas:
        tau_samples = -1.0 / np.log(1.0 - a)
        tau_sec = -ts / np.log(1.0 - a)
        # Frekuensi potong -3 dB untuk filter IIR low-pass H_Delta(z) = a / (1 - (1-a) z^-1)
        # |H(e^{jw})|^2 = a^2 / (1 + (1-a)^2 - 2(1-a)cos(w)) = 1/2
        # cos(w_c) = 1 - a^2 / (2*(1-a))
        cos_wc = 1.0 - (a ** 2) / (2.0 * (1.0 - a))
        wc = float(np.arccos(np.clip(cos_wc, -1.0, 1.0)))
        fc_hz = wc * fs / (2.0 * np.pi)

        # Implementasi mandiri vs scipy.signal.lfilter
        e_mine = my_ema_iir(r, a)
        # Persamaan beda e[k] - (1-a) e[k-1] = a * r[k] - a * r[k-1]
        # Perhatikan e[0]=0, sehingga r[0]=0 membuat lfilter([a, -a], [1, -(1-a)], r) identik
        b_coef = np.array([a, -a], dtype=np.float64)
        a_coef = np.array([1.0, -(1.0 - a)], dtype=np.float64)
        e_scipy = signal.lfilter(b_coef, a_coef, r)

        max_err = float(np.max(np.abs(e_mine - e_scipy)))
        mae_err = float(np.mean(np.abs(e_mine - e_scipy)))

        # Nilai puncak EMA dan rasio (max(e) / alpha) terhadap Delta R tunak!
        # Karena e[k] = alpha * sum_{m=0}^{k-1} (1-alpha)^m Delta r[k-m],
        # maka e[k] / alpha = sum_{m=0}^{k-1} (1-alpha)^m Delta r[k-m] -> mendekati Delta R saat alpha -> 0!
        e_max = float(np.max(e_mine))
        e_min = float(np.min(e_mine))
        scaled_peak = e_max / a
        ratio_to_dr = scaled_peak / delta_r_true

        ema_theoretical[str(a)] = {
            "alpha": a,
            "pole_z": float(1.0 - a),
            "tau_samples": float(tau_samples),
            "tau_sec_100hz": float(tau_sec),
            "fc_hz_100hz": float(fc_hz),
            "synthetic_e_max": e_max,
            "synthetic_e_min": e_min,
            "synthetic_e_max_over_alpha": float(scaled_peak),
            "synthetic_recovery_ratio_of_dR": float(ratio_to_dr),
        }
        verification[f"ema_alpha_{a}"] = {
            "max_abs_err": max_err,
            "mae": mae_err,
        }

    return {"theoretical": ema_theoretical, "scipy_verification": verification}


def analyze_ema_empirical(data: dict) -> dict:
    """Bandingkan fitur EMA aktual di UCI 270 terhadap Delta R tunak."""
    dr = data["delta_r"]  # (N, 16)
    ema_up = data["ema_up"]  # (N, 16, 3) -> indeks 0, 1, 2
    ema_down = data["ema_down"]  # (N, 16, 3)

    # Cek urutan alpha pada kolom 2,3,4 (fitur 3,4,5 di libsvm):
    # Di Vergara et al. (2012): alpha = 0.001, 0.01, 0.1
    # Mari cek median nilai absolut untuk memastikan urutan alpha yang benar!
    med_up = [float(np.median(ema_up[:, :, j])) for j in range(3)]
    med_down = [float(np.median(ema_down[:, :, j])) for j in range(3)]
    med_dr = float(np.median(dr))

    # Korelasi Pearson (linear dan log) per sensor, lalu dirata-ratakan pada 16 sensor
    # Juga cek korelasi antara ema_up / alpha terhadap dr!
    alphas = [0.001, 0.01, 0.1]
    emp = {
        "median_delta_r": med_dr,
        "median_ema_up_cols": med_up,
        "median_ema_down_cols": med_down,
        "by_alpha": {},
    }

    for j, a in enumerate(alphas):
        r_lin_up, r_log_up = [], []
        r_lin_dn, r_log_dn = [], []
        ratio_over_alpha_dr = []
        direct_ratio_dr = []
        for s in range(16):
            x_dr = dr[:, s]
            y_up = ema_up[:, s, j]
            y_dn = -ema_down[:, s, j]
            m = (x_dr > 1.0) & (y_up > 1e-6) & (y_dn > 1e-6)
            r_lin_up.append(float(np.corrcoef(x_dr[m], y_up[m])[0, 1]))
            r_log_up.append(float(np.corrcoef(np.log(x_dr[m]), np.log(y_up[m]))[0, 1]))
            r_lin_dn.append(float(np.corrcoef(x_dr[m], y_dn[m])[0, 1]))
            r_log_dn.append(float(np.corrcoef(np.log(x_dr[m]), np.log(y_dn[m]))[0, 1]))
            ratio_over_alpha_dr.append(float(np.median((y_up[m] / a) / x_dr[m])))
            direct_ratio_dr.append(float(np.median(y_up[m] / x_dr[m])))

        emp["by_alpha"][str(a)] = {
            "col_offset_up": 2 + j,
            "col_offset_down": 5 + j,
            "pearson_r_up_vs_dR_mean": float(np.mean(r_lin_up)),
            "pearson_r_up_vs_dR_std": float(np.std(r_lin_up)),
            "log_r_up_vs_dR_mean": float(np.mean(r_log_up)),
            "log_r_up_vs_dR_std": float(np.std(r_log_up)),
            "pearson_r_down_vs_dR_mean": float(np.mean(r_lin_dn)),
            "log_r_down_vs_dR_mean": float(np.mean(r_log_dn)),
            "median_ratio_ema_over_alpha_to_dR": float(np.median(ratio_over_alpha_dr)),
            "median_ratio_ema_to_dR": float(np.median(direct_ratio_dr)),
        }

    return emp


def analyze_data_quality_and_batches(data: dict) -> dict:
    """Audit nilai Delta R <= 0 dan distribusi konsentrasi per gas per batch."""
    dr = data["delta_r"]
    gas = data["gas"]
    conc = data["conc"]
    batch = data["batch"]

    nonpos_by_batch = {}
    for b in range(1, 11):
        mb = batch == b
        n_bad_entries = int(np.sum(dr[mb] <= 0))
        n_bad_samples = int(np.sum(np.any(dr[mb] <= 0, axis=1)))
        nonpos_by_batch[b] = {
            "total_samples": int(np.sum(mb)),
            "samples_with_any_nonpos_dr": n_bad_samples,
            "nonpos_entries": n_bad_entries,
        }

    conc_dist = {}
    for g in range(1, 7):
        g_name = GAS_MAP[g]
        conc_dist[g_name] = {}
        for b in range(1, 11):
            m = (gas == g) & (batch == b)
            n = int(np.sum(m))
            if n == 0:
                conc_dist[g_name][b] = {"n": 0}
            else:
                c = conc[m]
                conc_dist[g_name][b] = {
                    "n": n,
                    "min": float(np.min(c)),
                    "max": float(np.max(c)),
                    "mean": float(np.mean(c)),
                    "std": float(np.std(c)),
                    "mean_log_c": float(np.mean(np.log(c))),
                    "std_log_c": float(np.std(np.log(c))),
                }

    return {
        "nonpos_delta_r_by_batch": nonpos_by_batch,
        "conc_distribution_by_gas_batch": conc_dist,
    }


def analyze_baseline_drift_fig5(data: dict) -> dict:
    """Reproduksi Gambar 5 panduan EAS: SVM 6-gas, pergeseran hukum pangkat, dan PCA log Delta R."""
    X = data["X"]
    gas = data["gas"]
    conc = data["conc"]
    batch = data["batch"]
    dr = data["delta_r"]

    # 1. Klasifikasi SVM 6-gas (RBF) dilatih di batch 1 saja vs batch 1-2
    svm_results = {}
    for mode, train_batches in [("train_batch_1", [1]), ("train_batches_1_2", [1, 2])]:
        m_tr = np.isin(batch, train_batches)
        scaler = StandardScaler()
        X_tr = scaler.fit_transform(X[m_tr])
        y_tr = gas[m_tr]
        clf = SVC(C=10.0, kernel="rbf", gamma="scale", random_state=SEED)
        clf.fit(X_tr, y_tr)

        acc_per_batch = {}
        start_b = max(train_batches) + 1
        for b in range(start_b, 11):
            m_te = batch == b
            X_te = scaler.transform(X[m_te])
            acc = float(np.mean(clf.predict(X_te) == gas[m_te]) * 100.0)
            acc_per_batch[b] = acc
        svm_results[mode] = acc_per_batch

    # 2. Pergeseran hukum pangkat Sensor 1 untuk Etanol (gas=1) pada batch 1, 3, 6, 10
    powerlaw_eth_s1 = {}
    for b in [1, 3, 6, 10]:
        m = (gas == 1) & (batch == b) & (dr[:, 0] > 0)
        lc = np.log(conc[m])
        ldr = np.log(dr[m, 0])
        slope, intercept = np.polyfit(lc, ldr, 1)
        pred = slope * lc + intercept
        r2 = float(1.0 - np.sum((ldr - pred) ** 2) / np.sum((ldr - np.mean(ldr)) ** 2))
        powerlaw_eth_s1[b] = {
            "n": int(np.sum(m)),
            "alpha_1": float(intercept),
            "beta_1": float(slope),
            "r2_loglog": r2,
            "delta_alpha_vs_b1": 0.0,
        }
    a1_ref = powerlaw_eth_s1[1]["alpha_1"]
    for b in [1, 3, 6, 10]:
        powerlaw_eth_s1[b]["delta_alpha_vs_b1"] = float(powerlaw_eth_s1[b]["alpha_1"] - a1_ref)

    # 3. PCA ruang log(Delta R) untuk Etanol (batch 1, 3, 6, 10) - mandiri vs sklearn
    m_eth = (gas == 1) & np.isin(batch, [1, 3, 6, 10]) & np.all(dr > 0, axis=1)
    X_log_dr = np.log(dr[m_eth])
    scores_mine, comp_mine, var_mine = my_pca_svd(X_log_dr, n_components=2)
    pca_sk = PCA(n_components=2, svd_solver="full").fit(X_log_dr)
    scores_sk = pca_sk.transform(X_log_dr)
    # Cek akurasi (memperhitungkan ambiguitas tanda vektor eigen)
    max_pca_err = 0.0
    for k in range(2):
        e_pos = np.max(np.abs(scores_mine[:, k] - scores_sk[:, k]))
        e_neg = np.max(np.abs(scores_mine[:, k] + scores_sk[:, k]))
        max_pca_err = max(max_pca_err, float(min(e_pos, e_neg)))

    return {
        "svm_accuracy_pct": svm_results,
        "ethanol_s1_powerlaw": powerlaw_eth_s1,
        "pca_verification": {
            "n_ethanol_samples_b13610": int(np.sum(m_eth)),
            "explained_variance_ratio": [float(v) for v in var_mine],
            "max_abs_err_vs_sklearn": max_pca_err,
        },
    }


def main():
    out_dir = Path(__file__).resolve().parent / "results"
    out_dir.mkdir(parents=True, exist_ok=True)

    data = load_uci270()
    ok, verify_rep = verify_dataset(data)
    ema_theory = analyze_ema_iir_and_verify()
    ema_emp = analyze_ema_empirical(data)
    dq = analyze_data_quality_and_batches(data)
    fig5 = analyze_baseline_drift_fig5(data)

    summary = {
        "dataset_verification": verify_rep,
        "ema_iir_analysis": ema_theory,
        "ema_empirical": ema_emp,
        "data_quality_and_batches": dq,
        "baseline_drift_fig5": fig5,
    }

    out_path = out_dir / "uci270_analysis.json"
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)

    print("=== VERIFIKASI EMA FILTER IIR (B.1) ===")
    for a, info in ema_theory["theoretical"].items():
        v = ema_theory["scipy_verification"][f"ema_alpha_{a}"]
        print(
            f"alpha={a:5s}: tau={info['tau_samples']:7.2f} smp ({info['tau_sec_100hz']:.4f} s @100Hz), "
            f"fc={info['fc_hz_100hz']:.4f} Hz, e_max/a/dR={info['synthetic_recovery_ratio_of_dR']:.4f}, "
            f"scipy_max_err={v['max_abs_err']:.2e}"
        )

    print("\n=== KORELASI EMPIRIS FITUR EMA VS DELTA R TUNAK (13.910 SAMPEL x 16 SENSOR) ===")
    print(f"Median Delta R: {ema_emp['median_delta_r']:.2f}")
    print(f"Median EMA up cols (0,1,2): {[round(v, 4) for v in ema_emp['median_ema_up_cols']]}")
    print(f"Median EMA dn cols (0,1,2): {[round(v, 4) for v in ema_emp['median_ema_down_cols']]}")
    for a, info in ema_emp["by_alpha"].items():
        print(
            f"alpha={a:5s}: Pearson r(up,dR)={info['pearson_r_up_vs_dR_mean']:.4f}±{info['pearson_r_up_vs_dR_std']:.4f}, "
            f"Log-r={info['log_r_up_vs_dR_mean']:.4f}, median(EMA/alpha/dR)={info['median_ratio_ema_over_alpha_to_dR']:.4f}, "
            f"median(EMA/dR)={info['median_ratio_ema_to_dR']:.6f}"
        )

    print("\n=== BASELINE DRIFT (GAMBAR 5) ===")
    print("SVM Train B1 acc (%):", {k: round(v, 2) for k, v in fig5["svm_accuracy_pct"]["train_batch_1"].items()})
    print("SVM Train B1-2 acc (%):", {k: round(v, 2) for k, v in fig5["svm_accuracy_pct"]["train_batches_1_2"].items()})
    print("Ethanol S1 power-law:")
    for b, info in fig5["ethanol_s1_powerlaw"].items():
        print(f"  Batch {b:2d}: alpha={info['alpha_1']:.3f} (d_alpha={info['delta_alpha_vs_b1']:+.3f}), beta={info['beta_1']:.3f}, R2={info['r2_loglog']:.4f}")
    print("PCA SVD vs sklearn max err:", f"{fig5['pca_verification']['max_abs_err_vs_sklearn']:.2e}",
          "EVR:", [round(x, 4) for x in fig5["pca_verification"]["explained_variance_ratio"]])

    print("\n=== DELTA R <= 0 PER BATCH ===")
    for b, info in dq["nonpos_delta_r_by_batch"].items():
        if info["nonpos_entries"] > 0:
            print(f"  Batch {b:2d}: {info['samples_with_any_nonpos_dr']}/{info['total_samples']} samples ({info['nonpos_entries']} entries)")

    print(f"\nSaved analysis to {out_path}")


if __name__ == "__main__":
    main()

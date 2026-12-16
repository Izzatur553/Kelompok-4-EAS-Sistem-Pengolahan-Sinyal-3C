"""
generate_figures.py - Menghasilkan seluruh 6 figur publikasi (300 DPI)
untuk laporan EAS Sistem Pengolahan Sinyal (Dataset UCI 270).
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from eas_data import GAS_MAP, GAS_MAP_ID, load_uci270
from eas_physics import ema_iir_filter
from run_uci270_analysis import my_pca_svd

# Gaya publikasi IEEE bersih dan tajam
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif", "Georgia"],
    "mathtext.fontset": "stix",
    "font.size": 8.5,
    "axes.titlesize": 9.2,
    "axes.labelsize": 8.5,
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8,
    "legend.fontsize": 7.5,
    "axes.linewidth": 0.7,
    "grid.linewidth": 0.45,
    "grid.alpha": 0.35,
    "lines.linewidth": 1.35,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.04,
})

BASE_DIR = Path(__file__).resolve().parent
RES_DIR = BASE_DIR / "results"
FIG_DIR = RES_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)


def make_fig1_drift_baseline(data: dict, analysis: dict):
    """Figur 1: Reproduksi Gambar 5 Panduan EAS (SVM 6-gas, Hukum Pangkat S1, PCA log dR)."""
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.35))
    fig.subplots_adjust(wspace=0.33)

    # Panel (a): Akurasi SVM 6-gas
    ax = axes[0]
    svm = analysis["baseline_drift_fig5"]["svm_accuracy_pct"]
    b1 = sorted(int(k) for k in svm["train_batch_1"].keys())
    a1 = [svm["train_batch_1"][str(k)] for k in b1]
    b12 = sorted(int(k) for k in svm["train_batches_1_2"].keys())
    a12 = [svm["train_batches_1_2"][str(k)] for k in b12]

    ax.plot(b1, a1, "o-", color="#1f5aa6", markersize=3.5, label="Latih Batch 1")
    ax.plot(b12, a12, "s-", color="#d64531", markersize=3.5, label="Latih Batch 1–2")
    ax.set_title("(a) Akurasi SVM 6 Gas Menurun")
    ax.set_xlabel("Batch uji")
    ax.set_ylabel("Akurasi (%)")
    ax.set_xlim(1.6, 10.4)
    ax.set_ylim(0, 105)
    ax.set_xticks([2, 4, 6, 8, 10])
    ax.grid(True)
    ax.legend(loc="lower left", frameon=True, framealpha=0.92, fontsize=6.8)

    # Panel (b): Pergeseran hukum pangkat Sensor 1 (Etanol, Batch 1, 3, 6, 10)
    ax = axes[1]
    gas = data["gas"]
    batch = data["batch"]
    conc = data["conc"]
    dr = data["delta_r"]
    colors = {1: "#1f5aa6", 3: "#e07a24", 6: "#2c8c4b", 10: "#c93b2b"}
    pl_info = analysis["baseline_drift_fig5"]["ethanol_s1_powerlaw"]

    for b in [1, 3, 6, 10]:
        m = (gas == 1) & (batch == b) & (dr[:, 0] > 1.0)
        ax.scatter(conc[m], dr[m, 0], s=6, alpha=0.45, color=colors[b], edgecolors="none",
                   label=f"B{b} ($\\beta$={pl_info[str(b)]['beta_1']:.2f})")
        xs = np.logspace(np.log10(np.min(conc[m])), np.log10(np.max(conc[m])), 50)
        ys = np.exp(pl_info[str(b)]["alpha_1"] + pl_info[str(b)]["beta_1"] * np.log(xs))
        ax.plot(xs, ys, "-", color=colors[b], linewidth=1.1)

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_title("(b) Pergeseran Hukum Pangkat (S1)")
    ax.set_xlabel("Konsentrasi Etanol (ppmv)")
    ax.set_ylabel(r"$\Delta R$ Sensor 1 ($\Omega$)")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(loc="lower right", frameon=True, framealpha=0.9, fontsize=6.6, handletextpad=0.3)

    # Panel (c): PCA ruang log Delta R untuk Etanol (Batch 1, 3, 6, 10)
    ax = axes[2]
    m_eth = (gas == 1) & np.isin(batch, [1, 3, 6, 10]) & np.all(dr > 1.0, axis=1)
    scores, _, evr = my_pca_svd(np.log(dr[m_eth]), n_components=2)
    b_eth = batch[m_eth]
    for b in [1, 3, 6, 10]:
        mb = b_eth == b
        ax.scatter(scores[mb, 0], scores[mb, 1], s=6, alpha=0.5, color=colors[b],
                   edgecolors="none", label=f"Batch {b}")
    ax.set_title(f"(c) PCA $\\ln\\Delta R$ Etanol")
    ax.set_xlabel(f"PC1 ({evr[0]*100:.1f}%)")
    ax.set_ylabel(f"PC2 ({evr[1]*100:.1f}%)")
    ax.grid(True)
    ax.legend(loc="lower left", frameon=True, framealpha=0.9, fontsize=6.8, markerscale=1.4)

    out = FIG_DIR / "fig1_drift_baseline.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"Generated {out}")


def make_fig2_ema_iir(analysis: dict):
    """Figur 2: Analisis Filter IIR EMA (B.1) - Respons Frekuensi & Bukti Empiris vs Delta R."""
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.55))
    fig.subplots_adjust(wspace=0.30)

    alphas = [0.001, 0.01, 0.1]
    colors = ["#1f5aa6", "#e07a24", "#c93b2b"]
    fs = 100.0

    # Panel (a): Respons magnitudo IIR H_Delta(e^{jw}) = alpha / (1 - (1-alpha)e^{-jw})
    ax = axes[0]
    freqs = np.logspace(-3, np.log10(50.0), 600)
    w = 2.0 * np.pi * freqs / fs
    for a, col in zip(alphas, colors):
        H = a / (1.0 - (1.0 - a) * np.exp(-1j * w))
        mag_db = 20.0 * np.log10(np.abs(H) + 1e-12)
        fc = analysis["ema_iir_analysis"]["theoretical"][str(a)]["fc_hz_100hz"]
        tau_s = analysis["ema_iir_analysis"]["theoretical"][str(a)]["tau_sec_100hz"]
        ax.plot(freqs, mag_db, color=col, label=rf"$\alpha={a}$ ($\tau={tau_s:.2f}$ s, $f_c={fc:.3f}$ Hz)")
        ax.axvline(fc, color=col, linestyle="--", linewidth=0.75, alpha=0.65)
    ax.axhline(-3.0, color="gray", linestyle=":", linewidth=0.8)
    ax.set_xscale("log")
    ax.set_xlim(1e-3, 50.0)
    ax.set_ylim(-55, 4)
    ax.set_title(r"(a) Respons Magnitudo Filter IIR EMA ($f_s = 100$ Hz)")
    ax.set_xlabel("Frekuensi (Hz)")
    ax.set_ylabel(r"$|H_{\Delta}(e^{j\omega})|$ (dB)")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(loc="lower left", frameon=True, framealpha=0.92, fontsize=6.7)

    # Panel (b): Korelasi empiris fitur EMA terhadap Delta R tunak (13.910 sampel x 16 sensor)
    ax = axes[1]
    emp = analysis["ema_empirical"]["by_alpha"]
    x = np.arange(len(alphas))
    width = 0.25
    r_up = [emp[str(a)]["pearson_r_up_vs_dR_mean"] for a in alphas]
    r_up_std = [emp[str(a)]["pearson_r_up_vs_dR_std"] for a in alphas]
    r_log_up = [emp[str(a)]["log_r_up_vs_dR_mean"] for a in alphas]
    r_dn = [emp[str(a)]["pearson_r_down_vs_dR_mean"] for a in alphas]

    b1 = ax.bar(x - width, r_up, width, yerr=r_up_std, capsize=2.5, color="#1f5aa6", label=r"Pearson $r$ (EMA naik)")
    b2 = ax.bar(x, r_log_up, width, color="#2c8c4b", label=r"Log-$r$ (EMA naik)")
    b3 = ax.bar(x + width, r_dn, width, color="#e07a24", label=r"Pearson $r$ ($|\mathrm{EMA}|$ turun)")

    for bars in [b1, b2, b3]:
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2.0, h + 0.015, f"{h:.2f}",
                    ha="center", va="bottom", fontsize=6.5)

    ax.set_xticks(x)
    ax.set_xticklabels([r"$\alpha=0{,}001$" + "\n" + r"($\tau\approx 10$ s)",
                        r"$\alpha=0{,}01$" + "\n" + r"($\tau\approx 1$ s)",
                        r"$\alpha=0{,}1$" + "\n" + r"($\tau\approx 0{,}095$ s)"])
    ax.set_ylim(0, 1.32)
    ax.set_ylabel(r"Korelasi terhadap $\Delta R$ tunak")
    ax.set_title("(b) Kedekatan Fitur EMA dengan Nilai Tunak")
    ax.grid(True, axis="y")
    ax.legend(loc="upper right", frameon=True, framealpha=0.94, fontsize=6.8)

    out = FIG_DIR / "fig2_ema_iir_analysis.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"Generated {out}")


def make_fig3_rrmse_per_batch(bonus: dict):
    """Figur 3: Perbandingan RMSE Relatif per Batch untuk 6 Gas (Data-Only vs PINN)."""
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.35), sharex=True)
    fig.subplots_adjust(hspace=0.34, wspace=0.28)

    for idx, g in enumerate(range(1, 7)):
        ax = axes[idx // 3, idx % 3]
        g_en = GAS_MAP[g]
        g_id = GAS_MAP_ID[g]
        g_res = bonus["gases"][g_en]

        pb_data = g_res["models"]["data_only_mlp"]["per_batch"]
        pb_pinn = g_res["models"]["pinn_default"]["per_batch"]
        batches = sorted(int(k) for k in pb_pinn.keys())

        d_mean = np.array([pb_data[str(b)]["rel_rmse_mean"] for b in batches])
        d_std = np.array([pb_data[str(b)]["rel_rmse_std"] for b in batches])
        p_mean = np.array([pb_pinn[str(b)]["rel_rmse_mean"] for b in batches])
        p_std = np.array([pb_pinn[str(b)]["rel_rmse_std"] for b in batches])

        ax.axvspan(0.6, 2.4, color="#eef3fa", alpha=0.85, label="Latih (B1–2)" if idx == 0 else None)
        ax.plot(batches, d_mean, "o--", color="#c93b2b", markersize=3.5, label="Data-saja ($\\lambda=0$)")
        ax.fill_between(batches, np.maximum(d_mean - d_std, 0.01), d_mean + d_std, color="#c93b2b", alpha=0.14)

        ax.plot(batches, p_mean, "s-", color="#1f5aa6", markersize=3.5, label="PINN Decoder Fisika")
        ax.fill_between(batches, np.maximum(p_mean - p_std, 0.01), p_mean + p_std, color="#1f5aa6", alpha=0.18)

        # Tandai batch yang memburuk terhadap data-saja dengan segitiga kuning/oranye
        for b, dm, pm in zip(batches, d_mean, p_mean):
            if b >= 3 and pm > dm:
                ax.scatter([b], [pm], marker="^", s=34, color="#e07a24", zorder=5, edgecolors="black", linewidths=0.4)

        # Gunakan skala log jika data-only meledak > 3x PINN agar keduanya terbaca jernih
        max_val = float(max(np.max(d_mean), np.max(p_mean)))
        if max_val > 4.0:
            ax.set_yscale("log")
        ax.set_title(f"{g_id} ($n={g_res['n_total']}$)")
        ax.set_xticks([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
        if idx // 3 == 1:
            ax.set_xlabel("Batch")
        if idx % 3 == 0:
            ax.set_ylabel("RMSE Relatif (rRMSE)")
        ax.grid(True, which="both", alpha=0.25)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    # Tambahkan penanda batch memburuk ke legenda
    from matplotlib.lines import Line2D
    handles.append(Line2D([0], [0], marker="^", color="w", markerfacecolor="#e07a24",
                          markeredgecolor="black", markersize=6, label="Batch memburuk"))
    fig.legend(handles=handles, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.03), frameon=True)

    out = FIG_DIR / "fig3_rrmse_per_batch_6gas.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"Generated {out}")


def make_fig4_drift_and_beta(bonus: dict):
    """Figur 4: Evolusi Offset Drift delta_s(b) dan Parameter Hukum Pangkat beta_s."""
    fig, axes = plt.subplots(1, 2, figsize=(7.3, 2.75))
    fig.subplots_adjust(wspace=0.46)

    # Panel (a): Heatmap delta_s(b) untuk Etanol (16 sensor x 10 batch)
    ax = axes[0]
    delta_eth = np.array(bonus["gases"]["Ethanol"]["models"]["pinn_default"]["delta_table_mean"])  # (10, 16)
    vmax = float(np.max(np.abs(delta_eth)))
    im = ax.imshow(delta_eth.T, aspect="auto", cmap="RdBu_r", vmin=-vmax, vmax=vmax, origin="lower")
    ax.set_xticks(range(10))
    ax.set_xticklabels([str(b) for b in range(1, 11)])
    ax.set_yticks(range(0, 16, 2))
    ax.set_yticklabels([f"S{s+1}" for s in range(0, 16, 2)])
    ax.set_xlabel("Batch (B1 acuan: $\\delta_s(1)=0$)")
    ax.set_ylabel("Kanal Sensor MOX")
    ax.set_title(r"(a) Estimasi Offset Drift $\delta_s(b)$ – Etanol")
    cbar = fig.colorbar(im, ax=ax, fraction=0.048, pad=0.03)
    cbar.set_label(r"$\delta_s(b)$ (unit $\ln\Delta R$)", fontsize=7.5)

    # Panel (b): Eksponen hukum pangkat beta_s per sensor lintas 6 gas
    ax = axes[1]
    sensors = np.arange(1, 17)
    palette = ["#1f5aa6", "#d64531", "#2c8c4b", "#8a4baf", "#e07a24", "#1b8a8a"]
    for g, col in zip(range(1, 7), palette):
        beta = bonus["gases"][GAS_MAP[g]]["models"]["pinn_default"]["beta_s_mean"]
        ax.plot(sensors, beta, "o-", markersize=2.8, linewidth=1.1, color=col, label=GAS_MAP_ID[g])
    ax.set_xticks([1, 4, 8, 12, 16])
    ax.set_xticklabels(["S1", "S4", "S8", "S12", "S16"])
    ax.set_xlabel("Sensor MOX (4 tipe Figaro $\\times$ 4)")
    ax.set_ylabel(r"Eksponen Hukum Pangkat $\beta_s$")
    ax.set_title(r"(b) Identifikasi $\beta_s$ Lintas 6 Gas")
    ax.grid(True)
    ax.legend(loc="upper right", ncol=2, frameon=True, framealpha=0.92, fontsize=6.6)

    out = FIG_DIR / "fig4_drift_trajectories_beta.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"Generated {out}")


def make_fig5_ambiguity_failure(bonus: dict):
    """Figur 5: Dekomposisi Galat Drift (Ortogonal vs Sejajar beta) & Bukti Ambiguitas B.3."""
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.7))
    fig.subplots_adjust(wspace=0.30)

    # Panel (a): Rata-rata norma galat ortogonal vs sejajar per batch (lintas 6 gas)
    ax = axes[0]
    batches = list(range(1, 11))
    ortho_err_b, para_err_b = [], []
    for b in batches:
        oe, pe = [], []
        for g in range(1, 7):
            diag = bonus["gases"][GAS_MAP[g]]["failure_diagnosis_b3"]
            if str(b) in diag:
                oe.append(diag[str(b)]["err_ortho_norm"])
                pe.append(diag[str(b)]["err_parallel_norm"])
        ortho_err_b.append(float(np.mean(oe)))
        para_err_b.append(float(np.mean(pe)))

    x = np.arange(len(batches))
    w = 0.36
    ax.bar(x - w / 2, ortho_err_b, w, color="#2c8c4b", label=r"Galat ortogonal $\|\Delta\boldsymbol{\delta}_{\perp}\|$")
    ax.bar(x + w / 2, para_err_b, w, color="#c93b2b", label=r"Galat sejajar $\|\Delta\boldsymbol{\delta}_{\parallel}\|$ ($\parallel\boldsymbol{\beta}$)")
    ax.set_xticks(x)
    ax.set_xticklabels([f"B{b}" for b in batches])
    ax.set_xlabel("Batch")
    ax.set_ylabel(r"Norma Galat Drift Rata-Rata ($\ell_2$)")
    ax.set_title("(a) Dekomposisi Galat Estimasi Drift")
    ax.grid(True, axis="y")
    ax.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=6.8)

    # Panel (b): Scatter -Delta_kappa (ambiguitas sejajar) vs Bias prediksi ln(c_hat) - ln(c)
    ax = axes[1]
    neg_dkappa, bias_log, colors_pt, labels_annot = [], [], [], []
    palette = {1: "#1f5aa6", 2: "#d64531", 3: "#2c8c4b", 4: "#8a4baf", 5: "#e07a24", 6: "#1b8a8a"}
    for g in range(1, 7):
        diag = bonus["gases"][GAS_MAP[g]]["failure_diagnosis_b3"]
        xs, ys = [], []
        for b in range(3, 11):
            if str(b) not in diag:
                continue
            d = diag[str(b)]
            xs.append(-d["kappa_err"])
            ys.append(d["pinn_bias_log"])
            neg_dkappa.append(-d["kappa_err"])
            bias_log.append(d["pinn_bias_log"])
            if abs(d["pinn_bias_log"]) > 0.75:
                labels_annot.append((f"{GAS_MAP_ID[g][:3]}-B{b}", -d["kappa_err"], d["pinn_bias_log"]))
        ax.scatter(xs, ys, s=22, alpha=0.85, color=palette[g], edgecolors="white", linewidths=0.35, label=GAS_MAP_ID[g])

    neg_dkappa = np.array(neg_dkappa)
    bias_log = np.array(bias_log)
    r_corr = float(np.corrcoef(neg_dkappa, bias_log)[0, 1])
    lim = max(np.max(np.abs(neg_dkappa)), np.max(np.abs(bias_log))) * 1.1
    ax.plot([-lim, lim], [-lim, lim], "k--", linewidth=0.9, alpha=0.65, label=r"Garis identitas ($y=x$)")
    ax.axhline(0, color="gray", linewidth=0.5)
    ax.axvline(0, color="gray", linewidth=0.5)
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_xlabel(r"Bias Teoretis Ambiguitas $-\Delta\kappa_b$ (unit $\ln c$)")
    ax.set_ylabel(r"Bias Aktual Prediksi $\mathbb{E}[\ln\hat{c}-\ln c]$")
    ax.set_title(f"(b) Bukti Ambiguitas Kolinear ($r = {r_corr:.3f}$)")
    ax.grid(True)
    ax.legend(loc="upper left", ncol=2, frameon=True, framealpha=0.9, fontsize=6.3, handletextpad=0.2)

    out = FIG_DIR / "fig5_ambiguity_failure_analysis.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"Generated {out} (ambiguity correlation r={r_corr:.4f})")


def make_fig6_ablation(bonus: dict):
    """Figur 6: Perbandingan Ablasi Konfigurasi PINN vs Baseline Lintas 6 Gas (Batch Uji 3-10)."""
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.65))
    fig.subplots_adjust(wspace=0.32)

    # Kumpulkan ringkasan lintas 6 gas (termasuk Ridge 128)
    ridge_rrmse, ridge_lrmse = [], []
    for g in range(1, 7):
        rm = bonus["gases"][GAS_MAP[g]]["ridge_128_per_batch"]
        tb = [b for b in sorted(int(k) for k in rm.keys()) if b >= 3]
        ridge_rrmse.append(float(np.mean([rm[str(b)]["rel_rmse"] for b in tb])))
        ridge_lrmse.append(float(np.mean([rm[str(b)]["log_rmse"] for b in tb])))

    names = [
        "Data-Only\nMLP",
        "Ridge\n(128 fit.)",
        "PINN\n($\\lambda_s=0$)",
        "PINN\n($\\lambda_p=0.2$)",
        "PINN\n(Default)",
        "PINN\n($\\lambda_s=1.0$)",
    ]
    cfg_keys = ["data_only_mlp", None, "pinn_no_smooth", "pinn_low_phys", "pinn_default", "pinn_high_smooth"]
    s = bonus["summary_across_gases"]
    med_rrmse = [
        s["data_only_mlp"]["median_test_b3_10_rel_rmse"],
        float(np.median(ridge_rrmse)),
        s["pinn_no_smooth"]["median_test_b3_10_rel_rmse"],
        s["pinn_low_phys"]["median_test_b3_10_rel_rmse"],
        s["pinn_default"]["median_test_b3_10_rel_rmse"],
        s["pinn_high_smooth"]["median_test_b3_10_rel_rmse"],
    ]
    mean_lrmse = [
        s["data_only_mlp"]["mean_test_b3_10_log_rmse"],
        float(np.mean(ridge_lrmse)),
        s["pinn_no_smooth"]["mean_test_b3_10_log_rmse"],
        s["pinn_low_phys"]["mean_test_b3_10_log_rmse"],
        s["pinn_default"]["mean_test_b3_10_log_rmse"],
        s["pinn_high_smooth"]["mean_test_b3_10_log_rmse"],
    ]
    bar_colors = ["#c93b2b", "#8c564b", "#e07a24", "#4f81bd", "#1f5aa6", "#2c8c4b"]

    x = np.arange(len(names))
    ax = axes[0]
    bars = ax.bar(x, mean_lrmse, color=bar_colors, width=0.62)
    for bar, val in zip(bars, mean_lrmse):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 0.025, f"{val:.2f}", ha="center", va="bottom", fontsize=7.0)
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=6.9)
    ax.set_ylabel(r"Mean $\mathrm{RMSE}_{\ln c}$ (Batch Uji 3–10)")
    ax.set_title(r"(a) Ablasi $\mathrm{RMSE}_{\ln c}$ Lintas 6 Gas")
    ax.set_ylim(0, max(mean_lrmse) * 1.18)
    ax.grid(True, axis="y")

    ax = axes[1]
    bars2 = ax.bar(x, med_rrmse, color=bar_colors, width=0.62)
    ax.set_yscale("log")
    for bar, val in zip(bars2, med_rrmse):
        ax.text(bar.get_x() + bar.get_width() / 2, val * 1.14, f"{val:.2f}", ha="center", va="bottom", fontsize=7.0)
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=6.9)
    ax.set_ylabel("Median rRMSE (Batch Uji 3–10, skala log)")
    ax.set_title("(b) Ablasi Median rRMSE Lintas 6 Gas")
    ax.set_ylim(0.2, 70.0)
    ax.grid(True, which="both", axis="y", alpha=0.25)

    out = FIG_DIR / "fig6_ablation_summary.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"Generated {out}")


def main():
    data = load_uci270()
    with open(RES_DIR / "uci270_analysis.json", "r", encoding="utf-8") as fh:
        analysis = json.load(fh)
    with open(RES_DIR / "bonus_results.json", "r", encoding="utf-8") as fh:
        bonus = json.load(fh)

    make_fig1_drift_baseline(data, analysis)
    make_fig2_ema_iir(analysis)
    make_fig3_rrmse_per_batch(bonus)
    make_fig4_drift_and_beta(bonus)
    make_fig5_ambiguity_failure(bonus)
    make_fig6_ablation(bonus)


if __name__ == "__main__":
    main()

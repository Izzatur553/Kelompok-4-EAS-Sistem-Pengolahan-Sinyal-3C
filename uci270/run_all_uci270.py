"""
run_all_uci270.py - Skrip utama (1 perintah) untuk mereproduksi seluruh angka,
berkas JSON, 6 figur publikasi, dan laporan PDF pada Dataset UCI 270.

Cara pakai:
    # Jalankan seluruh pipeline dari awal (verifikasi -> B.1 -> B.2/B.3 -> figur -> ringkasan JSON -> PDF)
    python run_all_uci270.py

    # Jalankan tahapan tertentu saja:
    python run_all_uci270.py --step verify    # Verifikasi 13.910 x 128 & Tabel Vergara
    python run_all_uci270.py --step analysis  # B.1 filter IIR EMA, SciPy/SVD, baseline Gambar 5
    python run_all_uci270.py --step pinn      # B.2 & B.3 pelatihan PyTorch (6 gas x 5 config x 3 seed)
    python run_all_uci270.py --step figures   # Menghasilkan 6 figur (300 DPI)
    python run_all_uci270.py --step summary   # Mengekspor ringkasan JSON ringkas uci270_report_summary.json
    python run_all_uci270.py --step report    # Menyusun ulang Laporan PDF & LaTeX
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from eas_data import GAS_MAP, GAS_MAP_ID, load_uci270, verify_dataset

BASE_DIR = Path(__file__).resolve().parent
RES_DIR = BASE_DIR / "results"


def export_compact_summary_json() -> Path:
    """Menggabungkan seluruh angka laporan menjadi satu berkas JSON ringkas yang mudah dibaca."""
    with open(RES_DIR / "uci270_analysis.json", "r", encoding="utf-8") as f:
        analysis = json.load(f)
    with open(RES_DIR / "bonus_results.json", "r", encoding="utf-8") as f:
        bonus = json.load(f)

    ver = analysis["dataset_verification"]
    ema_t = analysis["ema_iir_analysis"]["theoretical"]
    ema_v = analysis["ema_iir_analysis"]["scipy_verification"]
    ema_e = analysis["ema_empirical"]["by_alpha"]
    fig5 = analysis["baseline_drift_fig5"]

    e_ort_all, e_par_all, neg_dk, bias_l = [], [], [], []
    per_gas_summary = {}
    for g in range(1, 7):
        g_en = GAS_MAP[g]
        g_id = GAS_MAP_ID[g]
        gr = bonus["gases"][g_en]
        md = gr["models"]["data_only_mlp"]
        mp = gr["models"]["pinn_default"]
        diag = gr["failure_diagnosis_b3"]
        worse = []
        for b in sorted(int(k) for k in diag):
            if b >= 3:
                d = diag[str(b)]
                e_ort_all.append(d["err_ortho_norm"])
                e_par_all.append(d["err_parallel_norm"])
                neg_dk.append(-d["kappa_err"])
                bias_l.append(d["pinn_bias_log"])
                if d["worsened_vs_data_only"]:
                    worse.append(b)
        per_gas_summary[g_en] = {
            "name_id": g_id,
            "n_total": gr["n_total"],
            "n_train_b12": gr["n_train_b12"],
            "n_val_b12": gr["n_val_b12"],
            "data_only_b3_10_rrmse_mean": round(md["test_b3_10_macro_rel_rmse_mean"], 4),
            "data_only_b3_10_rrmse_std": round(md["test_b3_10_macro_rel_rmse_std"], 4),
            "pinn_b3_10_rrmse_mean": round(mp["test_b3_10_macro_rel_rmse_mean"], 4),
            "pinn_b3_10_rrmse_std": round(mp["test_b3_10_macro_rel_rmse_std"], 4),
            "data_only_b3_10_log_rmse": round(md["test_b3_10_macro_log_rmse_mean"], 4),
            "pinn_b3_10_log_rmse": round(mp["test_b3_10_macro_log_rmse_mean"], 4),
            "worsened_batches_rrmse": worse,
        }

    compact = {
        "dataset": {
            "name": "UCI 270 - Gas Sensor Array Drift Dataset at Different Concentrations",
            "doi": "10.24432/C5MK6M",
            "n_samples": ver["n_samples"],
            "n_features": ver["n_features"],
            "missing_nan": ver["n_missing_nan"],
            "vergara_table_exact_match": ver["vergara_table_exact_match"],
            "delta_r_nonpositive_total": ver["delta_r_nonpositive_total"],
            "class_mapping": {
                str(g): {
                    "gas_id": ver["class_summary"][str(g)]["name_id"],
                    "total": ver["class_summary"][str(g)]["total"],
                    "conc_min_ppmv": ver["class_summary"][str(g)]["conc_min"],
                    "conc_max_ppmv": ver["class_summary"][str(g)]["conc_max"],
                }
                for g in range(1, 7)
            },
        },
        "part_b1_ema_iir": {
            a: {
                "tau_samples": round(ema_t[a]["tau_samples"], 2),
                "tau_sec_100hz": round(ema_t[a]["tau_sec_100hz"], 4),
                "fc_hz_100hz": round(ema_t[a]["fc_hz_100hz"], 4),
                "scipy_max_abs_err": ema_v[f"ema_alpha_{a}"]["max_abs_err"],
                "pearson_r_up_vs_dR": round(ema_e[a]["pearson_r_up_vs_dR_mean"], 4),
                "pearson_r_std": round(ema_e[a]["pearson_r_up_vs_dR_std"], 4),
                "median_ema_over_alpha_to_dR": round(ema_e[a]["median_ratio_ema_over_alpha_to_dR"], 4),
            }
            for a in ["0.001", "0.01", "0.1"]
        },
        "baseline_drift_fig5": {
            "svm_train_b1_acc_pct": {k: round(v, 2) for k, v in fig5["svm_accuracy_pct"]["train_batch_1"].items()},
            "svm_train_b12_acc_pct": {k: round(v, 2) for k, v in fig5["svm_accuracy_pct"]["train_batches_1_2"].items()},
            "pca_svd_max_err_vs_sklearn": fig5["pca_verification"]["max_abs_err_vs_sklearn"],
            "pca_explained_variance_ratio": [round(x, 4) for x in fig5["pca_verification"]["explained_variance_ratio"]],
        },
        "part_b2_b3_pinn": {
            "seeds": bonus["seeds"],
            "summary_across_6_gases_b3_10": {
                cfg: {
                    "mean_rrmse": round(v["mean_test_b3_10_rel_rmse"], 4),
                    "median_rrmse": round(v["median_test_b3_10_rel_rmse"], 4),
                    "mean_log_rmse": round(v["mean_test_b3_10_log_rmse"], 4),
                }
                for cfg, v in bonus["summary_across_gases"].items()
            },
            "per_gas_b3_10": per_gas_summary,
            "ambiguity_diagnosis_b3": {
                "mean_ortho_drift_err_norm": round(float(np.mean(e_ort_all)), 4),
                "mean_parallel_drift_err_norm": round(float(np.mean(e_par_all)), 4),
                "ratio_parallel_to_ortho": round(float(np.mean(e_par_all) / np.mean(e_ort_all)), 2),
                "corr_neg_delta_kappa_vs_bias_log": round(float(np.corrcoef(neg_dk, bias_l)[0, 1]), 4),
            },
        },
        "figures_generated": [
            "results/figures/fig1_drift_baseline.png",
            "results/figures/fig2_ema_iir_analysis.png",
            "results/figures/fig3_rrmse_per_batch_6gas.png",
            "results/figures/fig4_drift_trajectories_beta.png",
            "results/figures/fig5_ambiguity_failure_analysis.png",
            "results/figures/fig6_ablation_summary.png",
        ],
    }

    out_path = RES_DIR / "uci270_report_summary.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(compact, f, indent=2)
    print(f"Exported compact report summary JSON to {out_path}")
    return out_path


def main():
    parser = argparse.ArgumentParser(description="Pipeline lengkap EAS SPS - UCI 270")
    parser.add_argument(
        "--step",
        choices=["all", "verify", "analysis", "pinn", "figures", "summary", "report"],
        default="all",
        help="Tahap yang dijalankan (default: all)",
    )
    args = parser.parse_args()

    if args.step in ("all", "verify"):
        d = load_uci270()
        ok, rep = verify_dataset(d)
        print(f"[VERIFY] {rep['n_samples']} x {rep['n_features']} | Vergara match={ok} | dR<=0: {rep['delta_r_nonpositive_total']}")

    if args.step in ("all", "analysis"):
        import run_uci270_analysis
        run_uci270_analysis.main()

    if args.step in ("all", "pinn"):
        import run_uci270_pinn
        run_uci270_pinn.run_all_experiments()

    if args.step in ("all", "figures"):
        import generate_figures
        generate_figures.main()

    if args.step in ("all", "summary"):
        export_compact_summary_json()

    if args.step in ("all", "report"):
        import build_report
        build_report.main()


if __name__ == "__main__":
    main()

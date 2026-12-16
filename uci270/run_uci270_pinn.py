"""
run_uci270_pinn.py - Eksperimen Bagian Bonus B.2 dan B.3 pada UCI 270:
  - Pelatihan regresi ln(c) per gas dengan label HANYA dari batch 1-2
    (80% latih, 20% validasi per batch; tidak ada kebocoran label batch 3-10).
  - Batch 3-10 hanya memberikan fitur ln(Delta R_s) untuk decoder fisika:
        ln(Delta R_s) = alpha_s + delta_s(b) + beta_s * ln(c_hat)
    dengan delta_s(1) = 0 dan regularisasi kehalusan antar-batch.
  - Perbandingan:
      (1) Baseline data-saja (MLP PyTorch, lambda_phys = 0, delta = 0)
      (2) Baseline data-saja semua 128 fitur (Ridge di ruang ln c, dilatih batch 1-2)
      (3) Physics-Guided Drift PINN (lambda_phys > 0, lambda_smooth > 0)
      (4) Ablasi: tanpa regularisasi kehalusan (lambda_smooth = 0) & variasi lambda_phys
  - Dijalankan untuk 3 seed [2026, 2027, 2028] (rerata ± simpangan baku).
  - Analisis kegagalan per batch (B.3): dekomposisi drift sejajar vs ortogonal
    terhadap vektor sensitivitas beta untuk membuktikan ambiguitas drift-konsentrasi.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from eas_data import BATCH_MID_MONTH, GAS_MAP, GAS_MAP_ID, load_uci270
from eas_physics import PowerLawDriftPINN

SEEDS = [2026, 2027, 2028]
EPS_DR = 1.0  # Batas bawah Delta R positif (Ohm) untuk logaritma yang terdefinisi


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def fit_initial_power_law(
    log_dr: np.ndarray,
    valid_mask: np.ndarray,
    log_c: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Taksir awal alpha_s dan beta_s per sensor dari data latih batch 1-2 saja."""
    alpha_init = np.zeros(16, dtype=np.float32)
    beta_init = np.zeros(16, dtype=np.float32)
    for s in range(16):
        m = valid_mask[:, s] > 0.5
        if np.sum(m) >= 5 and np.std(log_c[m]) > 1e-6:
            slope, intercept = np.polyfit(log_c[m], log_dr[m, s], 1)
            alpha_init[s] = float(intercept)
            beta_init[s] = float(np.clip(slope, 0.05, 3.0))
        else:
            alpha_init[s] = float(np.mean(log_dr[:, s]))
            beta_init[s] = 0.5
    return alpha_init, beta_init


def split_train_val_batches12(
    batch: np.ndarray,
    val_frac: float = 0.2,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Memisahkan batch 1-2 menjadi 80% latih dan 20% validasi (20% terakhir di tiap batch 1 & 2)
    tanpa menyentuh batch 3-10.
    """
    n = len(batch)
    tr_mask = np.zeros(n, dtype=bool)
    val_mask = np.zeros(n, dtype=bool)
    for b in [1, 2]:
        idx = np.where(batch == b)[0]
        if len(idx) == 0:
            continue
        n_val = max(1, int(round(len(idx) * val_frac))) if len(idx) >= 5 else 0
        n_tr = len(idx) - n_val
        tr_mask[idx[:n_tr]] = True
        if n_val > 0:
            val_mask[idx[n_tr:]] = True
    return tr_mask, val_mask


def compute_batch_metrics(
    c_true: np.ndarray,
    log_c_pred: np.ndarray,
    batch: np.ndarray,
) -> dict[int, dict[str, float]]:
    """Hitung RMSE relatif, RMSE ln(c), NRMSE, RMSE ppmv, dan bias log per batch."""
    # Klip ekstrem untuk mencegah overflow exp() pada baseline data-saja yang kolaps
    log_c_pred_safe = np.clip(log_c_pred, -10.0, 15.0)
    c_pred = np.exp(log_c_pred_safe)
    log_c_true = np.log(c_true)

    out = {}
    for b in range(1, 11):
        m = batch == b
        nb = int(np.sum(m))
        if nb == 0:
            continue
        ct = c_true[m]
        cp = c_pred[m]
        lct = log_c_true[m]
        lcp = log_c_pred_safe[m]

        rel_err = (cp - ct) / ct
        rel_rmse = float(np.sqrt(np.mean(rel_err ** 2)))
        log_rmse = float(np.sqrt(np.mean((lcp - lct) ** 2)))
        rmse_ppm = float(np.sqrt(np.mean((cp - ct) ** 2)))
        nrmse = float(rmse_ppm / np.mean(ct))
        bias_log = float(np.mean(lcp - lct))
        ss_res = float(np.sum((lct - lcp) ** 2))
        ss_tot = float(np.sum((lct - np.mean(lct)) ** 2))
        r2_log = float(1.0 - ss_res / ss_tot) if ss_tot > 1e-8 else float("nan")

        out[b] = {
            "n": nb,
            "rel_rmse": rel_rmse,
            "log_rmse": log_rmse,
            "rmse_ppm": rmse_ppm,
            "nrmse": nrmse,
            "bias_log": bias_log,
            "r2_log": r2_log,
        }
    return out


def train_model_for_gas(
    log_dr: np.ndarray,
    valid_mask: np.ndarray,
    log_c: np.ndarray,
    batch: np.ndarray,
    tr_mask: np.ndarray,
    val_mask: np.ndarray,
    mode: str,
    seed: int,
    lambda_phys: float = 1.0,
    lambda_smooth: float = 0.25,
    epochs: int = 600,
    lr: float = 1e-2,
) -> dict:
    """
    Melatih satu model PyTorch (data_only atau pinn) pada satu gas dan satu seed.
    """
    set_seed(seed)

    # Normalisasi masukan HANYA dari data latih batch 1-2
    in_mean = np.mean(log_dr[tr_mask], axis=0).astype(np.float32)
    in_std = np.std(log_dr[tr_mask], axis=0).astype(np.float32)
    alpha_init, beta_init = fit_initial_power_law(
        log_dr[tr_mask], valid_mask[tr_mask], log_c[tr_mask]
    )

    model = PowerLawDriftPINN(
        n_sensors=16,
        n_batches=10,
        hidden_dim=48,
        in_mean=in_mean,
        in_std=in_std,
        init_alpha=alpha_init,
        init_beta=beta_init,
    )

    t_log_dr = torch.tensor(log_dr, dtype=torch.float32)
    t_valid = torch.tensor(valid_mask, dtype=torch.float32)
    t_log_c = torch.tensor(log_c, dtype=torch.float32)
    t_batch0 = torch.tensor(batch - 1, dtype=torch.long)
    t_tr = torch.tensor(tr_mask, dtype=torch.bool)
    t_val = torch.tensor(val_mask, dtype=torch.bool)

    if mode == "data_only":
        # Bekukan seluruh parameter fisika dan drift = 0
        model.alpha_s.requires_grad_(False)
        model.raw_beta_s.requires_grad_(False)
        model.delta_rest.requires_grad_(False)
        opt = torch.optim.Adam(model.encoder.parameters(), lr=lr, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

        best_val = float("inf")
        best_state = None
        for ep in range(epochs):
            model.train()
            opt.zero_grad()
            lc_hat, _, _ = model(t_log_dr[t_tr], t_batch0[t_tr], use_drift_correction=False)
            loss = torch.mean((lc_hat - t_log_c[t_tr]) ** 2)
            loss.backward()
            opt.step()
            scheduler.step()

            if (ep + 1) % 20 == 0 or ep == epochs - 1:
                model.eval()
                with torch.no_grad():
                    lc_val, _, _ = model(t_log_dr[t_val], t_batch0[t_val], use_drift_correction=False)
                    val_loss = float(torch.mean((lc_val - t_log_c[t_val]) ** 2).item())
                if val_loss < best_val:
                    best_val = val_loss
                    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

        if best_state is not None:
            model.load_state_dict(best_state)

        model.eval()
        with torch.no_grad():
            pred_all, _, _ = model(t_log_dr, t_batch0, use_drift_correction=False)
            pred_np = pred_all.numpy()

        return {
            "log_c_pred": pred_np,
            "val_mse_log_c": best_val,
            "alpha_s": model.alpha_s.detach().numpy().copy(),
            "beta_s": model.beta_s.detach().numpy().copy(),
            "delta_table": np.zeros((10, 16), dtype=np.float64),
        }

    # --- Mode PINN / Physics-Guided Decoder ---
    # Tahap 1 (warm-up 300 epoch): latih encoder + decoder pada batch 1-2 berlabel
    # agar kalibrasi hukum pangkat alpha_s, beta_s dan encoder terjangkar kuat.
    opt_warm = torch.optim.Adam(
        [
            {"params": model.encoder.parameters(), "lr": lr, "weight_decay": 1e-4},
            {"params": [model.alpha_s, model.raw_beta_s], "lr": lr},
            {"params": [model.delta_rest], "lr": lr},
        ]
    )
    m_b12 = t_tr | t_val
    for _ in range(150):
        model.train()
        opt_warm.zero_grad()
        lc_tr, ldr_tr, _ = model(t_log_dr[t_tr], t_batch0[t_tr], use_drift_correction=True)
        l_data = torch.mean((lc_tr - t_log_c[t_tr]) ** 2)
        res_tr = (t_log_dr[t_tr] - ldr_tr) ** 2
        l_phys_tr = torch.sum(res_tr * t_valid[t_tr]) / torch.clamp(torch.sum(t_valid[t_tr]), min=1.0)
        # Hanya penalti delta batch 2 terhadap batch 1 selama warm-up
        l_sm = model.smoothness_loss()
        loss = l_data + 0.5 * lambda_phys * l_phys_tr + lambda_smooth * l_sm
        loss.backward()
        opt_warm.step()

    # Tahap 2 (joint semi-supervised): latih pada label batch 1-2 (t_tr)
    # + fitur tanpa label seluruh batch 1-10 untuk decoder fisika & offset drift halus.
    # Catatan: sampel validasi batch 1-2 TIDAK pernah menyumbang label ke loss.
    opt_joint = torch.optim.Adam(
        [
            {"params": model.encoder.parameters(), "lr": lr * 0.5, "weight_decay": 1e-4},
            {"params": [model.alpha_s, model.raw_beta_s], "lr": lr * 0.3},
            {"params": [model.delta_rest], "lr": lr * 1.2},
        ]
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt_joint, T_max=epochs)

    # Bobot per-batch agar batch besar (mis. batch 10 n=600) tidak menenggelamkan batch kecil
    unique_b, counts_b = np.unique(batch, return_counts=True)
    b_weight_map = {int(b): 1.0 / float(cnt) for b, cnt in zip(unique_b, counts_b)}
    sample_weights = np.array([b_weight_map[int(b)] for b in batch], dtype=np.float32)
    sample_weights = sample_weights / np.mean(sample_weights)
    t_sw = torch.tensor(sample_weights, dtype=torch.float32).unsqueeze(-1)  # (N, 1)

    best_score = float("inf")
    best_state = None
    history = {"l_data": [], "l_phys": [], "l_smooth": [], "val_mse": []}

    for ep in range(epochs):
        model.train()
        opt_joint.zero_grad()

        lc_all, ldr_all, _ = model(t_log_dr, t_batch0, use_drift_correction=True)

        # 1. Rugi data HANYA pada data latih batch 1-2
        l_data = torch.mean((lc_all[t_tr] - t_log_c[t_tr]) ** 2)

        # 2. Rugi decoder fisika pada seluruh batch (batch 3-10 hanya fitur, tanpa label!)
        #    Menggunakan pembobotan seimbang per batch dan mask valid (Delta R > 1)
        sq_res = ((t_log_dr - ldr_all) ** 2) * t_valid * t_sw
        denom = torch.clamp(torch.sum(t_valid * t_sw), min=1.0)
        l_phys = torch.sum(sq_res) / denom

        # 3. Rugi kehalusan drift antar-batch
        l_smooth = model.smoothness_loss()

        loss = l_data + lambda_phys * l_phys + lambda_smooth * l_smooth
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        opt_joint.step()
        scheduler.step()

        if (ep + 1) % 30 == 0 or ep == epochs - 1:
            model.eval()
            with torch.no_grad():
                lc_eval, ldr_eval, _ = model(t_log_dr, t_batch0, use_drift_correction=True)
                val_mse = float(torch.mean((lc_eval[t_val] - t_log_c[t_val]) ** 2).item())
                phys_all = float(
                    (
                        torch.sum(((t_log_dr - ldr_eval) ** 2) * t_valid * t_sw)
                        / torch.clamp(torch.sum(t_valid * t_sw), min=1.0)
                    ).item()
                )
                sm_val = float(model.smoothness_loss().item())
            history["l_data"].append(float(l_data.item()))
            history["l_phys"].append(phys_all)
            history["l_smooth"].append(sm_val)
            history["val_mse"].append(val_mse)

            # Kriteria pemilihan model HANYA memakai validasi batch 1-2 + konsistensi fisika (tanpa label uji!)
            sel_score = val_mse + 0.25 * lambda_phys * phys_all + 0.25 * lambda_smooth * sm_val
            if ep >= 150 and sel_score < best_score:
                best_score = sel_score
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)

    model.eval()
    with torch.no_grad():
        pred_all, ldr_hat_all, _ = model(t_log_dr, t_batch0, use_drift_correction=True)
        pred_np = pred_all.numpy()
        phys_final = float(
            (
                torch.sum(((t_log_dr - ldr_hat_all) ** 2) * t_valid)
                / torch.clamp(torch.sum(t_valid), min=1.0)
            ).item()
        )
        val_final = float(torch.mean((pred_all[t_val] - t_log_c[t_val]) ** 2).item())

    return {
        "log_c_pred": pred_np,
        "val_mse_log_c": val_final,
        "phys_mse_final": phys_final,
        "alpha_s": model.alpha_s.detach().numpy().copy(),
        "beta_s": model.beta_s.detach().numpy().copy(),
        "delta_table": model.get_delta_table().detach().numpy().copy(),
        "history": history,
    }


def diagnose_drift_ambiguity(
    log_dr: np.ndarray,
    valid_mask: np.ndarray,
    log_c: np.ndarray,
    batch: np.ndarray,
    alpha_s: np.ndarray,
    beta_s: np.ndarray,
    delta_pinn: np.ndarray,
    pinn_metrics: dict[int, dict[str, float]],
    data_metrics: dict[int, dict[str, float]],
) -> dict[int, dict[str, float]]:
    """
    Analisis post-hoc B.3 (hanya untuk diagnosis ilmiah, tidak dipakai saat pelatihan):
    Menguraikan drift sesungguhnya delta_true(b) menjadi komponen SEJAJAR beta (ambiguitas
    tak teridentifikasi terhadap pergeseran konsentrasi) dan ORTOGONAL beta (teridentifikasi).
    """
    beta_norm_sq = float(np.dot(beta_s, beta_s))
    beta_unit = beta_s / np.sqrt(beta_norm_sq)

    m_b12 = np.isin(batch, [1, 2])
    mean_log_c_b12 = float(np.mean(log_c[m_b12]))

    diag = {}
    for b in range(1, 11):
        m = batch == b
        if np.sum(m) == 0:
            continue
        # Drift aktual rata-rata di batch b relatif terhadap (alpha_s, beta_s)
        res_mat = log_dr[m] - (alpha_s[None, :] + beta_s[None, :] * log_c[m, None])
        vm = valid_mask[m]
        delta_true_b = np.zeros(16, dtype=np.float64)
        for s in range(16):
            ms = vm[:, s] > 0.5
            if np.sum(ms) > 0:
                delta_true_b[s] = float(np.mean(res_mat[ms, s]))

        delta_est_b = delta_pinn[b - 1]
        err_vec = delta_est_b - delta_true_b

        # Proyeksi sejajar vektor beta: kappa = (delta . beta) / ||beta||^2
        # Catatan: kesalahan kappa_est - kappa_true menghasilkan bias -Delta_kappa pada ln(c_hat)!
        kappa_true = float(np.dot(delta_true_b, beta_s) / beta_norm_sq)
        kappa_est = float(np.dot(delta_est_b, beta_s) / beta_norm_sq)
        err_parallel_vec = (kappa_est - kappa_true) * beta_s
        err_ortho_vec = err_vec - err_parallel_vec

        true_parallel_norm = float(np.linalg.norm(kappa_true * beta_s))
        true_ortho_norm = float(np.linalg.norm(delta_true_b - kappa_true * beta_s))
        err_parallel_norm = float(np.linalg.norm(err_parallel_vec))
        err_ortho_norm = float(np.linalg.norm(err_ortho_vec))

        # Cek juga apakah slope beta_s(b) berubah pada batch b (drift non-aditif)
        slopes_b = []
        for s in range(16):
            ms = (vm[:, s] > 0.5)
            if np.sum(ms) >= 8 and np.std(log_c[m][ms]) > 0.1:
                sl, _ = np.polyfit(log_c[m][ms], log_dr[m][ms, s], 1)
                slopes_b.append(float(sl))
        mean_slope_b = float(np.mean(slopes_b)) if slopes_b else float("nan")

        diag[b] = {
            "n": int(np.sum(m)),
            "delta_true_norm": float(np.linalg.norm(delta_true_b)),
            "delta_true_parallel_norm": true_parallel_norm,
            "delta_true_ortho_norm": true_ortho_norm,
            "kappa_true": kappa_true,
            "kappa_est": kappa_est,
            "kappa_err": float(kappa_est - kappa_true),
            "err_parallel_norm": err_parallel_norm,
            "err_ortho_norm": err_ortho_norm,
            "mean_log_c_shift_vs_b12": float(np.mean(log_c[m]) - mean_log_c_b12),
            "mean_beta_empirical": mean_slope_b,
            "mean_beta_model": float(np.mean(beta_s)),
            "pinn_rel_rmse": pinn_metrics[b]["rel_rmse"],
            "data_rel_rmse": data_metrics[b]["rel_rmse"],
            "pinn_log_rmse": pinn_metrics[b]["log_rmse"],
            "data_log_rmse": data_metrics[b]["log_rmse"],
            "pinn_bias_log": pinn_metrics[b]["bias_log"],
            "worsened_vs_data_only": bool(pinn_metrics[b]["rel_rmse"] > data_metrics[b]["rel_rmse"]),
        }
    return diag


def run_all_experiments():
    torch.set_num_threads(2)
    t0 = time.time()
    data = load_uci270()
    X_all = data["X"]
    dr_all = data["delta_r"]
    gas_all = data["gas"]
    conc_all = data["conc"]
    batch_all = data["batch"]

    out_dir = Path(__file__).resolve().parent / "results"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Konfigurasi eksperimen utama & ablasi
    configs = {
        "data_only_mlp": {"mode": "data_only", "lambda_phys": 0.0, "lambda_smooth": 0.0},
        "pinn_default": {"mode": "pinn", "lambda_phys": 1.0, "lambda_smooth": 0.25},
        "pinn_no_smooth": {"mode": "pinn", "lambda_phys": 1.0, "lambda_smooth": 0.0},
        "pinn_high_smooth": {"mode": "pinn", "lambda_phys": 1.0, "lambda_smooth": 1.0},
        "pinn_low_phys": {"mode": "pinn", "lambda_phys": 0.2, "lambda_smooth": 0.25},
    }

    full_results = {
        "seeds": SEEDS,
        "configs": configs,
        "gases": {},
        "summary_across_gases": {},
    }

    for g in range(1, 7):
        g_en = GAS_MAP[g]
        g_id = GAS_MAP_ID[g]
        mg = gas_all == g

        X_g = X_all[mg]
        dr_g = dr_all[mg]
        c_g = conc_all[mg]
        b_g = batch_all[mg]
        log_c_g = np.log(c_g)

        valid_mask = (dr_g > EPS_DR).astype(np.float32)
        # Untuk fitur masukan pada entri <= 1.0, pakai median sensor positif dari batch 1-2
        log_dr_g = np.zeros_like(dr_g, dtype=np.float32)
        tr_mask, val_mask = split_train_val_batches12(b_g, val_frac=0.2)
        for s in range(16):
            pos_tr = tr_mask & (dr_g[:, s] > EPS_DR)
            fill_val = float(np.median(np.log(dr_g[pos_tr, s]))) if np.any(pos_tr) else 5.0
            pos_s = dr_g[:, s] > EPS_DR
            log_dr_g[pos_s, s] = np.log(dr_g[pos_s, s]).astype(np.float32)
            log_dr_g[~pos_s, s] = fill_val

        # Baseline tambahan: Ridge 128 fitur di ruang ln(c) dilatih pada batch 1-2
        scaler_128 = StandardScaler()
        X_tr128 = scaler_128.fit_transform(X_g[tr_mask])
        X_all128 = scaler_128.transform(X_g)
        ridge = Ridge(alpha=10.0)
        ridge.fit(X_tr128, log_c_g[tr_mask])
        pred_ridge = ridge.predict(X_all128)
        ridge_metrics = compute_batch_metrics(c_g, pred_ridge, b_g)

        gas_res = {
            "gas_id": g,
            "name_en": g_en,
            "name_id": g_id,
            "n_total": int(np.sum(mg)),
            "n_train_b12": int(np.sum(tr_mask)),
            "n_val_b12": int(np.sum(val_mask)),
            "ridge_128_per_batch": ridge_metrics,
            "models": {},
        }

        seed_outputs = {}
        for cfg_name, cfg in configs.items():
            per_seed_metrics = []
            per_seed_runs = []
            for sd in SEEDS:
                run = train_model_for_gas(
                    log_dr=log_dr_g,
                    valid_mask=valid_mask,
                    log_c=log_c_g,
                    batch=b_g,
                    tr_mask=tr_mask,
                    val_mask=val_mask,
                    mode=cfg["mode"],
                    seed=sd,
                    lambda_phys=cfg["lambda_phys"],
                    lambda_smooth=cfg["lambda_smooth"],
                )
                bm = compute_batch_metrics(c_g, run["log_c_pred"], b_g)
                per_seed_metrics.append(bm)
                per_seed_runs.append(run)

            seed_outputs[cfg_name] = (per_seed_metrics, per_seed_runs)

            # Agregasi rerata ± simpangan baku antar 3 seed per batch
            batches_present = sorted(per_seed_metrics[0].keys())
            agg_per_batch = {}
            for b in batches_present:
                agg_per_batch[b] = {"n": per_seed_metrics[0][b]["n"]}
                for k in ["rel_rmse", "log_rmse", "rmse_ppm", "nrmse", "bias_log", "r2_log"]:
                    vals = [m[b][k] for m in per_seed_metrics if not np.isnan(m[b][k])]
                    if len(vals) > 0:
                        agg_per_batch[b][f"{k}_mean"] = float(np.mean(vals))
                        agg_per_batch[b][f"{k}_std"] = float(np.std(vals))
                    else:
                        agg_per_batch[b][f"{k}_mean"] = None
                        agg_per_batch[b][f"{k}_std"] = None

            # Ringkasan pada batch uji (batch 3..10 yang tersedia)
            test_batches = [b for b in batches_present if b >= 3]
            mean_test_rel_rmse_seeds = [
                float(np.mean([m[b]["rel_rmse"] for b in test_batches])) for m in per_seed_metrics
            ]
            mean_test_log_rmse_seeds = [
                float(np.mean([m[b]["log_rmse"] for b in test_batches])) for m in per_seed_metrics
            ]

            # Simpan rata-rata parameter fisika dan tabel drift untuk seed utama (2026) & mean
            delta_mean = np.mean([r["delta_table"] for r in per_seed_runs], axis=0)
            alpha_mean = np.mean([r["alpha_s"] for r in per_seed_runs], axis=0)
            beta_mean = np.mean([r["beta_s"] for r in per_seed_runs], axis=0)

            gas_res["models"][cfg_name] = {
                "per_batch": agg_per_batch,
                "test_b3_10_macro_rel_rmse_mean": float(np.mean(mean_test_rel_rmse_seeds)),
                "test_b3_10_macro_rel_rmse_std": float(np.std(mean_test_rel_rmse_seeds)),
                "test_b3_10_macro_log_rmse_mean": float(np.mean(mean_test_log_rmse_seeds)),
                "test_b3_10_macro_log_rmse_std": float(np.std(mean_test_log_rmse_seeds)),
                "val_b12_mse_mean": float(np.mean([r["val_mse_log_c"] for r in per_seed_runs])),
                "alpha_s_mean": [float(x) for x in alpha_mean],
                "beta_s_mean": [float(x) for x in beta_mean],
                "delta_table_mean": [[float(v) for v in row] for row in delta_mean],
            }

        # Analisis kegagalan & ambiguitas drift-konsentrasi (B.3) untuk pinn_default (seed 2026 & mean)
        pinn_m0 = seed_outputs["pinn_default"][0][0]
        pinn_r0 = seed_outputs["pinn_default"][1][0]
        data_m0 = seed_outputs["data_only_mlp"][0][0]
        # Pakai rata-rata per batch dari 3 seed untuk perbandingan adil
        pinn_mean_m = {
            b: {
                "rel_rmse": gas_res["models"]["pinn_default"]["per_batch"][b]["rel_rmse_mean"],
                "log_rmse": gas_res["models"]["pinn_default"]["per_batch"][b]["log_rmse_mean"],
                "bias_log": gas_res["models"]["pinn_default"]["per_batch"][b]["bias_log_mean"],
            }
            for b in gas_res["models"]["pinn_default"]["per_batch"]
        }
        data_mean_m = {
            b: {
                "rel_rmse": gas_res["models"]["data_only_mlp"]["per_batch"][b]["rel_rmse_mean"],
                "log_rmse": gas_res["models"]["data_only_mlp"]["per_batch"][b]["log_rmse_mean"],
                "bias_log": gas_res["models"]["data_only_mlp"]["per_batch"][b]["bias_log_mean"],
            }
            for b in gas_res["models"]["data_only_mlp"]["per_batch"]
        }
        diag = diagnose_drift_ambiguity(
            log_dr=log_dr_g,
            valid_mask=valid_mask,
            log_c=log_c_g,
            batch=b_g,
            alpha_s=np.array(gas_res["models"]["pinn_default"]["alpha_s_mean"]),
            beta_s=np.array(gas_res["models"]["pinn_default"]["beta_s_mean"]),
            delta_pinn=np.array(gas_res["models"]["pinn_default"]["delta_table_mean"]),
            pinn_metrics=pinn_mean_m,
            data_metrics=data_mean_m,
        )
        gas_res["failure_diagnosis_b3"] = diag
        full_results["gases"][g_en] = gas_res

        # Cetak ringkasan per gas
        d_rel = gas_res["models"]["data_only_mlp"]["test_b3_10_macro_rel_rmse_mean"]
        d_rel_s = gas_res["models"]["data_only_mlp"]["test_b3_10_macro_rel_rmse_std"]
        p_rel = gas_res["models"]["pinn_default"]["test_b3_10_macro_rel_rmse_mean"]
        p_rel_s = gas_res["models"]["pinn_default"]["test_b3_10_macro_rel_rmse_std"]
        d_log = gas_res["models"]["data_only_mlp"]["test_b3_10_macro_log_rmse_mean"]
        p_log = gas_res["models"]["pinn_default"]["test_b3_10_macro_log_rmse_mean"]
        worsened_bs = [b for b, inf in diag.items() if b >= 3 and inf["worsened_vs_data_only"]]
        print(
            f"[{g_id:12s}] Test B3-10 rRMSE: Data={d_rel:.3f}±{d_rel_s:.3f} -> PINN={p_rel:.3f}±{p_rel_s:.3f} "
            f"| log-RMSE: Data={d_log:.3f} -> PINN={p_log:.3f} | Worsened batches: {worsened_bs}",
            flush=True,
        )

    # Ringkasan lintas 6 gas untuk setiap konfigurasi
    for cfg_name in configs:
        rel_all = [
            full_results["gases"][GAS_MAP[g]]["models"][cfg_name]["test_b3_10_macro_rel_rmse_mean"]
            for g in range(1, 7)
        ]
        log_all = [
            full_results["gases"][GAS_MAP[g]]["models"][cfg_name]["test_b3_10_macro_log_rmse_mean"]
            for g in range(1, 7)
        ]
        full_results["summary_across_gases"][cfg_name] = {
            "mean_test_b3_10_rel_rmse": float(np.mean(rel_all)),
            "median_test_b3_10_rel_rmse": float(np.median(rel_all)),
            "mean_test_b3_10_log_rmse": float(np.mean(log_all)),
            "median_test_b3_10_log_rmse": float(np.median(log_all)),
        }

    elapsed = time.time() - t0
    full_results["runtime_seconds"] = float(elapsed)

    out_path = out_dir / "bonus_results.json"
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(full_results, fh, indent=2)

    print(f"\n=== RINGKASAN LINTAS 6 GAS (Batch Uji 3-10, 3 Seed) ({elapsed:.1f} s) ===")
    for cfg_name, s in full_results["summary_across_gases"].items():
        print(
            f"  {cfg_name:18s}: Mean rRMSE={s['mean_test_b3_10_rel_rmse']:.4f} "
            f"(Med={s['median_test_b3_10_rel_rmse']:.4f}) | "
            f"Mean log-RMSE={s['mean_test_b3_10_log_rmse']:.4f}"
        )
    print(f"Saved results to {out_path}")


if __name__ == "__main__":
    run_all_experiments()

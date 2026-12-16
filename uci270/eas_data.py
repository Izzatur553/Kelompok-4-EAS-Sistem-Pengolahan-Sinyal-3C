"""
eas_data.py - Pembaca dan verifikator dataset UCI 270
(Gas Sensor Array Drift Dataset at Different Concentrations).

Format berkas batch1.dat .. batch10.dat:
    <class_id>;<concentration_ppmv> 1:<f1> 2:<f2> ... 128:<f128>

Setiap sampel memiliki 16 sensor x 8 fitur = 128 fitur:
    Untuk sensor s in {0..15} (indeks basis-0):
      idx 8*s + 0 : Delta R (perubahan resistansi tunak)
      idx 8*s + 1 : |Delta R| ternormalisasi (R_max / R_0)
      idx 8*s + 2 : EMA naik alpha = 0.001
      idx 8*s + 3 : EMA naik alpha = 0.01
      idx 8*s + 4 : EMA naik alpha = 0.1
      idx 8*s + 5 : EMA turun alpha = 0.001
      idx 8*s + 6 : EMA turun alpha = 0.01
      idx 8*s + 7 : EMA turun alpha = 0.1
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, Tuple

import numpy as np

# Pemetaan kelas yang diverifikasi terhadap Tabel Vergara dkk. (2012) [5]
GAS_MAP: Dict[int, str] = {
    1: "Ethanol",
    2: "Ethylene",
    3: "Ammonia",
    4: "Acetaldehyde",
    5: "Acetone",
    6: "Toluene",
}

GAS_MAP_ID: Dict[int, str] = {
    1: "Etanol",
    2: "Etilena",
    3: "Amonia",
    4: "Asetaldehida",
    5: "Aseton",
    6: "Toluena",
}

# Rentang bulan akuisisi per batch menurut Vergara dkk. (2012) [5]
BATCH_MONTHS: Dict[int, str] = {
    1: "1-2",
    2: "3-10",
    3: "11-13",
    4: "14-15",
    5: "16",
    6: "17-20",
    7: "21",
    8: "22-23",
    9: "24, 30",
    10: "36",
}

BATCH_MID_MONTH: Dict[int, float] = {
    1: 1.5,
    2: 6.5,
    3: 12.0,
    4: 14.5,
    5: 16.0,
    6: 18.5,
    7: 21.0,
    8: 22.5,
    9: 27.0,
    10: 36.0,
}

# Jumlah sampel per batch dan gas dari Tabel 2 artikel Vergara dkk. (2012) [5]
VERGARA_TABLE_COUNTS: Dict[int, list[int]] = {
    1: [90, 98, 83, 30, 70, 74],
    2: [164, 334, 100, 109, 532, 5],
    3: [365, 490, 216, 240, 275, 0],
    4: [64, 43, 12, 30, 12, 0],
    5: [28, 40, 20, 46, 63, 0],
    6: [514, 574, 110, 29, 606, 467],
    7: [649, 662, 360, 744, 630, 568],
    8: [30, 30, 40, 33, 143, 18],
    9: [61, 55, 100, 75, 78, 101],
    10: [600, 600, 600, 600, 600, 600],
}


def resolve_uci270_dir(data_dir: str | Path | None = None) -> Path:
    if data_dir is not None:
        return Path(data_dir)
    env_dir = os.environ.get("EAS_DATA")
    if env_dir:
        candidate = Path(env_dir) / "uci270"
        if candidate.exists():
            return candidate
        if (Path(env_dir) / "batch1.dat").exists():
            return Path(env_dir)
    local = Path(__file__).resolve().parent / "data" / "uci270"
    if local.exists():
        return local
    raise FileNotFoundError(
        "Direktori UCI 270 tidak ditemukan. Set EAS_DATA atau letakkan batchK.dat di data/uci270/."
    )


def load_uci270(
    data_dir: str | Path | None = None,
) -> Dict[str, np.ndarray]:
    """Membaca seluruh 10 berkas batchK.dat UCI 270."""
    root = resolve_uci270_dir(data_dir)
    X_list, y_gas_list, conc_list, batch_list = [], [], [], []

    for b in range(1, 11):
        fpath = root / f"batch{b}.dat"
        if not fpath.exists():
            raise FileNotFoundError(f"Berkas tidak ditemukan: {fpath}")
        with open(fpath, "r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                parts = line.split()
                label_tok = parts[0]
                if ";" in label_tok:
                    cls_str, conc_str = label_tok.split(";", 1)
                    cls_id = int(cls_str)
                    conc_val = float(conc_str)
                else:
                    cls_id = int(label_tok)
                    conc_val = np.nan

                row = np.zeros(128, dtype=np.float64)
                for tok in parts[1:]:
                    idx_s, val_s = tok.split(":", 1)
                    row[int(idx_s) - 1] = float(val_s)

                X_list.append(row)
                y_gas_list.append(cls_id)
                conc_list.append(conc_val)
                batch_list.append(b)

    X = np.asarray(X_list, dtype=np.float64)
    y_gas = np.asarray(y_gas_list, dtype=np.int64)
    conc = np.asarray(conc_list, dtype=np.float64)
    batch = np.asarray(batch_list, dtype=np.int64)

    return {
        "X": X,
        "gas": y_gas,
        "conc": conc,
        "batch": batch,
        "delta_r": X[:, 0::8],  # (N, 16)
        "norm_dr": X[:, 1::8],  # (N, 16)
        "ema_up": np.stack([X[:, 2::8], X[:, 3::8], X[:, 4::8]], axis=-1),  # (N, 16, 3)
        "ema_down": np.stack([X[:, 5::8], X[:, 6::8], X[:, 7::8]], axis=-1),  # (N, 16, 3)
    }


def verify_dataset(data: Dict[str, np.ndarray]) -> Tuple[bool, Dict]:
    """Memverifikasi jumlah sampel, fitur, rentang konsentrasi, dan kecocokan tabel Vergara."""
    X = data["X"]
    gas = data["gas"]
    conc = data["conc"]
    batch = data["batch"]
    dr = data["delta_r"]

    counts_per_batch = {}
    vergara_exact_match = True
    for b in range(1, 11):
        row = [int(np.sum((batch == b) & (gas == g))) for g in range(1, 7)]
        counts_per_batch[b] = row
        if row != VERGARA_TABLE_COUNTS[b]:
            vergara_exact_match = False

    class_summary = {}
    for g in range(1, 7):
        m = gas == g
        c_g = conc[m]
        batches_present = sorted(set(batch[m].tolist()))
        class_summary[g] = {
            "name_en": GAS_MAP[g],
            "name_id": GAS_MAP_ID[g],
            "total": int(np.sum(m)),
            "conc_min": float(np.min(c_g)),
            "conc_max": float(np.max(c_g)),
            "conc_median": float(np.median(c_g)),
            "unique_conc_count": int(len(np.unique(np.round(c_g, 4)))),
            "batches_present": batches_present,
        }

    dr_nonpos_total = int(np.sum(dr <= 0))
    dr_nonpos_per_sensor = [int(np.sum(dr[:, s] <= 0)) for s in range(16)]

    report = {
        "n_samples": int(X.shape[0]),
        "n_features": int(X.shape[1]),
        "n_missing_nan": int(np.isnan(X).sum() + np.isnan(conc).sum()),
        "n_inf": int(np.isinf(X).sum()),
        "vergara_table_exact_match": vergara_exact_match,
        "counts_per_batch": counts_per_batch,
        "class_summary": class_summary,
        "delta_r_nonpositive_total": dr_nonpos_total,
        "delta_r_nonpositive_per_sensor": dr_nonpos_per_sensor,
    }
    return vergara_exact_match, report


if __name__ == "__main__":
    d = load_uci270()
    ok, rep = verify_dataset(d)
    print(f"UCI 270 loaded: {rep['n_samples']} samples x {rep['n_features']} features")
    print(f"Missing/NaN: {rep['n_missing_nan']}, Inf: {rep['n_inf']}")
    print(f"Vergara et al. (2012) Table 2 exact match: {ok}")
    print(f"Delta R <= 0 total entries (out of {rep['n_samples']*16}): {rep['delta_r_nonpositive_total']}")
    print("\nClass mapping & concentration ranges:")
    for g, info in rep["class_summary"].items():
        print(
            f"  Code {g} ({info['name_id']:12s}): n={info['total']:4d}, "
            f"conc=[{info['conc_min']:.2f}, {info['conc_max']:.2f}] ppmv "
            f"({info['unique_conc_count']} levels), batches={info['batches_present']}"
        )

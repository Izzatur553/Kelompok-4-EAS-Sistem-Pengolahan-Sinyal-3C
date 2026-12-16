# EAS Sistem Pengolahan Sinyal – Dataset UCI 270 (Drift 36 Bulan)

Implementasi kode, analisis sinyal filter IIR EMA, serta model *Physics-Informed Neural Network* (PINN) / regresi konsentrasi berpandu hukum pangkat dengan kompensasi *drift* untuk dataset **UCI 270** (*Gas Sensor Array Drift Dataset at Different Concentrations*, `doi:10.24432/C5MK6M`).

## Struktur Berkas

- `data/uci270/` – Berkas asli `batch1.dat` hingga `batch10.dat` (format libsvm, 13.910 sampel × 128 fitur).
- `eas_data.py` – Pembaca dataset UCI 270 dan verifikasi struktur/pemetaan kelas terhadap Tabel 2 Vergara dkk. (2012).
- `eas_physics.py` – Implementasi mandiri filter IIR EMA orde-1 (`ema_iir_filter`, `ema_tau`) dan model PyTorch `PowerLawDriftPINN` (decoder fisika $\ln \Delta R_s = \alpha_s + \delta_s(b) + \beta_s \ln \hat{c}$ dengan batch 1 sebagai acuan dan regularisasi kehalusan antar-batch).
- `run_uci270_analysis.py` – Verifikasi metadata, analisis filter IIR EMA (Bagian B.1) + verifikasi SciPy, audit nilai $\Delta R \le 0$, dan reproduksi karakterisasi *drift* (Gambar 5: SVM 6-gas, pergeseran hukum pangkat, dan PCA mandiri via SVD).
- `run_uci270_pinn.py` – Pelatihan & evaluasi regresi $\ln c$ per gas (Bagian B.2 & B.3) pada 3 seed (`2026, 2027, 2028`), perbandingan dengan *baseline* data-saja, ablasi bobot fisika/kehalusan, dan diagnosis kegagalan per batch (dekomposisi *drift* sejajar vs ortogonal terhadap $\boldsymbol{\beta}$).
- `generate_figures.py` – Menghasilkan seluruh figur publikasi (300 DPI) dari hasil eksperimen.
- `build_report.py` – Menyusun laporan format IEEE dua kolom (`Laporan_EAS_SPS_UCI270.pdf` dan sumber LaTeX `Laporan_EAS_SPS_UCI270.tex`).
- `results/` – Berkas hasil JSON (`uci270_analysis.json`, `bonus_results.json`) dan figur PNG.

## Cara Menjalankan Ulang (Reproduksi Penuh)

```bash
pip install -r requirements.txt

# 1. Verifikasi dataset UCI 270 & pemetaan kelas
python eas_data.py

# 2. Analisis filter IIR EMA (B.1), verifikasi SciPy/SVD, dan baseline drift (Gambar 5)
python run_uci270_analysis.py

# 3. Pelatihan PINN decoder hukum pangkat + drift halus (B.2 & B.3, 3 seed)
python run_uci270_pinn.py

# 4. Generate seluruh figur publikasi
python generate_figures.py
```

Seluruh angka di laporan dan berkas JSON dihasilkan secara deterministik (`SEED = 2026, 2027, 2028`) dari eksekusi skrip di atas.

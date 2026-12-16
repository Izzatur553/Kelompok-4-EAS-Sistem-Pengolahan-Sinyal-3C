# Paket Pengumpulan EAS Sistem Pengolahan Sinyal (Ganjil 2026/2027)
**Kelompok 4 — Departemen Teknik Instrumentasi, Fakultas Vokasi, Institut Teknologi Sepuluh Nopember (ITS)**

Anggota Kelompok:
1. Muhammad Izzatur Rahim Suwaryo (NRP: 2042241112)
2. Hageng Priyambada Alim (NRP: 2042251089)
3. Hafidzan Yaafi Az Zaahir (NRP: 2042251062)

Dosen Pengampu: Ahmad Radhy, S.Si., M.Si.

---

## Struktur Berkas

```
submission_eas_sps_kelompok4/
├── README.md
├── requirements.txt
├── laporan_final_kelompok4_eas_sps.pdf   # Laporan akhir (8 halaman, format IEEE 2 kolom)
├── laporan_final_kelompok4_eas_sps.tex   # Sumber LaTeX laporan akhir
├── figures/                              # Gambar laporan untuk kompilasi LaTeX
├── results/                              # Ringkasan berkas JSON sesuai skema Lampiran A
│   ├── part1_metrics_uci322.json
│   ├── part1_metrics_uci308.json
│   ├── part2_metrics.json
│   ├── part3_results.json
│   ├── part4_results.json
│   └── bonus_results.json
├── uci322/                               # Bagian 1.1–1.5, Bagian 2 (P1), Bagian 3 (P2)
├── uci308/                               # Bagian 1.6, Bagian 4 (P3)
├── uci270/                               # Bagian Bonus (Drift 36 Bulan)
└── dashboard/                            # Dashboard interaktif Python + Rust (PyO3) + Gnuplot
```

---

## Instalasi Dependensi & Pengaturan Dataset

```bash
pip install -r requirements.txt
export EAS_DATA=/path/ke/data   # berisi folder uci322/, uci308/, uci270/
```

---

## Satu Perintah Reproduksi per Bagian

### 1. Bagian 1.1–1.5, Bagian 2 (P1), dan Bagian 3 (P2) — UCI 322
```bash
cd uci322
python eas_data.py && python eas_pinn.py --part 2 && python eas_pinn.py --part 3
```
(Tambahkan `--gas methane` pada `eas_pinn.py` untuk mereproduksi rekaman etilena–metana.)

### 2. Bagian 1.6 & Bagian 4 (P3) — UCI 308
```bash
cd uci308
python scripts/part1_uci308.py && python scripts/part4_pinn_uci308.py
```

### 3. Bagian Bonus (B.1–B.3) — UCI 270
```bash
cd uci270
python run_all_uci270.py
```

### 4. Dashboard Interaktif (Python + Rust + Gnuplot)
```bash
cd dashboard
python server.py
```
Buka `http://127.0.0.1:8501` di peramban (atau klik dua kali `dashboard/JALANKAN_DASHBOARD.bat` di Windows).

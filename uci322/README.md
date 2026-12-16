# EAS SPS 2026/2027 — UCI 322
Paket eksperimen Bagian 1.1–1.5 (CO dan metana), P1/P2 (CO dan metana).
Bagian 1.6 dan 4 memerlukan UCI 308; bonus memerlukan UCI 270.
Kit starter asli tidak diberikan, sehingga tanda tangan fungsi dibuat dari deskripsi PDF
dan kompatibilitas dengan autograder belum dapat dijamin.

## Jalankan di Windows PowerShell atau terminal
Python >=3.10, PyTorch >=2.2.
```
python -m pip install -r requirements.txt
python eas_data.py --zip "gas+sensor+array+under+dynamic+gas+mixtures.zip"
python eas_pinn.py --part 2 --epochs 120
python eas_pinn.py --part 3 --steps 160
```
Simpan ZIP dataset di folder ini atau ganti path dengan lokasi aslinya. Dataset mentah tidak disertakan ulang.
Cache 1 Hz, grafik, tabel CSV, model P1 dan metrik JSON telah disertakan.
Bagian 2–3 dapat dijalankan langsung menggunakan cache tersebut.
Angka dapat sedikit berubah antar platform PyTorch/BLAS.

## Keputusan implementasi
- Grid integer centisecond; rata-rata sensor pada timestamp duplikat, interpolasi linear untuk sensor;
  zero-order hold untuk set point. Sensor nonpositif setelah warm-up dibuang; CO CH2 dibuang eksplisit.
- FIR Hamming 201 tap, cutoff 4 dan 0.4 Hz, padding refleksi. PSD Hann 16384, overlap 50%,
  segmen 14000–15200 s. SciPy signal digunakan sebagai pembanding.
- Step fit: grid tau 2–120 s, delay 0–30 s, segmen 75 s dengan sebelum/sesudah >=75 s,
  fit R2 >=0.6 dan amplitudo ln G >=0.015. Nilai batas pencarian bukan identifikasi pasti.
- P1: transport delay diasumsikan 0 s, bukan diukur. Chamber tau=12 s, normalisasi gas CO [600,20], metana [300,20],
  log konduktansi dicenter menggunakan bagian training. Adam 120 iterasi, 32 jendela per iterasi.
  Model dipilih dengan MSE validasi. Euler dengan tau>=2 s. R2 train meliputi validation.
- P2: H=15 (31 s), MLP 64/32, Softplus, Adam 160 iterasi, batch 256, SG 21.
  Blok label 200 s pada training, validasi penuh terpisah untuk pemilihan model.
  Fraksi aktual dilaporkan pada JSON. 3 seed (2026,2027,2028).
  Target konsentrasi chamber adalah hasil model dari set point, bukan pengukuran independen.
  Estimator offline, memakai jendela terpusat. Residual test tidak digunakan untuk training/tuning;
  baseline fisika menggunakan residual test tanpa label untuk inversi.
- FIR dilakukan sebelum pemisahan waktu, sehingga data sensor pada tepi split dapat dipengaruhi
  sampel sekitar +/-11 s; label uji tidak digunakan untuk melatih model. Untuk evaluasi kausal ketat,
  gunakan filter kausal atau guard band.
- Bagian 1 step-fit memakai semua rekaman pasca warm-up untuk analisis deskriptif, bukan untuk training P1.
- Hasil P1/P2 merupakan eksperimen awal dengan anggaran iterasi terbatas, bukan bukti konvergensi.
  P1/P2 CO dan metana dijalankan terpisah. Hasil CO ada di results/; metana di results/methane/. Urutan gas pada array JSON adalah [CO, C2H4] atau [CH4, C2H4]. CH2 metana dipertahankan walaupun R2 uji rendah.
- P2 physics_only adalah minimisasi residual tak berbobot per titik menggunakan Adam 250 iterasi.
- Kode dibuat dengan bantuan ChatGPT; kelompok wajib menelaah, menguji ulang, dan mendeklarasikan penggunaan AI.
- Laporan LaTeX merupakan draf parsial, bukan laporan final; ikuti ketentuan integritas akademik.

## Ekstensi metana
```
python eas_pinn.py --dataset methane --part 2 --epochs 120
python eas_pinn.py --dataset methane --part 3 --steps 160
python summarize.py
```
Eksperimen metana selesai dengan 45 konfigurasi-seed P2 dan empat konfigurasi P1. Model P1 tersimpan; P2 menghasilkan metrik dan grafik, tetapi bobot jaringan P2 tidak disimpan oleh skrip saat ini. Laporan dibatasi pada UCI 322 sesuai arahan pengguna; bagian 1.6, 4, dan bonus di luar cakupan, bukan dianggap terpenuhi.

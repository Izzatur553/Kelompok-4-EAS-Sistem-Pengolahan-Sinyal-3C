# Dashboard EAS Sistem Pengolahan Sinyal — Kelompok 4 (ITS)

Dashboard interaktif berbasis **Python**, **Rust (`PyO3`)**, dan **Gnuplot** untuk ketiga dataset UCI (**UCI 322**, **UCI 308**, dan **UCI 270**).

## Cara Paling Mudah Menjalankan (Tanpa Install Streamlit)
1. Pastikan **Python** dan **Gnuplot** terpasang di sistem (`winget install Gnuplot.gnuplot` di Windows, `sudo apt install gnuplot` di Ubuntu, atau `brew install gnuplot` di macOS).
2. *(Opsional, untuk mengaktifkan backend Rust)*:
   ```bash
   pip install maturin
   cd rust_core
   maturin develop --release
   cd ..
   ```
3. Jalankan dashboard:
   - **Windows:** klik dua kali **`JALANKAN_DASHBOARD.bat`**, atau jalankan `python server.py` di terminal.
   - **Linux/macOS:** jalankan `python3 server.py`.
   Browser akan terbuka otomatis ke `http://127.0.0.1:8501`.

*(Opsional: jika ingin memakai antarmuka Streamlit, tersedia juga `app.py` dengan `python -m streamlit run app.py`.)*

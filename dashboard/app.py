"""Dashboard Interaktif EAS Sistem Pengolahan Sinyal (Kelompok 4)
Basis Komputasi: Rust (PyO3) + Python Fallback
Antarmuka: Streamlit | Visualisasi Grafik: Gnuplot"""

import pandas as pd
import streamlit as st

from data_store import (
    DATASET_SUMMARY,
    UCI270_ABLATION,
    UCI270_EMA_EMPIRICAL,
    UCI270_RESULTS,
    UCI308_CV,
    UCI308_R2,
    UCI308_SENSORS,
    UCI308_TAU,
    UCI322_P1_ABLATION,
    UCI322_P1_CH4,
    UCI322_P1_CO,
    UCI322_P2_GRID,
    UCI322_STEP_CO,
)
from dsp_backend import backend_status, ema_parameters
from gnuplot_engine import (
    plot_uci270_ema_sim,
    plot_uci270_rrmse_comparison,
    plot_uci308_freq_validation,
    plot_uci308_tau_stability,
    plot_uci322_p1_r2,
    plot_uci322_p2_lambda,
)

st.set_page_config(
    page_title="Dashboard EAS SPS — Kelompok 4 (ITS)",
    page_icon="📊",
    layout="wide",
)

# Sidebar Identitas & Status Backend
with st.sidebar:
    st.title("Kelompok 4 — EAS SPS")
    st.caption("Departemen Teknik Instrumentasi, Fakultas Vokasi, ITS")
    st.markdown(
        """
**Anggota:**
1. Muhammad Izzatur Rahim Suwaryo (`2042241112`)
2. Hageng Priyambada Alim (`2042251089`)
3. Hafidzan Yaafi Az Zaahir (`2042251062`)

**Dosen Pengampu:**  
Ahmad Radhy, S.Si., M.Si.
"""
    )
    st.divider()
    st.subheader("Status Backend & Grafik")
    st.info(f"**Komputasi:** {backend_status()}")
    st.success("**Visualisasi:** Gnuplot (`pngcairo`)")

st.title("Dashboard Pemodelan PINN Larik Sensor Gas (UCI 322, UCI 308, UCI 270)")
st.markdown(
    "Dashboard terpadu untuk memantau hasil prapemrosesan sinyal mandiri, pemodelan "
    "*Physics-Informed Neural Network* (PINN), dan analisis keterbatasan pada tiga dataset UCI."
)

tab_overview, tab_322, tab_308, tab_270 = st.tabs(
    [
        "1. Ringkasan Eksekutif",
        "2. UCI 322 (DSP, P1 & P2)",
        "3. UCI 308 (Bagian 1.6 & P3)",
        "4. UCI 270 (Bonus Drift)",
    ]
)

# ---------------------------------------------------------
# TAB 1: RINGKASAN EKSEKUTIF
# ---------------------------------------------------------
with tab_overview:
    st.subheader("Metrik Utama Lintas Tiga Dataset")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("UCI 322 P1 (Median R² Uji)", "0,8113 (CO)", "0,9146 (CH4)")
    c2.metric("UCI 322 P2 (Label 3%)", "111,85 ppm (CO)", "38,50 ppm (CH4)")
    c3.metric("UCI 308 P3 (FourierNet)", "R² >= 0,9998", "CV tau = 2,95%")
    c4.metric("UCI 270 Bonus (Batch 3-10)", "rRMSE = 0,612", "-41,8% vs Data-Saja")

    st.subheader("Audit Struktur & Kualitas Data")
    st.dataframe(pd.DataFrame(DATASET_SUMMARY), use_container_width=True, hide_index=True)

# ---------------------------------------------------------
# TAB 2: UCI 322
# ---------------------------------------------------------
with tab_322:
    st.subheader("Identifikasi Sistem P1 & Masalah Balik P2 (UCI 322)")
    col_a, col_b = st.columns(2)
    with col_a:
        rec_choice = st.radio("Pilih Rekaman UCI 322 (P1):", ["CO", "CH4"], horizontal=True)
        img_p1 = plot_uci322_p1_r2(rec_choice)
        st.image(img_p1, use_container_width=True)
        st.caption(
            "Pada rekaman CO, kanal 9, 10, dan 13 mencatat R² uji negatif akibat drift; "
            "pada CH4, kanal 2 bernilai -9,389 sedangkan median sensor lain mencapai 0,9146."
        )
    with col_b:
        gas_choice = st.selectbox(
            "Pilih Target Gas P2 (Grid 15 Konfigurasi):",
            ["CO (ppm)", "C2H4 pada CO (ppm)", "CH4 (ppm)", "C2H4 pada CH4 (ppm)"],
        )
        img_p2 = plot_uci322_p2_lambda(gas_choice)
        st.image(img_p2, use_container_width=True)
        st.caption(
            "Regularisasi fisika (lambda = 0,01–0,1) paling membantu saat label pelatihan sangat terbatas (3%)."
        )

    st.markdown("#### Tabel Ablasi P1 & Grid Lengkap P2")
    t1, t2 = st.columns([1, 2])
    with t1:
        st.dataframe(pd.DataFrame(UCI322_P1_ABLATION), use_container_width=True, hide_index=True)
        st.dataframe(pd.DataFrame(UCI322_STEP_CO), use_container_width=True, hide_index=True)
    with t2:
        df_p2 = pd.DataFrame(
            [
                {
                    "Fraksi": r[0],
                    "Lambda": r[1],
                    "CO (ppm)": f"{r[2]:.2f} ± {r[3]:.2f}",
                    "C2H4 [CO] (ppm)": f"{r[4]:.2f} ± {r[5]:.2f}",
                    "CH4 (ppm)": f"{r[6]:.2f} ± {r[7]:.2f}",
                    "C2H4 [CH4] (ppm)": f"{r[8]:.2f} ± {r[9]:.2f}",
                }
                for r in UCI322_P2_GRID
            ]
        )
        st.dataframe(df_p2, use_container_width=True, hide_index=True)

# ---------------------------------------------------------
# TAB 3: UCI 308
# ---------------------------------------------------------
with tab_308:
    st.subheader("PINN Waktu-Kontinu (FourierNet) & Validasi Frekuensi (UCI 308)")
    sample_choice = st.selectbox("Pilih Sampel Kelas UCI 308:", ["eth-1", "ace-1", "ace-0.3-eth-0.1"])
    st.info(
        f"**Sampel `{sample_choice}`** — Mean R² = **{UCI308_R2[sample_choice]:.4f}**, "
        f"Rerata tau_i = **{sum(UCI308_TAU[sample_choice])/16:.2f} s**, "
        "Frekuensi napas fb = **0,0769 Hz**."
    )

    c_freq, c_tau = st.columns(2)
    with c_freq:
        img_freq = plot_uci308_freq_validation(sample_choice)
        st.image(img_freq, use_container_width=True)
        st.caption(
            "Validasi domain frekuensi dihitung melalui backend Rust/NumPy: "
            "S6 dan S7 lebih tinggi karena merupakan sensor tercepat."
        )
    with c_tau:
        img_tau = plot_uci308_tau_stability()
        st.image(img_tau, use_container_width=True)
        st.caption("Kestabilan konstanta waktu tau_i lintas 3 kelas mencapai rerata CV = 2,95%.")

    df_308 = pd.DataFrame(
        {
            "Sensor": UCI308_SENSORS,
            "eth-1 (s)": UCI308_TAU["eth-1"],
            "ace-1 (s)": UCI308_TAU["ace-1"],
            "ace-0.3-eth-0.1 (s)": UCI308_TAU["ace-0.3-eth-0.1"],
            "CV (%)": UCI308_CV,
        }
    )
    st.dataframe(df_308, use_container_width=True, hide_index=True)

# ---------------------------------------------------------
# TAB 4: UCI 270
# ---------------------------------------------------------
with tab_270:
    st.subheader("Filter IIR EMA & Regresi Berpandu Hukum Pangkat (UCI 270)")
    alpha_choice = st.select_slider("Pilih Parameter Filter IIR EMA (alpha @100 Hz):", options=[0.001, 0.01, 0.1], value=0.001)
    tau_samp, tau_s, fc_hz = ema_parameters(alpha_choice, fs=100.0)
    emp = UCI270_EMA_EMPIRICAL[alpha_choice]

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Konstanta Waktu (sampel)", f"{tau_samp:.2f}")
    m2.metric("Konstanta Waktu (detik)", f"{tau_s:.4f} s")
    m3.metric("Frekuensi Potong (-3 dB)", f"{fc_hz:.4f} Hz")
    m4.metric("Korelasi Pearson vs dR Tunak", f"{emp['pearson_r']:.4f} ± {emp['sd']:.3f}")

    c_ema, c_rrmse = st.columns(2)
    with c_ema:
        img_ema = plot_uci270_ema_sim(alpha_choice)
        st.image(img_ema, use_container_width=True)
    with c_rrmse:
        img_rrmse = plot_uci270_rrmse_comparison()
        st.image(img_rrmse, use_container_width=True)

    st.markdown("#### Kinerja Lintas 6 Gas & Ablasi (Batch Uji 3–10)")
    u1, u2 = st.columns([3, 2])
    with u1:
        st.dataframe(pd.DataFrame(UCI270_RESULTS), use_container_width=True, hide_index=True)
    with u2:
        st.dataframe(pd.DataFrame(UCI270_ABLATION), use_container_width=True, hide_index=True)

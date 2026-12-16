"""Server Dashboard Lokal Tanpa Dependensi Eksternal (Python stdlib + Rust PyO3 + Gnuplot).
Cukup jalankan: python server.py (atau klik ganda JALANKAN_DASHBOARD.bat di Windows)."""

import json
import threading
import urllib.parse
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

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
    UCI322_P2_GRID,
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

HOST = "127.0.0.1"
PORT = 8501

HTML_PAGE = """<!DOCTYPE html>
<html lang="id">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Dashboard EAS SPS — Kelompok 4 (Python + Rust + Gnuplot)</title>
<style>
  :root { --blue: #0c3e76; --bg: #f4f6f9; --card: #ffffff; --border: #dce2ea; --text: #1f2937; }
  * { box-sizing: border-box; font-family: 'Segoe UI', system-ui, -apple-system, sans-serif; }
  body { margin: 0; background: var(--bg); color: var(--text); }
  header { background: var(--blue); color: white; padding: 18px 28px; display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 12px; }
  header h1 { margin: 0; font-size: 20px; }
  header p { margin: 4px 0 0; font-size: 13px; opacity: 0.9; }
  .badge { background: rgba(255,255,255,0.16); padding: 6px 12px; border-radius: 6px; font-size: 12px; }
  .container { max-width: 1280px; margin: 20px auto; padding: 0 20px; }
  .tabs { display: flex; gap: 8px; flex-wrap: wrap; margin-bottom: 18px; }
  .tab-btn { padding: 10px 18px; border: 1px solid var(--border); background: var(--card); border-radius: 8px; cursor: pointer; font-weight: 600; color: var(--text); }
  .tab-btn.active { background: var(--blue); color: white; border-color: var(--blue); }
  .panel { display: none; }
  .panel.active { display: block; }
  .kpi-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 14px; margin-bottom: 18px; }
  .card { background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 16px; box-shadow: 0 1px 3px rgba(0,0,0,0.04); }
  .kpi-label { font-size: 12px; color: #6b7280; text-transform: uppercase; letter-spacing: 0.4px; }
  .kpi-val { font-size: 22px; font-weight: 700; color: var(--blue); margin: 6px 0 2px; }
  .kpi-sub { font-size: 13px; color: #059669; font-weight: 600; }
  .two-col { display: grid; grid-template-columns: repeat(auto-fit, minmax(460px, 1fr)); gap: 16px; margin-bottom: 16px; }
  .three-col { display: grid; grid-template-columns: repeat(auto-fit, minmax(320px, 1fr)); gap: 14px; margin-bottom: 16px; }
  .controls { display: flex; gap: 12px; align-items: center; margin-bottom: 10px; flex-wrap: wrap; }
  select { padding: 7px 12px; border-radius: 6px; border: 1px solid var(--border); font-size: 14px; background: white; }
  img.chart { width: 100%; border-radius: 6px; border: 1px solid #eef2f7; }
  table { width: 100%; border-collapse: collapse; font-size: 13px; margin-top: 8px; }
  th, td { border-bottom: 1px solid var(--border); padding: 8px 10px; text-align: left; }
  th { background: #f8fafc; color: var(--blue); font-weight: 600; }
  .caption { font-size: 12.5px; color: #4b5563; margin-top: 8px; line-height: 1.45; }
</style>
</head>
<body>
<header>
  <div>
    <h1>Dashboard EAS Sistem Pengolahan Sinyal — Kelompok 4 (ITS)</h1>
    <p>Muhammad Izzatur Rahim Suwaryo (2042241112) | Hageng Priyambada Alim (2042251089) | Hafidzan Yaafi Az Zaahir (2042251062) — Dosen: Ahmad Radhy, S.Si., M.Si.</p>
  </div>
  <div class="badge" id="backend-badge">Memuat status backend...</div>
</header>

<div class="container">
  <div class="tabs">
    <button class="tab-btn active" onclick="showTab('tab1', this)">1. Ringkasan Eksekutif</button>
    <button class="tab-btn" onclick="showTab('tab2', this)">2. UCI 322 (DSP, P1 &amp; P2)</button>
    <button class="tab-btn" onclick="showTab('tab3', this)">3. UCI 308 (Bagian 1.6 &amp; P3)</button>
    <button class="tab-btn" onclick="showTab('tab4', this)">4. UCI 270 (Bonus Drift)</button>
  </div>

  <!-- TAB 1 -->
  <div id="tab1" class="panel active">
    <div class="kpi-grid">
      <div class="card"><div class="kpi-label">UCI 322 P1 (Median R² Uji)</div><div class="kpi-val">0,8113 (CO)</div><div class="kpi-sub">0,9146 (Metana)</div></div>
      <div class="card"><div class="kpi-label">UCI 322 P2 (Label 3%)</div><div class="kpi-val">111,85 ppm</div><div class="kpi-sub">CH4 turun ke 38,50 ppm</div></div>
      <div class="card"><div class="kpi-label">UCI 308 P3 (FourierNet)</div><div class="kpi-val">R² &ge; 0,9998</div><div class="kpi-sub">CV tau_i = 2,95%</div></div>
      <div class="card"><div class="kpi-label">UCI 270 Bonus (Batch 3–10)</div><div class="kpi-val">rRMSE = 0,612</div><div class="kpi-sub">-41,8% vs Data-Saja</div></div>
    </div>
    <div class="card">
      <h3 style="margin-top:0">Audit Struktur &amp; Kualitas Ketiga Dataset</h3>
      <table id="tbl-summary"></table>
    </div>
  </div>

  <!-- TAB 2 -->
  <div id="tab2" class="panel">
    <div class="two-col">
      <div class="card">
        <div class="controls">
          <strong>P1 (Rekaman):</strong>
          <select id="sel-322-p1" onchange="refresh322P1()">
            <option value="CO">CO (15 kanal)</option>
            <option value="CH4">CH4 / Metana (16 kanal)</option>
          </select>
        </div>
        <img id="img-322-p1" class="chart" src="/api/plot?type=322_p1&rec=CO">
        <div class="caption">Grafik dirender langsung oleh Gnuplot. Pada CO, CH9, CH10, dan CH13 bernilai negatif akibat drift; pada CH4, CH2 bernilai -9,389 sedangkan median kanal lain 0,9146.</div>
      </div>
      <div class="card">
        <div class="controls">
          <strong>P2 (Target Gas):</strong>
          <select id="sel-322-p2" onchange="refresh322P2()">
            <option value="CO (ppm)">CO (ppm)</option>
            <option value="C2H4 pada CO (ppm)">C2H4 pada CO (ppm)</option>
            <option value="CH4 (ppm)">CH4 (ppm)</option>
            <option value="C2H4 pada CH4 (ppm)">C2H4 pada CH4 (ppm)</option>
          </select>
        </div>
        <img id="img-322-p2" class="chart" src="/api/plot?type=322_p2&gas=CO%20(ppm)">
        <div class="caption">Regularisasi fisika (&lambda; = 0,01–0,1) paling efektif menurunkan RMSE ketika fraksi label pelatihan sangat terbatas (3%).</div>
      </div>
    </div>
    <div class="two-col">
      <div class="card"><h3 style="margin-top:0">Ablasi P1 (Rerata R² Uji)</h3><table id="tbl-322-abl"></table></div>
      <div class="card"><h3 style="margin-top:0">Grid Lengkap 15 Konfigurasi P2</h3><table id="tbl-322-p2"></table></div>
    </div>

    <div class="card" style="margin-bottom:16px">
      <h3 style="margin-top:0">Galeri Visual Lengkap UCI 322 (Prapemrosesan, P1 &amp; P2)</h3>
      <div class="three-col">
        <div><img class="chart" src="/assets/report_figs/uci322-000.png"><div class="caption"><b>PSD Welch 100 Hz:</b> 99% daya di bawah 0,043 Hz; puncak interferensi 39,97 Hz.</div></div>
        <div><img class="chart" src="/assets/report_figs/uci322-002.png"><div class="caption"><b>Filter FIR Anti-Aliasing 2 Tahap:</b> Redaman pita henti -52,42 dB (100&rarr;10&rarr;1 Hz).</div></div>
        <div><img class="chart" src="/assets/report_figs/uci322-004.png"><div class="caption"><b>Fit Respons Tangga Orde-1:</b> Pemulihan (&tau;&minus;) lebih lambat daripada naik (&tau;+).</div></div>
      </div>
      <div class="two-col">
        <div><img class="chart" src="/assets/report_figs/uci322-006.png"><div class="caption"><b>Simulasi P1 vs Pengukuran (CO):</b> 1000 s awal rentang uji.</div></div>
        <div><img class="chart" src="/assets/report_figs/uci322-012.png"><div class="caption"><b>Simulasi P1 vs Pengukuran (Metana):</b> 1000 s awal rentang uji.</div></div>
      </div>
      <div class="two-col">
        <div><img class="chart" src="/assets/report_figs/uci322-008.png"><div class="caption"><b>Heatmap RMSE P2 (CO):</b> Grid fraksi label &times; &lambda;.</div></div>
        <div><img class="chart" src="/assets/report_figs/uci322-010.png"><div class="caption"><b>Estimasi 1200 s P2 (CO):</b> Prediksi vs target pada data uji.</div></div>
        <div><img class="chart" src="/assets/report_figs/uci322-014.png"><div class="caption"><b>Heatmap RMSE P2 (Metana):</b> Grid fraksi label &times; &lambda;.</div></div>
        <div><img class="chart" src="/assets/report_figs/uci322-016.png"><div class="caption"><b>Estimasi 1200 s P2 (Metana):</b> Prediksi vs target pada data uji.</div></div>
      </div>
    </div>
  </div>

  <!-- TAB 3 -->
  <div id="tab3" class="panel">
    <div class="card" style="margin-bottom:16px">
      <div class="controls">
        <strong>Pilih Sampel UCI 308:</strong>
        <select id="sel-308" onchange="refresh308()">
          <option value="eth-1">eth-1 (Etanol 1%)</option>
          <option value="ace-1">ace-1 (Aseton 1%)</option>
          <option value="ace-0.3-eth-0.1">ace-0.3-eth-0.1 (Campuran)</option>
        </select>
        <span id="info-308" style="font-size:14px;font-weight:600;color:#0c3e76;"></span>
      </div>
    </div>
    <div class="two-col">
      <div class="card">
        <img id="img-308-freq" class="chart" src="/api/plot?type=308_freq&sample=eth-1">
        <div class="caption">Rasio teori orde-1 dihitung melalui backend Rust/Python; S6 &amp; S7 lebih tinggi karena merupakan sensor tercepat.</div>
      </div>
      <div class="card">
        <img class="chart" src="/api/plot?type=308_tau">
        <div class="caption">Kestabilan konstanta waktu &tau;_i lintas 3 kelas mencapai rata-rata CV = 2,95%.</div>
      </div>
    </div>
    <div class="card"><h3 style="margin-top:0">Konstanta Waktu &tau;_i (detik) &amp; CV (%) pada 16 Sensor</h3><table id="tbl-308"></table></div>

    <div class="card" style="margin-top:16px">
      <h3 style="margin-top:0">Galeri Visual Lengkap UCI 308 (GNU Plot — Bagian 1.6 &amp; Bagian 4)</h3>
      <div class="three-col">
        <div><img class="chart" src="/assets/report_figs/fig1_uci308_dft_spectrum.png"><div class="caption"><b>Spektrum DFT (eth-1):</b> Mendeteksi fb = 0,0769 Hz beserta harmonik 2fb &amp; 3fb.</div></div>
        <div><img class="chart" src="/assets/report_figs/fig2_antialias_fir_decimation.png"><div class="caption"><b>FIR 101-tap &amp; Desimasi 25&rarr;5 Hz:</b> Redaman -57,10 dB di atas 2,5 Hz.</div></div>
        <div><img class="chart" src="/assets/report_figs/fig3_butterworth_alf_ahf.png"><div class="caption"><b>Butterworth Orde-3 &amp; Alf:</b> Rekonstruksi 13 siklus berkorelasi r = 0,9488.</div></div>
        <div><img class="chart" src="/assets/report_figs/fig4_pinn_u_and_fit.png"><div class="caption"><b>PINN u(t) &amp; Kecocokan Sensor:</b> R² = 0,9999 pada eth-1.</div></div>
        <div><img class="chart" src="/assets/report_figs/fig5_pinn_freq_validation.png"><div class="caption"><b>Validasi Domain Frekuensi:</b> Rasio DFT terukur vs teori orde-1.</div></div>
        <div><img class="chart" src="/assets/report_figs/fig6_tau_stability.png"><div class="caption"><b>Stabilitas &tau;_i &amp; Uji &tau;_min:</b> Rerata CV = 2,95% lintas 3 kelas.</div></div>
      </div>
    </div>
  </div>

  <!-- TAB 4 -->
  <div id="tab4" class="panel">
    <div class="card" style="margin-bottom:16px">
      <div class="controls">
        <strong>Parameter Filter IIR EMA (&alpha; @100 Hz):</strong>
        <select id="sel-270-alpha" onchange="refresh270()">
          <option value="0.001">0,001 (Integrasi 10 s)</option>
          <option value="0.01">0,01 (Integrasi 1 s)</option>
          <option value="0.1">0,1 (Cepat 0,095 s)</option>
        </select>
        <span id="info-270" style="font-size:14px;font-weight:600;color:#0c3e76;"></span>
      </div>
    </div>
    <div class="two-col">
      <div class="card"><img id="img-270-ema" class="chart" src="/api/plot?type=270_ema&alpha=0.001"></div>
      <div class="card"><img class="chart" src="/api/plot?type=270_rrmse"></div>
    </div>
    <div class="two-col">
      <div class="card"><h3 style="margin-top:0">Kinerja Lintas 6 Gas (Batch 3–10)</h3><table id="tbl-270-res"></table></div>
      <div class="card"><h3 style="margin-top:0">Studi Ablasi Bobot Fisika &amp; Kehalusan</h3><table id="tbl-270-abl"></table></div>
    </div>

    <div class="card">
      <h3 style="margin-top:0">Galeri Visual Lengkap UCI 270 (Karakterisasi Drift, IIR EMA &amp; Analisis Kegagalan)</h3>
      <div class="three-col">
        <div><img class="chart" src="/assets/report_figs/uci270-000.png"><div class="caption"><b>Karakterisasi Drift 36 Bulan:</b> Degradasi SVM, pergeseran hukum pangkat, &amp; PCA.</div></div>
        <div><img class="chart" src="/assets/report_figs/uci270-001.png"><div class="caption"><b>Filter IIR EMA (B.1):</b> &alpha; = 0,001 berkorelasi r = 0,9334 dengan &Delta;R tunak.</div></div>
        <div><img class="chart" src="/assets/report_figs/uci270-002.png"><div class="caption"><b>rRMSE per Batch (B1–B10):</b> Perbandingan Data-Saja vs PINN pada 6 gas.</div></div>
        <div><img class="chart" src="/assets/report_figs/uci270-003.png"><div class="caption"><b>Parameter Fisika PINN:</b> Peta panas &delta;_s(b) &amp; profil periodik &beta;_s.</div></div>
        <div><img class="chart" src="/assets/report_figs/uci270-004.png"><div class="caption"><b>Studi Ablasi:</b> Perbandingan varian &lambda;_p dan &lambda;_s vs MLP &amp; Ridge.</div></div>
        <div><img class="chart" src="/assets/report_figs/uci270-005.png"><div class="caption"><b>Ambiguitas Kolinear (B.3):</b> Galat sejajar 2,31&times; ortogonal (r = 0,9984).</div></div>
      </div>
    </div>
  </div>
</div>

<script>
function showTab(id, btn) {
  document.querySelectorAll('.panel').forEach(p => p.classList.remove('active'));
  document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
  document.getElementById(id).classList.add('active');
  btn.classList.add('active');
}
function renderTable(elId, cols, rows) {
  const el = document.getElementById(elId);
  let h = '<thead><tr>' + cols.map(c => '<th>' + c + '</th>').join('') + '</tr></thead><tbody>';
  for (const r of rows) {
    h += '<tr>' + cols.map(c => '<td>' + r[c] + '</td>').join('') + '</tr>';
  }
  el.innerHTML = h + '</tbody>';
}
function refresh322P1() {
  const rec = document.getElementById('sel-322-p1').value;
  document.getElementById('img-322-p1').src = '/api/plot?type=322_p1&rec=' + encodeURIComponent(rec) + '&t=' + Date.now();
}
function refresh322P2() {
  const gas = document.getElementById('sel-322-p2').value;
  document.getElementById('img-322-p2').src = '/api/plot?type=322_p2&gas=' + encodeURIComponent(gas) + '&t=' + Date.now();
}
function refresh308() {
  const s = document.getElementById('sel-308').value;
  document.getElementById('img-308-freq').src = '/api/plot?type=308_freq&sample=' + encodeURIComponent(s) + '&t=' + Date.now();
  fetch('/api/uci308?sample=' + encodeURIComponent(s)).then(r => r.json()).then(d => {
    document.getElementById('info-308').textContent = `Mean R² = ${d.r2.toFixed(4)} | Rerata tau_i = ${d.mean_tau.toFixed(2)} s | fb = 0,0769 Hz`;
  });
}
function refresh270() {
  const a = document.getElementById('sel-270-alpha').value;
  document.getElementById('img-270-ema').src = '/api/plot?type=270_ema&alpha=' + encodeURIComponent(a) + '&t=' + Date.now();
  fetch('/api/ema?alpha=' + encodeURIComponent(a)).then(r => r.json()).then(d => {
    document.getElementById('info-270').textContent = `tau = ${d.tau_sec.toFixed(4)} s (${d.tau_samples.toFixed(1)} sampel) | fc = ${d.fc.toFixed(4)} Hz | Pearson r = ${d.pearson_r.toFixed(4)}`;
  });
}
fetch('/api/init').then(r => r.json()).then(d => {
  document.getElementById('backend-badge').textContent = 'Backend: ' + d.backend + ' | Grafik: Gnuplot';
  renderTable('tbl-summary', ['Dataset', 'Ukuran Terverifikasi', 'Laju Cuplik', 'Audit Kualitas Data', 'DOI'], d.summary);
  renderTable('tbl-322-abl', ['Konfigurasi', 'CO', 'CH4'], d.uci322_abl);
  renderTable('tbl-322-p2', ['Fraksi', 'Lambda', 'CO', 'C2H4_CO', 'CH4', 'C2H4_CH4'], d.uci322_p2);
  renderTable('tbl-308', ['Sensor', 'eth-1', 'ace-1', 'ace-0.3-eth-0.1', 'CV (%)'], d.uci308_tbl);
  renderTable('tbl-270-res', ['Gas', 'Data_rRMSE', 'PINN_rRMSE', 'Data_RMSE_lnc', 'PINN_RMSE_lnc', 'Batch_Memburuk'], d.uci270_res);
  renderTable('tbl-270-abl', ['Model', 'Mean_rRMSE', 'Med_rRMSE', 'Mean_RMSE_lnc'], d.uci270_abl);
  refresh308();
  refresh270();
});
</script>
</body>
</html>
"""


class DashboardHandler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        return  # silent logs

    def _send_json(self, obj):
        body = json.dumps(obj).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        parsed = urllib.parse.urlparse(self.path)
        qs = urllib.parse.parse_qs(parsed.query)

        if parsed.path == "/":
            body = HTML_PAGE.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return

        if parsed.path == "/api/init":
            p2_rows = [
                {
                    "Fraksi": r[0],
                    "Lambda": r[1],
                    "CO": f"{r[2]:.2f} ± {r[3]:.2f}",
                    "C2H4_CO": f"{r[4]:.2f} ± {r[5]:.2f}",
                    "CH4": f"{r[6]:.2f} ± {r[7]:.2f}",
                    "C2H4_CH4": f"{r[8]:.2f} ± {r[9]:.2f}",
                }
                for r in UCI322_P2_GRID
            ]
            t308_rows = [
                {
                    "Sensor": UCI308_SENSORS[i],
                    "eth-1": UCI308_TAU["eth-1"][i],
                    "ace-1": UCI308_TAU["ace-1"][i],
                    "ace-0.3-eth-0.1": UCI308_TAU["ace-0.3-eth-0.1"][i],
                    "CV (%)": UCI308_CV[i],
                }
                for i in range(16)
            ]
            self._send_json(
                {
                    "backend": backend_status(),
                    "summary": DATASET_SUMMARY,
                    "uci322_abl": UCI322_P1_ABLATION,
                    "uci322_p2": p2_rows,
                    "uci308_tbl": t308_rows,
                    "uci270_res": UCI270_RESULTS,
                    "uci270_abl": UCI270_ABLATION,
                }
            )
            return

        if parsed.path == "/api/uci308":
            sample = qs.get("sample", ["eth-1"])[0]
            taus = UCI308_TAU[sample]
            self._send_json({"r2": UCI308_R2[sample], "mean_tau": sum(taus) / len(taus)})
            return

        if parsed.path == "/api/ema":
            alpha = float(qs.get("alpha", ["0.001"])[0])
            tau_samp, tau_sec, fc = ema_parameters(alpha, 100.0)
            emp = UCI270_EMA_EMPIRICAL[alpha]
            self._send_json({"tau_samples": tau_samp, "tau_sec": tau_sec, "fc": fc, "pearson_r": emp["pearson_r"]})
            return

        if parsed.path.startswith("/assets/report_figs/"):
            fname = Path(parsed.path).name
            fpath = Path(__file__).parent / "assets" / "report_figs" / fname
            if not fpath.is_file():
                self.send_error(404)
                return
            data = fpath.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "image/png")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return

        if parsed.path == "/api/plot":
            ptype = qs.get("type", [""])[0]
            if ptype == "322_p1":
                img_path = plot_uci322_p1_r2(qs.get("rec", ["CO"])[0])
            elif ptype == "322_p2":
                img_path = plot_uci322_p2_lambda(qs.get("gas", ["CO (ppm)"])[0])
            elif ptype == "308_freq":
                img_path = plot_uci308_freq_validation(qs.get("sample", ["eth-1"])[0])
            elif ptype == "308_tau":
                img_path = plot_uci308_tau_stability()
            elif ptype == "270_ema":
                img_path = plot_uci270_ema_sim(float(qs.get("alpha", ["0.001"])[0]))
            elif ptype == "270_rrmse":
                img_path = plot_uci270_rrmse_comparison()
            else:
                self.send_error(404)
                return

            data = Path(img_path).read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "image/png")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return

        self.send_error(404)


def main():
    server = ThreadingHTTPServer((HOST, PORT), DashboardHandler)
    url = f"http://{HOST}:{PORT}"
    print(f"Dashboard EAS SPS berjalan di {url}")
    print(f"Backend: {backend_status()}")
    print("Tekan Ctrl+C untuk berhenti.")
    threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nServer dihentikan.")


if __name__ == "__main__":
    main()

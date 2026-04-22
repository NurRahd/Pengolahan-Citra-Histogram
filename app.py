from flask import Flask, request, jsonify
import numpy as np
from PIL import Image
import io, base64

app = Flask(__name__)

# ─── Helpers ─────────────────────────────────────────────────────────────────

def img_to_b64(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()

def b64_to_arr(b64: str) -> np.ndarray:
    return np.array(Image.open(io.BytesIO(base64.b64decode(b64))).convert('L'))

def compute_histogram(arr: np.ndarray) -> list:
    return np.bincount(arr.flatten(), minlength=256).tolist()

def equalize_histogram(arr: np.ndarray):
    hist = np.bincount(arr.flatten(), minlength=256)
    cdf  = hist.cumsum()
    cdf_min = int(cdf[cdf > 0].min())
    N = int(arr.size)
    lut = np.round((cdf - cdf_min) / (N - cdf_min) * 255).clip(0, 255).astype(np.uint8)
    # return result + full table for learning panel
    table = []
    for i in range(256):
        if hist[i] == 0:
            continue
        table.append({
            'r':    int(i),
            'freq': int(hist[i]),
            'cdf':  int(cdf[i]),
            'lut':  int(lut[i]),
        })
    return lut[arr], table, cdf_min, N

def match_histogram(src: np.ndarray, ref: np.ndarray):
    sh = np.bincount(src.flatten(), minlength=256)
    rh = np.bincount(ref.flatten(), minlength=256)
    sc = sh.cumsum() / src.size
    rc = rh.cumsum() / ref.size
    lut = np.searchsorted(rc, sc).clip(0, 255).astype(np.uint8)
    # table only for non-zero source values
    table = []
    for i in range(256):
        if sh[i] == 0:
            continue
        table.append({
            'r':      int(i),
            'freq':   int(sh[i]),
            'cdf_s':  round(float(sc[i]), 4),
            'cdf_r':  round(float(rc[lut[i]]), 4),
            'z':      int(lut[i]),
        })
    return lut[src], table

# ─── API ─────────────────────────────────────────────────────────────────────

@app.route('/api/grayscale', methods=['POST'])
def api_grayscale():
    try:
        img = Image.open(io.BytesIO(base64.b64decode(request.json['image']))).convert('L')
        arr = np.array(img)
        hist = compute_histogram(arr)
        # build histogram table: only rows where freq > 0
        table = [{'r': i, 'freq': hist[i]} for i in range(256) if hist[i] > 0]
        return jsonify({'image': img_to_b64(img), 'histogram': hist,
                        'width': img.width, 'height': img.height, 'table': table})
    except Exception as e:
        return jsonify({'error': str(e)}), 400

@app.route('/api/equalize', methods=['POST'])
def api_equalize():
    try:
        arr = b64_to_arr(request.json['image'])
        eq, table, cdf_min, N = equalize_histogram(arr)
        out = Image.fromarray(eq)
        return jsonify({'image': img_to_b64(out), 'histogram': compute_histogram(eq),
                        'table': table, 'cdf_min': cdf_min, 'N': N})
    except Exception as e:
        return jsonify({'error': str(e)}), 400

@app.route('/api/match', methods=['POST'])
def api_match():
    try:
        src = b64_to_arr(request.json['source'])
        ref = b64_to_arr(request.json['reference'])
        matched, table = match_histogram(src, ref)
        out = Image.fromarray(matched)
        return jsonify({'image': img_to_b64(out), 'histogram': compute_histogram(matched),
                        'table': table})
    except Exception as e:
        return jsonify({'error': str(e)}), 400

# ─── HTML ─────────────────────────────────────────────────────────────────────

HTML = r"""<!DOCTYPE html>
<html lang="id">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Histogram Lab — Pengolahan Citra</title>
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap" rel="stylesheet">
<script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.0/dist/chart.umd.min.js"></script>
<style>
*, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }
:root {
  --bg:#f0f2f5; --surface:#fff; --surface2:#f8f9fb; --border:#e2e5ea;
  --text:#1a1d23; --muted:#6b7280;
  --blue:#2563eb; --blue-bg:#eff6ff; --blue-lt:#bfdbfe;
  --green:#16a34a; --green-bg:#f0fdf4; --green-lt:#bbf7d0;
  --purple:#7c3aed; --purp-bg:#f5f3ff; --purp-lt:#ddd6fe;
  --orange:#ea580c; --org-bg:#fff7ed; --org-lt:#fed7aa;
  --radius:10px; --mono:'JetBrains Mono',monospace; --sans:'Inter',sans-serif;
  --shadow:0 1px 3px rgba(0,0,0,.08),0 1px 2px rgba(0,0,0,.06);
}
body { font-family:var(--sans); background:var(--bg); color:var(--text); min-height:100vh; }

/* Header */
.header { background:var(--surface); border-bottom:1px solid var(--border); padding:0 2rem;
  display:flex; align-items:center; gap:1rem; height:60px;
  position:sticky; top:0; z-index:100; box-shadow:var(--shadow); }
.header-logo { font-weight:700; font-size:1.1rem; color:var(--blue); }
.header-sub  { font-size:.8rem; color:var(--muted); }
.header-badge { margin-left:auto; font-size:.7rem; font-weight:600;
  background:var(--blue-bg); color:var(--blue); border:1px solid var(--blue-lt);
  padding:.2rem .6rem; border-radius:99px; }

.page { max-width:1280px; margin:0 auto; padding:2rem; }
.steps { display:flex; flex-direction:column; gap:1.5rem; }

/* Step Card */
.step-card { background:var(--surface); border:1px solid var(--border);
  border-radius:var(--radius); box-shadow:var(--shadow); overflow:hidden; }
.step-header { display:flex; align-items:center; gap:.75rem; padding:1rem 1.25rem;
  border-bottom:1px solid var(--border); background:var(--surface2); }
.step-num { width:28px; height:28px; border-radius:50%; display:flex;
  align-items:center; justify-content:center; font-weight:700; font-size:.8rem; flex-shrink:0; }
.step-num.blue   { background:var(--blue);   color:#fff; }
.step-num.green  { background:var(--green);  color:#fff; }
.step-num.purple { background:var(--purple); color:#fff; }
.step-num.orange { background:var(--orange); color:#fff; }
.step-title { font-weight:600; font-size:.95rem; }
.step-desc  { font-size:.8rem; color:var(--muted); margin-top:.1rem; }
.step-body  { padding:1.25rem; }

/* Upload */
.upload-row { display:flex; gap:1rem; align-items:flex-start; flex-wrap:wrap; }
.upload-zone { flex:0 0 220px; border:2px dashed var(--border); border-radius:8px;
  padding:1.25rem 1rem; text-align:center; cursor:pointer; transition:.2s;
  position:relative; background:var(--surface2); }
.upload-zone:hover { border-color:var(--blue); background:var(--blue-bg); }
.upload-zone.filled { border-style:solid; border-color:var(--green); background:var(--green-bg); }
.upload-zone input { position:absolute; inset:0; opacity:0; cursor:pointer; }
.upload-icon { font-size:1.6rem; display:block; margin-bottom:.4rem; }
.upload-text { font-size:.78rem; color:var(--muted); line-height:1.5; }
.upload-name { font-size:.75rem; font-weight:500; color:var(--green); margin-top:.4rem; word-break:break-all; }
.preview-wrap { flex:0 0 200px; display:none; }
.preview-wrap.show { display:block; }
.preview-label { font-size:.7rem; font-weight:600; color:var(--muted);
  text-transform:uppercase; letter-spacing:.06em; margin-bottom:.4rem; }
.preview-img { width:100%; aspect-ratio:4/3; object-fit:contain;
  background:#f1f3f5; border:1px solid var(--border); border-radius:6px; }

/* Action */
.action-row { display:flex; align-items:center; gap:1rem; flex-wrap:wrap;
  margin-top:1rem; padding-top:1rem; border-top:1px solid var(--border); }
.btn { display:inline-flex; align-items:center; gap:.4rem; padding:.5rem 1.1rem;
  font-family:var(--sans); font-size:.82rem; font-weight:600;
  border:none; border-radius:6px; cursor:pointer; transition:.15s; white-space:nowrap; }
.btn:disabled { opacity:.4; cursor:not-allowed; }
.btn-blue   { background:var(--blue);   color:#fff; }
.btn-blue:not(:disabled):hover   { background:#1d4ed8; }
.btn-green  { background:var(--green);  color:#fff; }
.btn-green:not(:disabled):hover  { background:#15803d; }
.btn-purple { background:var(--purple); color:#fff; }
.btn-purple:not(:disabled):hover { background:#6d28d9; }
.btn-orange { background:var(--orange); color:#fff; }
.btn-orange:not(:disabled):hover { background:#c2410c; }
.btn-ghost  { background:transparent; color:var(--muted);
  border:1px solid var(--border); font-size:.78rem; padding:.35rem .85rem; }
.btn-ghost:hover { background:var(--surface2); color:var(--text); }

/* Status */
.status-pill { font-size:.75rem; padding:.25rem .65rem; border-radius:99px;
  display:none; align-items:center; gap:.35rem; }
.status-pill.show { display:inline-flex; }
.status-pill.ok      { background:var(--green-bg); color:var(--green); border:1px solid var(--green-lt); }
.status-pill.loading { background:var(--blue-bg);  color:var(--blue);  border:1px solid var(--blue-lt); }
.status-pill.err     { background:#fef2f2; color:#dc2626; border:1px solid #fecaca; }
.spinner { width:10px; height:10px; border:2px solid transparent;
  border-top-color:currentColor; border-radius:50%; animation:spin .6s linear infinite; }
@keyframes spin { to { transform:rotate(360deg); } }

/* Result */
.result-area { margin-top:1.25rem; padding-top:1.25rem; border-top:1px solid var(--border); display:none; }
.result-area.show { display:block; }
.result-cols { display:grid; grid-template-columns:1fr 1fr; gap:1.25rem; }
.result-cols.triple { grid-template-columns:repeat(3,1fr); }
.result-box { border:1px solid var(--border); border-radius:8px; overflow:hidden; }
.result-box-header { padding:.5rem .85rem; font-size:.72rem; font-weight:600;
  text-transform:uppercase; letter-spacing:.06em; border-bottom:1px solid var(--border);
  display:flex; align-items:center; gap:.4rem; }
.result-box-header.blue   { background:var(--blue-bg);  color:var(--blue);   }
.result-box-header.green  { background:var(--green-bg); color:var(--green);  }
.result-box-header.purple { background:var(--purp-bg);  color:var(--purple); }
.result-box-header.orange { background:var(--org-bg);   color:var(--orange); }
.result-img { width:100%; aspect-ratio:4/3; object-fit:contain; background:#f8f9fb; display:block; }
.chart-wrap { padding:.5rem; background:#fff; height:130px; position:relative; }
.chart-note { font-size:.68rem; color:var(--muted); padding:.35rem .85rem;
  border-top:1px solid var(--border); background:var(--surface2); }

/* Info Box */
.info-box { background:var(--blue-bg); border:1px solid var(--blue-lt);
  border-radius:8px; padding:.85rem 1rem; font-size:.8rem; color:#1e40af; line-height:1.65; }
.info-box.green  { background:var(--green-bg); border-color:var(--green-lt); color:#166534; }
.info-box.purple { background:var(--purp-bg);  border-color:var(--purp-lt);  color:#4c1d95; }
.info-box.orange { background:var(--org-bg);   border-color:var(--org-lt);   color:#7c2d12; }
.info-box strong { font-weight:600; }
.info-box ul { margin:.4rem 0 0 1.1rem; }
.info-box li { margin-bottom:.15rem; }
.formula { margin-top:.55rem; font-family:var(--mono); font-size:.75em;
  background:rgba(0,0,0,.07); padding:.4rem .7rem; border-radius:5px; display:inline-block; }

/* Step locked */
.step-card.locked .step-body { opacity:.4; pointer-events:none; user-select:none; }
.step-card.locked .step-header { opacity:.65; }

/* Divider */
.divider-label { display:flex; align-items:center; gap:.6rem; font-size:.72rem;
  font-weight:600; text-transform:uppercase; letter-spacing:.08em; color:var(--muted); margin-bottom:.9rem; }
.divider-label::before, .divider-label::after { content:''; flex:1; height:1px; background:var(--border); }

/* ── Calc Panel ─────────────────────────────────── */
.calc-toggle {
  display:inline-flex; align-items:center; gap:.4rem;
  margin-top:1rem; padding:.4rem .9rem;
  font-size:.78rem; font-weight:600; color:var(--muted);
  background:var(--surface2); border:1px solid var(--border);
  border-radius:6px; cursor:pointer; transition:.15s; user-select:none;
}
.calc-toggle:hover { color:var(--text); border-color:#c0c4cc; }
.calc-toggle .arrow { transition:transform .2s; font-style:normal; }
.calc-toggle.open .arrow { transform:rotate(90deg); }

.calc-panel {
  display:none; margin-top:.75rem;
  border:1px solid var(--border); border-radius:8px; overflow:hidden;
}
.calc-panel.show { display:block; }

.calc-toolbar {
  display:flex; align-items:center; gap:1rem; flex-wrap:wrap;
  padding:.65rem 1rem; background:var(--surface2); border-bottom:1px solid var(--border);
  font-size:.78rem;
}
.calc-toolbar label { font-weight:600; color:var(--muted); white-space:nowrap; }
.calc-toolbar input[type=range] { width:160px; accent-color:var(--blue); }
.calc-toolbar .range-val {
  font-family:var(--mono); font-size:.78rem; font-weight:600;
  color:var(--blue); min-width:80px;
}
.calc-toolbar .total-rows { margin-left:auto; color:var(--muted); font-size:.73rem; }

.calc-scroll { overflow-x:auto; max-height:320px; overflow-y:auto; }

table.calc-table {
  width:100%; border-collapse:collapse;
  font-size:.78rem; font-family:var(--mono);
}
table.calc-table thead th {
  position:sticky; top:0; background:#f1f3f5;
  padding:.5rem .85rem; text-align:left;
  font-size:.68rem; text-transform:uppercase; letter-spacing:.07em;
  color:var(--muted); border-bottom:2px solid var(--border);
  white-space:nowrap;
}
table.calc-table tbody tr:nth-child(even) { background:#fafafa; }
table.calc-table tbody tr:hover { background:var(--blue-bg); }
table.calc-table td {
  padding:.4rem .85rem; border-bottom:1px solid #f0f0f0;
  white-space:nowrap;
}
table.calc-table td.num { text-align:right; color:#374151; }
table.calc-table td.highlight { font-weight:700; color:var(--blue); }
table.calc-table td.highlight.green  { color:var(--green); }
table.calc-table td.highlight.orange { color:var(--orange); }
.calc-note { padding:.5rem 1rem; font-size:.7rem; color:var(--muted);
  background:var(--surface2); border-top:1px solid var(--border); }

@media (max-width:700px) {
  .result-cols,.result-cols.triple { grid-template-columns:1fr; }
  .upload-row { flex-direction:column; }
  .upload-zone,.preview-wrap { flex:1 1 100%; }
}
</style>
</head>
<body>

<div class="header">
  <div>
    <div class="header-logo">📊 Histogram Lab</div>
    <div class="header-sub">Pengolahan Citra Digital</div>
  </div>
  <div class="header-badge">Python · Flask · NumPy · PIL</div>
</div>

<div class="page">
<div class="steps">

<!-- ══════ STEP 1 — GRAYSCALE ══════ -->
<div class="step-card" id="step1">
  <div class="step-header">
    <div class="step-num blue">1</div>
    <div>
      <div class="step-title">Upload Gambar &amp; Konversi Grayscale</div>
      <div class="step-desc">Unggah gambar sumber, lalu konversi ke citra abu-abu sebagai dasar semua pemrosesan berikutnya.</div>
    </div>
  </div>
  <div class="step-body">

    <div class="info-box" style="margin-bottom:1.1rem;">
      <strong>Apa itu Grayscale?</strong> Konversi grayscale mengubah gambar berwarna (RGB) menjadi satu channel intensitas (0=hitam, 255=putih). Formula luminosity:
      <div class="formula">Y = 0.299 × R + 0.587 × G + 0.114 × B</div>
    </div>

    <div class="upload-row">
      <div class="upload-zone" id="mainZone">
        <input type="file" id="mainFile" accept="image/*">
        <span class="upload-icon">🖼️</span>
        <div class="upload-text">Klik atau drag &amp; drop<br><span style="color:#9ca3af;font-size:.72rem">JPG · PNG · BMP · TIFF</span></div>
        <div class="upload-name" id="mainFileName"></div>
      </div>
      <div class="preview-wrap" id="mainPreviewWrap">
        <div class="preview-label">Preview Asli</div>
        <img class="preview-img" id="mainThumb">
      </div>
    </div>

    <div class="action-row">
      <button class="btn btn-blue" id="btnGray" disabled>⚙️ Konversi ke Grayscale</button>
      <div class="status-pill" id="statusGray"></div>
    </div>

    <div class="result-area" id="resGray">
      <div class="divider-label">Hasil Konversi Grayscale</div>
      <div class="result-cols">
        <div class="result-box">
          <div class="result-box-header blue">🖼️ Gambar Grayscale</div>
          <img class="result-img" id="imgGray">
        </div>
        <div class="result-box">
          <div class="result-box-header blue">📊 Histogram</div>
          <div class="chart-wrap"><canvas id="chartGray"></canvas></div>
          <div class="chart-note">X = intensitas piksel (0–255) · Y = jumlah piksel · Hover untuk detail</div>
        </div>
      </div>

      <!-- Calc Panel: Histogram -->
      <div class="calc-toggle" id="toggleCalcGray" onclick="toggleCalc('calcGray', this)">
        <i class="arrow">▶</i> Lihat Tabel Perhitungan Histogram
      </div>
      <div class="calc-panel" id="calcGray">
        <div class="calc-toolbar">
          <label>Tampilkan intensitas:</label>
          <input type="range" id="sliderGray" min="1" max="256" value="20"
            oninput="updateCalcGray()">
          <span class="range-val" id="sliderGrayVal">20 baris</span>
          <span class="total-rows" id="totalGray"></span>
        </div>
        <div class="calc-scroll">
          <table class="calc-table">
            <thead>
              <tr>
                <th>Intensitas (r)</th>
                <th>Frekuensi</th>
                <th>Keterangan</th>
              </tr>
            </thead>
            <tbody id="tbodyGray"></tbody>
          </table>
        </div>
        <div class="calc-note">
          <strong>Cara baca:</strong> Setiap baris = satu nilai intensitas. Frekuensi = berapa banyak piksel di gambar yang memiliki nilai intensitas tersebut.
        </div>
      </div>
    </div>

  </div>
</div>

<!-- ══════ STEP 2 — EQUALIZATION ══════ -->
<div class="step-card locked" id="step2">
  <div class="step-header">
    <div class="step-num green">2</div>
    <div>
      <div class="step-title">Histogram Equalization</div>
      <div class="step-desc">Pemerataan distribusi histogram untuk meningkatkan kontras citra menggunakan CDF.</div>
    </div>
  </div>
  <div class="step-body">

    <div class="info-box green" style="margin-bottom:1.1rem;">
      <strong>Cara Kerja (4 langkah):</strong>
      <ul>
        <li><strong>Langkah 1</strong> — Hitung histogram (frekuensi tiap intensitas 0–255)</li>
        <li><strong>Langkah 2</strong> — Hitung CDF (jumlah kumulatif histogram)</li>
        <li><strong>Langkah 3</strong> — Normalisasi CDF ke rentang 0–255</li>
        <li><strong>Langkah 4</strong> — Gunakan sebagai LUT (Look-Up Table) → petakan ulang piksel</li>
      </ul>
      <div class="formula">s = round( (CDF(r) − CDF_min) / (N − CDF_min) × 255 )</div>
    </div>

    <div class="action-row" style="margin-top:0;padding-top:0;border-top:none;">
      <button class="btn btn-green" id="btnEqual" disabled>📈 Jalankan Equalization</button>
      <div class="status-pill" id="statusEqual"></div>
    </div>

    <div class="result-area" id="resEqual">
      <div class="divider-label">Perbandingan Sebelum vs Sesudah</div>
      <div class="result-cols">
        <div class="result-box">
          <div class="result-box-header blue">📷 Sebelum</div>
          <img class="result-img" id="imgBeforeEq">
          <div class="chart-wrap"><canvas id="chartBeforeEq"></canvas></div>
          <div class="chart-note">Histogram menumpuk → kontras rendah</div>
        </div>
        <div class="result-box">
          <div class="result-box-header green">✅ Sesudah</div>
          <img class="result-img" id="imgAfterEq">
          <div class="chart-wrap"><canvas id="chartAfterEq"></canvas></div>
          <div class="chart-note">Histogram tersebar merata → kontras meningkat</div>
        </div>
      </div>

      <!-- Calc Panel: Equalization -->
      <div class="calc-toggle" id="toggleCalcEq" onclick="toggleCalc('calcEq', this)">
        <i class="arrow">▶</i> Lihat Tabel Perhitungan Equalization (Histogram → CDF → LUT)
      </div>
      <div class="calc-panel" id="calcEq">
        <div class="calc-toolbar">
          <label>Tampilkan:</label>
          <input type="range" id="sliderEq" min="1" max="256" value="20"
            oninput="updateCalcEq()">
          <span class="range-val" id="sliderEqVal">20 baris</span>
          <span class="total-rows" id="totalEq"></span>
        </div>
        <div class="calc-scroll">
          <table class="calc-table">
            <thead>
              <tr>
                <th>Intensitas (r)</th>
                <th>Frekuensi</th>
                <th>CDF(r)</th>
                <th>CDF − CDF_min</th>
                <th>÷ (N − CDF_min)</th>
                <th>× 255 = s (LUT)</th>
              </tr>
            </thead>
            <tbody id="tbodyEq"></tbody>
          </table>
        </div>
        <div class="calc-note" id="calcEqNote"></div>
      </div>
    </div>

  </div>
</div>

<!-- ══════ STEP 3 — REFERENSI ══════ -->
<div class="step-card locked" id="step3">
  <div class="step-header">
    <div class="step-num purple">3</div>
    <div>
      <div class="step-title">Upload Gambar Referensi</div>
      <div class="step-desc">Unggah gambar yang histogramnya ingin dijadikan target oleh Histogram Matching.</div>
    </div>
  </div>
  <div class="step-body">

    <div class="info-box purple" style="margin-bottom:1.1rem;">
      <strong>Apa itu Gambar Referensi?</strong> Gambar yang distribusi intensitasnya (histogramnya) ingin kamu "terapkan" ke gambar sumber. Pilih gambar dengan pencahayaan/kontras yang ingin ditiru.
    </div>

    <div class="upload-row">
      <div class="upload-zone" id="refZone">
        <input type="file" id="refFile" accept="image/*">
        <span class="upload-icon">📎</span>
        <div class="upload-text">Klik atau drag &amp; drop<br><span style="color:#9ca3af;font-size:.72rem">Gambar Referensi</span></div>
        <div class="upload-name" id="refFileName"></div>
      </div>
      <div class="preview-wrap" id="refPreviewWrap">
        <div class="preview-label">Preview Referensi</div>
        <img class="preview-img" id="refThumb">
      </div>
      <div id="refHistBox" style="flex:1;min-width:220px;display:none;">
        <div class="result-box">
          <div class="result-box-header purple">📊 Histogram Referensi</div>
          <div class="chart-wrap"><canvas id="chartRef"></canvas></div>
          <div class="chart-note">Distribusi ini menjadi target matching</div>
        </div>
      </div>
    </div>

  </div>
</div>

<!-- ══════ STEP 4 — MATCHING ══════ -->
<div class="step-card locked" id="step4">
  <div class="step-header">
    <div class="step-num orange">4</div>
    <div>
      <div class="step-title">Histogram Specification (Matching)</div>
      <div class="step-desc">Sesuaikan distribusi histogram gambar sumber agar mendekati histogram gambar referensi.</div>
    </div>
  </div>
  <div class="step-body">

    <div class="info-box orange" style="margin-bottom:1.1rem;">
      <strong>Cara Kerja (3 langkah):</strong>
      <ul>
        <li><strong>Langkah 1</strong> — Hitung CDF sumber dan CDF referensi (ternormalisasi 0–1)</li>
        <li><strong>Langkah 2</strong> — Untuk tiap intensitas <em>r</em> di sumber, cari <em>z</em> di referensi di mana CDF_ref(z) ≈ CDF_src(r)</li>
        <li><strong>Langkah 3</strong> — Petakan setiap piksel sumber: r → z</li>
      </ul>
      <div class="formula">z = argmin |CDF_ref(z) − CDF_src(r)|</div>
    </div>

    <div class="action-row" style="margin-top:0;padding-top:0;border-top:none;">
      <button class="btn btn-orange" id="btnMatch" disabled>🔗 Jalankan Histogram Matching</button>
      <div class="status-pill" id="statusMatch"></div>
    </div>

    <div class="result-area" id="resMatch">
      <div class="divider-label">Perbandingan: Sumber · Referensi · Hasil</div>
      <div class="result-cols triple">
        <div class="result-box">
          <div class="result-box-header blue">📷 Sumber</div>
          <img class="result-img" id="imgMatchSrc">
          <div class="chart-wrap"><canvas id="chartMatchSrc"></canvas></div>
          <div class="chart-note">Distribusi awal</div>
        </div>
        <div class="result-box">
          <div class="result-box-header purple">📎 Referensi</div>
          <img class="result-img" id="imgMatchRef">
          <div class="chart-wrap"><canvas id="chartMatchRef"></canvas></div>
          <div class="chart-note">Target distribusi</div>
        </div>
        <div class="result-box">
          <div class="result-box-header orange">✅ Hasil Matching</div>
          <img class="result-img" id="imgMatchOut">
          <div class="chart-wrap"><canvas id="chartMatchOut"></canvas></div>
          <div class="chart-note">Mendekati distribusi referensi</div>
        </div>
      </div>

      <!-- Calc Panel: Matching -->
      <div class="calc-toggle" id="toggleCalcMatch" onclick="toggleCalc('calcMatch', this)">
        <i class="arrow">▶</i> Lihat Tabel Perhitungan Histogram Matching (CDF Sumber → CDF Referensi → z)
      </div>
      <div class="calc-panel" id="calcMatch">
        <div class="calc-toolbar">
          <label>Tampilkan:</label>
          <input type="range" id="sliderMatch" min="1" max="256" value="20"
            oninput="updateCalcMatch()">
          <span class="range-val" id="sliderMatchVal">20 baris</span>
          <span class="total-rows" id="totalMatch"></span>
        </div>
        <div class="calc-scroll">
          <table class="calc-table">
            <thead>
              <tr>
                <th>Intensitas Sumber (r)</th>
                <th>Frekuensi</th>
                <th>CDF_src(r)</th>
                <th>CDF_ref(z) terdekat</th>
                <th>→ Intensitas Baru (z)</th>
              </tr>
            </thead>
            <tbody id="tbodyMatch"></tbody>
          </table>
        </div>
        <div class="calc-note">
          <strong>Cara baca:</strong> Setiap piksel dengan intensitas <em>r</em> di gambar sumber diganti menjadi nilai <em>z</em>, yaitu intensitas di gambar referensi yang nilai CDF-nya paling mendekati CDF sumber di titik yang sama.
        </div>
      </div>
    </div>

  </div>
</div>

</div></div>

<script>
let grayB64=null, refB64=null;
const charts={};
let dataGray=[], dataEq=[], dataEqMeta={}, dataMatch=[];

// ── Chart ──────────────────────────────────────
function drawChart(id, data, color) {
  const canvas = document.getElementById(id);
  if (!canvas) return;
  if (charts[id]) charts[id].destroy();
  charts[id] = new Chart(canvas.getContext('2d'), {
    type:'line',
    data:{
      labels: Array.from({length:256},(_,i)=>i),
      datasets:[{ data, fill:true, borderColor:color,
        backgroundColor:color+'33', borderWidth:2, pointRadius:0, tension:0.3 }]
    },
    options:{
      responsive:true, maintainAspectRatio:false, animation:{duration:300},
      plugins:{ legend:{display:false}, tooltip:{callbacks:{
        title: i=>'Intensitas: '+i[0].label,
        label: i=>'Jumlah piksel: '+i.raw.toLocaleString('id')
      }}},
      scales:{
        x:{ display:false },
        y:{ display:true, grid:{color:'#f0f0f0'}, ticks:{color:'#aaa',font:{size:9},maxTicksLimit:3} }
      }
    }
  });
}

// ── Status ─────────────────────────────────────
function setStatus(id, msg, type) {
  const el = document.getElementById(id);
  el.className = 'status-pill show ' + type;
  el.innerHTML = type==='loading' ? `<div class="spinner"></div>${msg}` : msg;
}
function unlock(id) { document.getElementById(id).classList.remove('locked'); }

// ── Toggle Calc Panel ──────────────────────────
function toggleCalc(panelId, btn) {
  const panel = document.getElementById(panelId);
  const open  = panel.classList.toggle('show');
  btn.classList.toggle('open', open);
}

// ── Render table helpers ───────────────────────
function sliderLabel(val, total) {
  return val >= total ? `Semua (${total} intensitas)` : `${val} dari ${total} intensitas`;
}

// Table: Histogram Grayscale
function renderTableGray(limit) {
  const rows = dataGray.slice(0, limit);
  document.getElementById('tbodyGray').innerHTML = rows.map(d => `
    <tr>
      <td class="num highlight">${d.r}</td>
      <td class="num">${d.freq.toLocaleString('id')}</td>
      <td style="color:var(--muted);font-size:.72rem">
        ${d.r===0?'Hitam pekat':d.r===255?'Putih penuh':d.r<85?'Gelap':d.r<170?'Sedang':'Terang'}
      </td>
    </tr>`).join('');
}
function updateCalcGray() {
  const v = +document.getElementById('sliderGray').value;
  document.getElementById('sliderGrayVal').textContent = sliderLabel(v, dataGray.length);
  renderTableGray(v);
}

// Table: Equalization
function renderTableEq(limit) {
  const {cdf_min, N} = dataEqMeta;
  const denom = N - cdf_min;
  const rows = dataEq.slice(0, limit);
  document.getElementById('tbodyEq').innerHTML = rows.map(d => `
    <tr>
      <td class="num highlight">${d.r}</td>
      <td class="num">${d.freq.toLocaleString('id')}</td>
      <td class="num">${d.cdf.toLocaleString('id')}</td>
      <td class="num">${(d.cdf - cdf_min).toLocaleString('id')}</td>
      <td class="num">${((d.cdf - cdf_min)/denom).toFixed(4)}</td>
      <td class="num highlight green">${d.lut}</td>
    </tr>`).join('');
}
function updateCalcEq() {
  const v = +document.getElementById('sliderEq').value;
  document.getElementById('sliderEqVal').textContent = sliderLabel(v, dataEq.length);
  renderTableEq(v);
}

// Table: Matching
function renderTableMatch(limit) {
  const rows = dataMatch.slice(0, limit);
  document.getElementById('tbodyMatch').innerHTML = rows.map(d => `
    <tr>
      <td class="num highlight">${d.r}</td>
      <td class="num">${d.freq.toLocaleString('id')}</td>
      <td class="num">${d.cdf_s.toFixed(4)}</td>
      <td class="num">${d.cdf_r.toFixed(4)}</td>
      <td class="num highlight orange">${d.z}</td>
    </tr>`).join('');
}
function updateCalcMatch() {
  const v = +document.getElementById('sliderMatch').value;
  document.getElementById('sliderMatchVal').textContent = sliderLabel(v, dataMatch.length);
  renderTableMatch(v);
}

// ── Upload ─────────────────────────────────────
function setupUpload(inputId, zoneId, thumbId, nameId, wrapId, onLoad) {
  const input=document.getElementById(inputId), zone=document.getElementById(zoneId);
  const thumb=document.getElementById(thumbId);
  function load(file) {
    const reader=new FileReader();
    reader.onload = e => {
      const b64=e.target.result.split(',')[1];
      thumb.src=e.target.result;
      document.getElementById(wrapId).classList.add('show');
      zone.classList.add('filled');
      document.getElementById(nameId).textContent='✓ '+file.name;
      onLoad(b64);
    };
    reader.readAsDataURL(file);
  }
  input.addEventListener('change', ()=>input.files[0]&&load(input.files[0]));
  zone.addEventListener('dragover', e=>{e.preventDefault(); zone.style.borderColor='var(--blue)';});
  zone.addEventListener('dragleave', ()=>zone.style.borderColor='');
  zone.addEventListener('drop', e=>{
    e.preventDefault(); zone.style.borderColor='';
    if(e.dataTransfer.files[0]) load(e.dataTransfer.files[0]);
  });
}

async function api(url, body) {
  const res=await fetch(url,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)});
  return res.json();
}

// ── Step 1 ─────────────────────────────────────
setupUpload('mainFile','mainZone','mainThumb','mainFileName','mainPreviewWrap', b64=>{
  grayB64=b64;
  document.getElementById('btnGray').disabled=false;
});

document.getElementById('btnGray').addEventListener('click', async ()=>{
  setStatus('statusGray','Memproses...','loading');
  const data=await api('/api/grayscale',{image:grayB64});
  if(data.error){setStatus('statusGray','✗ '+data.error,'err');return;}

  grayB64=data.image;
  document.getElementById('imgGray').src='data:image/png;base64,'+data.image;
  drawChart('chartGray', data.histogram, '#2563eb');
  document.getElementById('resGray').classList.add('show');
  setStatus('statusGray',`✓ Selesai · ${data.width}×${data.height} px`,'ok');

  // populate calc table
  dataGray = data.table;
  document.getElementById('totalGray').textContent =
    `Total: ${dataGray.length} intensitas yang muncul`;
  document.getElementById('sliderGray').max = dataGray.length;
  document.getElementById('sliderGray').value = Math.min(20, dataGray.length);
  updateCalcGray();

  unlock('step2'); document.getElementById('btnEqual').disabled=false;
  unlock('step3');
});

// ── Step 2 ─────────────────────────────────────
document.getElementById('btnEqual').addEventListener('click', async ()=>{
  setStatus('statusEqual','Menghitung CDF & equalisasi...','loading');
  const data=await api('/api/equalize',{image:grayB64});
  if(data.error){setStatus('statusEqual','✗ '+data.error,'err');return;}

  document.getElementById('imgBeforeEq').src='data:image/png;base64,'+grayB64;
  drawChart('chartBeforeEq', charts['chartGray'].data.datasets[0].data.slice(), '#2563eb');
  document.getElementById('imgAfterEq').src='data:image/png;base64,'+data.image;
  drawChart('chartAfterEq', data.histogram, '#16a34a');
  document.getElementById('resEqual').classList.add('show');
  setStatus('statusEqual','✓ Equalization selesai','ok');

  // populate calc table
  dataEq = data.table;
  dataEqMeta = {cdf_min: data.cdf_min, N: data.N};
  document.getElementById('totalEq').textContent =
    `Total: ${dataEq.length} intensitas · N=${data.N.toLocaleString('id')} · CDF_min=${data.cdf_min}`;
  document.getElementById('calcEqNote').innerHTML =
    `<strong>Parameter:</strong> N (total piksel) = ${data.N.toLocaleString('id')} · CDF_min = ${data.cdf_min} · Penyebut (N − CDF_min) = ${(data.N-data.cdf_min).toLocaleString('id')}`;
  document.getElementById('sliderEq').max = dataEq.length;
  document.getElementById('sliderEq').value = Math.min(20, dataEq.length);
  updateCalcEq();
});

// ── Step 3 ─────────────────────────────────────
setupUpload('refFile','refZone','refThumb','refFileName','refPreviewWrap', async b64=>{
  const data=await api('/api/grayscale',{image:b64});
  if(!data.error){
    refB64=data.image;
    document.getElementById('refHistBox').style.display='block';
    drawChart('chartRef', data.histogram, '#7c3aed');
  } else { refB64=b64; }
  if(grayB64){ unlock('step4'); document.getElementById('btnMatch').disabled=false; }
});

// ── Step 4 ─────────────────────────────────────
document.getElementById('btnMatch').addEventListener('click', async ()=>{
  setStatus('statusMatch','Mencocokkan histogram...','loading');
  const data=await api('/api/match',{source:grayB64,reference:refB64});
  if(data.error){setStatus('statusMatch','✗ '+data.error,'err');return;}

  document.getElementById('imgMatchSrc').src='data:image/png;base64,'+grayB64;
  drawChart('chartMatchSrc', charts['chartGray'].data.datasets[0].data.slice(), '#2563eb');
  document.getElementById('imgMatchRef').src='data:image/png;base64,'+refB64;
  const refH=charts['chartRef']?charts['chartRef'].data.datasets[0].data.slice():[];
  drawChart('chartMatchRef', refH, '#7c3aed');
  document.getElementById('imgMatchOut').src='data:image/png;base64,'+data.image;
  drawChart('chartMatchOut', data.histogram, '#ea580c');
  document.getElementById('resMatch').classList.add('show');
  setStatus('statusMatch','✓ Matching selesai','ok');

  // populate calc table
  dataMatch = data.table;
  document.getElementById('totalMatch').textContent =
    `Total: ${dataMatch.length} intensitas yang muncul di sumber`;
  document.getElementById('sliderMatch').max = dataMatch.length;
  document.getElementById('sliderMatch').value = Math.min(20, dataMatch.length);
  updateCalcMatch();
});
</script>
</body>
</html>
"""

@app.route('/')
def index():
    return HTML

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
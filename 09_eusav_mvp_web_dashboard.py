import os
import glob
import json
import base64
import joblib
import webbrowser
import pandas as pd
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from urllib.parse import urlparse, parse_qs

# 1. Locate dataset (works flat in cloud folder OR inside outputs/)
DATA_CANDIDATES = [
    "malawi_ml_dataset.csv",
    "outputs/malawi_ml_dataset.csv",
    "../outputs/malawi_ml_dataset.csv",
]
DATA_PATH = next((p for p in DATA_CANDIDATES if os.path.exists(p)), None)
if DATA_PATH is None:
    raise FileNotFoundError("Could not find malawi_ml_dataset.csv")
print("Dataset loaded from:", DATA_PATH)
df = pd.read_csv(DATA_PATH)

features = ["Rainfall_mm", "Temp_Mean_C", "Temp_Max_C", "Temp_Min_C"]

# 2. Locate models (works flat in cloud folder OR inside outputs/models/)
MODEL_DIRS = [
    ".",
    "outputs/models",
    "models",
    "outputs",
    "../outputs/models",
    "../outputs",
]
def load_model(filename):
    for folder in MODEL_DIRS:
        path = os.path.join(folder, filename)
        if os.path.exists(path):
            print("Model loaded from:", path)
            return joblib.load(path)
    raise FileNotFoundError(f"Model not found: {filename}")

models = {
    "Maize": load_model("maize_rf_model.joblib"),
    "Sorghum": load_model("sorghum_rf_model.joblib"),
    "Millet": load_model("millet_rf_model.joblib"),
}

BASELINE = {
    "rain_mean": float(df["Rainfall_mm"].mean()),
    "rain_std": float(df["Rainfall_mm"].std()),
    "rain_min": float(df["Rainfall_mm"].min()),
    "rain_max": float(df["Rainfall_mm"].max()),
    "tmean": float(df["Temp_Mean_C"].mean()),
    "tmax": float(df["Temp_Max_C"].mean()),
    "tmin": float(df["Temp_Min_C"].mean()),
    "maize_mean": float(df["Maize_Yield_kgha"].mean()),
    "sorghum_mean": float(df["Sorghum_Yield_kgha"].mean()),
    "millet_mean": float(df["Millet_Yield_kgha"].mean()),
}

# 3. Robust image embedder (handles .jfif, .jpg, .jpeg, .png, .webp, or no extension)
ALLOWED_EXTS = {".png", ".jpg", ".jpeg", ".jfif", ".jpe", ".webp", ".gif"}

def encode_image_path(path):
    try:
        ext = os.path.splitext(path)[1].lower()
        with open(path, "rb") as f:
            raw = f.read()
        if len(raw) < 100:
            return None, None

        mime = None
        if raw[:8] == b"\x89PNG\r\n\x1a\n":
            mime = "image/png"
        elif raw[:3] == b"\xff\xd8\xff":
            mime = "image/jpeg"
        elif raw[:4] == b"RIFF" and raw[8:12] == b"WEBP":
            mime = "image/webp"
        elif raw[:6] in (b"GIF87a", b"GIF89a"):
            mime = "image/gif"
        else:
            if ext in {".jpg", ".jpeg", ".jfif", ".jpe"}:
                mime = "image/jpeg"
            elif ext == ".png":
                mime = "image/png"
            elif ext == ".webp":
                mime = "image/webp"
            elif ext == ".gif":
                mime = "image/gif"

        if mime is None:
            return None, None

        b64 = base64.b64encode(raw).decode("utf-8")
        return f"data:{mime};base64,{b64}", mime
    except Exception as e:
        print("Skipping unreadable image:", path, e)
        return None, None

def is_candidate_image_file(path):
    base = os.path.basename(path).lower()
    ext = os.path.splitext(base)[1].lower()

    if ext in {".py", ".csv", ".joblib", ".txt", ".pbix", ".pdf", ".json", ".zip", ".xlsx"}:
        return False
    if "_rf_model" in base or "dataset" in base or "requirements" in base:
        return False
    if ext == "" or ext in ALLOWED_EXTS:
        return os.path.isfile(path)
    return False

def build_logo_html():
    search_dirs = [".", "outputs", "docs", "../", "../docs", "../dashboard"]
    patterns = ["eusav_logo.*", "*logo*.png", "*logo*.jpg", "*logo*.jpeg", "*eusav*.png", "*eusav*.jpg", "eusav_logo"]
    for d in search_dirs:
        if not os.path.isdir(d):
            continue
        for pat in patterns:
            for path in glob.glob(os.path.join(d, pat)):
                if is_candidate_image_file(path):
                    data_uri, mime = encode_image_path(path)
                    if data_uri:
                        print("Logo embedded from:", path, "| MIME:", mime)
                        return f'<img src="{data_uri}" alt="EuSaV Biotech Logo" class="logo-img">'
    print("Logo image not found — using text badge.")
    return '<div class="logo-fallback">EuSaV</div>'

def build_crop_img_html(name_variants, alt_text, fallback_emoji):
    search_dirs = [".", "outputs", "docs", "../", "../docs"]
    for d in search_dirs:
        if not os.path.isdir(d):
            continue
        try:
            entries = os.listdir(d)
        except Exception:
            continue
        for entry in entries:
            full_path = os.path.join(d, entry)
            if not is_candidate_image_file(full_path):
                continue
            stem = os.path.splitext(entry)[0].lower()
            if stem in name_variants:
                data_uri, mime = encode_image_path(full_path)
                if data_uri:
                    print(f"Crop image ({alt_text}) embedded from: {full_path} | MIME: {mime}")
                    return f'<img src="{data_uri}" alt="{alt_text}" class="crop-img">'

    for d in search_dirs:
        if not os.path.isdir(d):
            continue
        for v in name_variants:
            for path in glob.glob(os.path.join(d, v + "*")):
                if is_candidate_image_file(path):
                    data_uri, mime = encode_image_path(path)
                    if data_uri:
                        print(f"Crop image ({alt_text}) embedded from: {path} | MIME: {mime}")
                        return f'<img src="{data_uri}" alt="{alt_text}" class="crop-img">'

    print(f"Crop image ({alt_text}) not found — using emoji fallback.")
    return f'<span class="crop-emoji">{fallback_emoji}</span>'

LOGO_HTML = build_logo_html()
MAIZE_IMG = build_crop_img_html({"maize", "corn"}, "Maize", "🌽")
SORGHUM_IMG = build_crop_img_html({"sorgum", "sorghum"}, "Sorghum", "🌾")
MILLET_IMG = build_crop_img_html({"millet"}, "Millet", "🌱")

# Raw string preserves JavaScript escapes like \r\n and \s+
HTML_PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>EuSaV Biotech — Malawi Crop Yield Scenario Predictor</title>
<style>
  :root {
    --green-dark: #083d26;
    --green-main: #0f7a4b;
    --green-mid: #4fa77c;
    --green-soft: #d8ede0;
    --green-panel: #e6f3ea;
    --green-bg: #dcebe2;
    --green-card: #d4e9dc;
    --card: #f2f8f4;
    --text: #12251b;
    --muted: #4f685b;
    --border: #bfd8c9;
    --red: #b42318;
    --red-bg: #fef3f2;
    --amber: #b54708;
    --amber-bg: #fffaeb;
    --blue: #175cd3;
    --blue-bg: #eaf4fd;
  }
  * { box-sizing: border-box; }
  body {
    font-family: 'Segoe UI Variable Display', 'Segoe UI', system-ui, -apple-system, Roboto, Helvetica, Arial, sans-serif;
    background: linear-gradient(180deg, #d6e9de 0%, #e3f0e8 100%);
    color: var(--text);
    margin: 0;
    padding: 26px 18px;
    min-height: 100vh;
    -webkit-font-smoothing: antialiased;
  }
  .wrap {
    max-width: 980px;
    margin: 0 auto;
    background: var(--card);
    border-radius: 18px;
    padding: 26px 32px 24px;
    box-shadow: 0 14px 36px rgba(8, 61, 38, 0.12);
    border: 1px solid var(--border);
  }
  .topbar {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 16px;
    padding-bottom: 18px;
    border-bottom: 1.5px solid var(--border);
    margin-bottom: 22px;
  }
  .brand { display: flex; align-items: center; gap: 14px; }
  .logo-img { height: 64px; width: auto; object-fit: contain; }
  .logo-fallback {
    width: 64px; height: 64px; border-radius: 12px; background: var(--green-dark);
    color: #fff; font-weight: 800; font-size: 16px;
    display: flex; align-items: center; justify-content: center;
  }
  h1 {
    margin: 0; color: var(--green-dark); font-size: 22px; font-weight: 800;
    letter-spacing: -0.02em; line-height: 1.2;
  }
  .sub { color: var(--muted); font-size: 13px; margin-top: 3px; }
  .badge {
    background: var(--green-soft); color: var(--green-dark); border: 1px solid var(--green-mid);
    padding: 6px 12px; border-radius: 999px; font-size: 11px; font-weight: 700;
    letter-spacing: 0.04em; text-transform: uppercase; white-space: nowrap;
  }
  .grid { display: grid; grid-template-columns: 1.15fr 1fr; gap: 18px; }
  .panel {
    background: var(--green-panel); border: 1px solid var(--border); border-radius: 14px; padding: 18px 20px;
  }
  .panel-title {
    font-size: 11px; font-weight: 800; text-transform: uppercase;
    letter-spacing: 0.08em; color: var(--green-dark); margin-bottom: 12px;
  }
  label {
    display: flex; justify-content: space-between; align-items: center;
    font-weight: 600; margin-top: 14px; font-size: 13.5px;
  }
  label:first-of-type { margin-top: 0; }
  input[type=range] { width: 100%; margin: 10px 0 4px; accent-color: var(--green-main); cursor: pointer; }
  .val { font-weight: 800; color: var(--green-main); font-variant-numeric: tabular-nums; }
  .presets { display: flex; gap: 8px; flex-wrap: wrap; margin-top: 14px; }
  .preset-btn {
    background: #ffffff; border: 1.2px solid var(--green-mid); color: var(--green-dark);
    padding: 6px 12px; border-radius: 8px; font-size: 12px; font-weight: 700; cursor: pointer;
  }
  .preset-btn:hover { background: var(--green-soft); }
  .summary-row {
    display: flex; justify-content: space-between; padding: 8px 0;
    border-bottom: 1px dashed #a8cbb6; font-size: 14px;
  }
  .summary-row:last-child { border-bottom: none; }
  .summary-label { color: var(--muted); font-weight: 500; }
  .summary-val { font-weight: 800; color: var(--green-dark); font-variant-numeric: tabular-nums; }
  .cards { display: grid; grid-template-columns: repeat(3, 1fr); gap: 14px; margin-top: 20px; }
  .card {
    background: var(--green-card); border: 1px solid var(--border); border-radius: 14px;
    padding: 18px 14px; text-align: center;
  }
  .card .lbl {
    font-size: 11px; font-weight: 800; text-transform: uppercase;
    letter-spacing: 0.05em; color: var(--green-dark);
  }
  .card .num {
    font-size: 30px; font-weight: 800; color: var(--green-dark); margin-top: 6px;
    font-variant-numeric: tabular-nums; letter-spacing: -0.02em;
  }
  .delta { font-size: 12px; font-weight: 700; margin-top: 4px; font-variant-numeric: tabular-nums; }
  .alert { margin-top: 18px; padding: 13px 16px; border-radius: 10px; font-weight: 700; font-size: 14px; }
  .drought { background: var(--red-bg); color: var(--red); border: 1px solid #fecdca; }
  .mild { background: var(--amber-bg); color: var(--amber); border: 1px solid #fedf89; }
  .good { background: var(--green-soft); color: var(--green-dark); border: 1px solid var(--green-mid); }
  .plain-box {
    margin-top: 16px; padding: 16px 20px; background: var(--green-panel); border: 1px solid var(--border);
    border-left: 5px solid var(--green-main); border-radius: 10px; font-size: 14px; line-height: 1.55; color: var(--text);
  }
  .plain-box h3 {
    margin: 0 0 8px 0; font-size: 13px; text-transform: uppercase;
    letter-spacing: 0.05em; color: var(--green-dark);
  }
  .plain-box p { margin: 0 0 8px 0; }
  .plain-box p:last-child { margin-bottom: 0; }
  .rec {
    margin-top: 14px; padding: 14px 18px; background: var(--blue-bg);
    border-left: 5px solid var(--blue); border-radius: 8px; font-size: 14px;
    display: flex; justify-content: space-between; align-items: center; gap: 12px; flex-wrap: wrap;
  }
  .btn-group { display: flex; gap: 8px; flex-wrap: wrap; align-items: center; }
  .csv-btn {
    background: var(--green-dark); color: #ffffff; border: none; padding: 9px 14px;
    border-radius: 8px; font-weight: 700; font-size: 12.5px; cursor: pointer; white-space: nowrap;
  }
  .csv-btn:hover { background: var(--green-main); }
  .txt-btn {
    background: #ffffff; color: var(--green-dark); border: 1.5px solid var(--green-dark);
    padding: 8px 14px; border-radius: 8px; font-weight: 700; font-size: 12.5px; cursor: pointer; white-space: nowrap;
  }
  .txt-btn:hover { background: var(--green-soft); }

  /* Planting Plan section */
  .plan-section {
    margin-top: 20px;
    background: var(--green-panel);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 18px 20px;
  }
  .plan-grid {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 14px;
    margin-top: 10px;
  }
  .plan-crop {
    background: #f6fbf8;
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 14px;
  }
  .crop-name {
    display: flex;
    align-items: center;
    gap: 10px;
    font-size: 12px;
    font-weight: 800;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: var(--green-dark);
    margin-bottom: 10px;
  }
  .crop-img {
    width: 38px;
    height: 38px;
    border-radius: 8px;
    object-fit: cover;
    border: 1px solid var(--border);
    background: var(--green-soft);
    flex-shrink: 0;
  }
  .crop-emoji {
    font-size: 22px;
    line-height: 1;
  }
  .area-input-row {
    display: flex;
    align-items: center;
    gap: 8px;
    margin-bottom: 10px;
  }
  .area-input-row label {
    margin: 0; font-size: 12px; color: var(--muted); font-weight: 600; flex: 1;
  }
  .area-input {
    width: 90px;
    padding: 7px 10px;
    border: 1.5px solid var(--green-mid);
    border-radius: 8px;
    font-size: 14px;
    font-weight: 700;
    color: var(--green-dark);
    text-align: right;
    background: #ffffff;
  }
  .harvest-output {
    border-top: 1px dashed var(--border);
    padding-top: 10px;
    font-size: 13px;
    line-height: 1.5;
  }
  .harvest-output .big {
    font-size: 18px;
    font-weight: 800;
    color: var(--green-dark);
    font-variant-numeric: tabular-nums;
  }
  .harvest-output .sub-line {
    color: var(--muted);
    font-size: 12px;
  }
  .plan-total {
    margin-top: 14px;
    padding: 12px 16px;
    background: var(--green-soft);
    border: 1px solid var(--green-mid);
    border-radius: 10px;
    display: flex;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 10px;
    font-size: 14px;
    font-weight: 700;
    color: var(--green-dark);
  }
  .plan-note {
    margin-top: 8px;
    font-size: 11.5px;
    color: var(--muted);
  }

  .foot {
    margin-top: 20px; padding-top: 12px; border-top: 1.5px solid var(--border);
    font-size: 11.5px; color: var(--muted); display: flex; justify-content: space-between; flex-wrap: wrap; gap: 8px;
  }
  @media (max-width: 720px) {
    .grid, .cards, .plan-grid { grid-template-columns: 1fr; }
    .topbar { flex-direction: column; align-items: flex-start; }
  }
</style>
</head>
<body>
<div class="wrap">
  <div class="topbar">
    <div class="brand">
      __LOGO_HTML__
      <div>
        <h1>EuSaV Biotech — Climate Scenario Predictor</h1>
        <div class="sub">Malawi Drought &amp; Crop Yield AI Dashboard · Built on Family, Driven by Science</div>
      </div>
    </div>
    <div class="badge">MVP v1.8 · ERA5 + FAOSTAT 1961–2024</div>
  </div>

  <div class="grid">
    <div class="panel">
      <div class="panel-title">Climate Scenario Controls</div>
      <label>
        <span>Rainfall change vs baseline</span>
        <span class="val" id="rainVal">0%</span>
      </label>
      <input type="range" id="rain" min="-50" max="50" step="5" value="0">

      <label>
        <span>Mean temperature change</span>
        <span class="val" id="tempVal">+0.0 °C</span>
      </label>
      <input type="range" id="temp" min="-2" max="3" step="0.1" value="0">

      <div class="presets">
        <button class="preset-btn" onclick="setScenario(0, 0)">Reset (0%, +0.0°C)</button>
        <button class="preset-btn" onclick="setScenario(-30, 1.5)">Severe Drought (-30%, +1.5°C)</button>
        <button class="preset-btn" onclick="setScenario(20, 0.2)">Favorable (+20%, +0.2°C)</button>
      </div>
    </div>

    <div class="panel">
      <div class="panel-title">Scenario Summary</div>
      <div class="summary-row">
        <span class="summary-label">Annual Rainfall</span>
        <span class="summary-val" id="rainMm">-</span>
      </div>
      <div class="summary-row">
        <span class="summary-label">Mean Temperature</span>
        <span class="summary-val" id="tempC">-</span>
      </div>
      <div class="summary-row">
        <span class="summary-label">Rainfall Z-Score</span>
        <span class="summary-val" id="zscore">-</span>
      </div>
      <div class="summary-row">
        <span class="summary-label">Historical Rainfall Bounds</span>
        <span class="summary-val" id="bounds">-</span>
      </div>
    </div>
  </div>

  <div class="cards">
    <div class="card">
      <div class="lbl">Maize Predicted Yield</div>
      <div class="num" id="maize">-</div>
      <div class="delta" id="maizeDelta"></div>
    </div>
    <div class="card">
      <div class="lbl">Sorghum Predicted Yield</div>
      <div class="num" id="sorghum">-</div>
      <div class="delta" id="sorghumDelta"></div>
    </div>
    <div class="card">
      <div class="lbl">Millet Predicted Yield</div>
      <div class="num" id="millet">-</div>
      <div class="delta" id="milletDelta"></div>
    </div>
  </div>

  <div id="alertBox" class="alert good">Loading scenario...</div>

  <!-- Planting Plan & Total Harvest Estimator -->
  <div class="plan-section">
    <div class="panel-title">🧑‍🌾 Planting Plan &amp; Total Harvest Estimator</div>
    <div class="plan-grid">
      <div class="plan-crop">
        <div class="crop-name">__MAIZE_IMG__ <span>Maize</span></div>
        <div class="area-input-row">
          <label for="areaMaize">Planted area (ha)</label>
          <input class="area-input" type="number" id="areaMaize" min="0" step="0.5" value="1">
        </div>
        <div class="harvest-output">
          <div class="big" id="totalMaize">-</div>
          <div class="sub-line" id="bagsMaize">-</div>
        </div>
      </div>

      <div class="plan-crop">
        <div class="crop-name">__SORGHUM_IMG__ <span>Sorghum</span></div>
        <div class="area-input-row">
          <label for="areaSorghum">Planted area (ha)</label>
          <input class="area-input" type="number" id="areaSorghum" min="0" step="0.5" value="1">
        </div>
        <div class="harvest-output">
          <div class="big" id="totalSorghum">-</div>
          <div class="sub-line" id="bagsSorghum">-</div>
        </div>
      </div>

      <div class="plan-crop">
        <div class="crop-name">__MILLET_IMG__ <span>Millet</span></div>
        <div class="area-input-row">
          <label for="areaMillet">Planted area (ha)</label>
          <input class="area-input" type="number" id="areaMillet" min="0" step="0.5" value="1">
        </div>
        <div class="harvest-output">
          <div class="big" id="totalMillet">-</div>
          <div class="sub-line" id="bagsMillet">-</div>
        </div>
      </div>
    </div>

    <div class="plan-total">
      <span>Total Planted Area: <span id="totalArea">3.0</span> ha</span>
      <span>Total Estimated Harvest: <span id="totalHarvest">-</span></span>
    </div>
    <div class="plan-note">
      Note: Total harvest is calculated by multiplying the predicted national yield (kg/ha) by your entered planted area (ha), expressed in tonnes and 50 kg bags. This assumes uniform field conditions.
    </div>
  </div>

  <div class="plain-box">
    <h3>🗣️ What This Means in Plain English</h3>
    <div id="plainEnglishBox">Updating explanation...</div>
  </div>

  <div class="rec">
    <div id="recBox">Crop advisory will appear here.</div>
    <div class="btn-group">
      <button class="txt-btn" id="downloadTxtBtn" onclick="downloadScenarioTXT()">📄 Download Report (TXT)</button>
      <button class="csv-btn" id="downloadBtn" onclick="downloadScenarioCSV()">⬇ Download Scenario CSV</button>
    </div>
  </div>

  <div class="foot">
    <span>Sources: ERA5 (World Bank CCKP) &amp; FAOSTAT Malawi (1961–2024).</span>
    <span>Model: Crop-specific Random Forest · Month 2 adds DREB gene/variety traits. © EuSaV BIOTECH</span>
  </div>
</div>

<script>
const rain = document.getElementById('rain');
const temp = document.getElementById('temp');
const areaMaize = document.getElementById('areaMaize');
const areaSorghum = document.getElementById('areaSorghum');
const areaMillet = document.getElementById('areaMillet');
let lastData = null;

function setScenario(r, t) {
  rain.value = r;
  temp.value = t;
  update();
}

function getArea(el) {
  const v = parseFloat(el.value);
  return isNaN(v) || v < 0 ? 0 : v;
}

function buildPlainEnglish(d) {
  const rainDiff = Math.round(d.rain_mm - d.base_rain_mean);
  const tempDiff = (d.temp_mean - d.base_tmean).toFixed(1);
  const maizeDiff = Math.round(d.preds.maize - d.hist_means.maize);
  const sorghumDiff = Math.round(d.preds.sorghum - d.hist_means.sorghum);
  const milletDiff = Math.round(d.preds.millet - d.hist_means.millet);

  let rainPhrase = "";
  if (d.rain_delta <= -25) {
    rainPhrase = "This is a very dry, drought-like year (rainfall is well below the normal " + Math.round(d.base_rain_mean) + " mm).";
  } else if (d.rain_delta < 0) {
    rainPhrase = "This year is drier than normal by about " + Math.abs(d.rain_delta) + "% (" + Math.abs(rainDiff) + " mm less rain than usual).";
  } else if (d.rain_delta === 0) {
    rainPhrase = "Rainfall is at the normal historical level (about " + Math.round(d.base_rain_mean) + " mm).";
  } else {
    rainPhrase = "This year has more rain than normal (about " + Math.round(d.rain_mm) + " mm, up " + d.rain_delta + "%).";
  }

  let tempPhrase = "";
  if (d.temp_delta >= 1.5) {
    tempPhrase = "Temperatures are much hotter than usual (+" + tempDiff + "°C), which increases heat stress on crops.";
  } else if (d.temp_delta > 0.3) {
    tempPhrase = "Temperatures are warmer than usual (+" + tempDiff + "°C).";
  } else if (d.temp_delta < -0.3) {
    tempPhrase = "Temperatures are cooler than usual (" + tempDiff + "°C).";
  } else {
    tempPhrase = "Temperatures are close to the normal historical average (" + d.temp_mean.toFixed(1) + "°C).";
  }

  let impactPhrase = "";
  if (d.risk_status === "Drought Risk") {
    impactPhrase = "For harvests: all three crops are predicted to fall below their long-term averages (Maize " +
      (maizeDiff >= 0 ? "+" : "") + maizeDiff + " kg/ha, Sorghum " + sorghumDiff + " kg/ha, Millet " + milletDiff +
      " kg/ha). Because rainfall is very low, farmers and planners should prepare for poor Maize harvests and prioritize drought-tolerant crops such as Sorghum and Millet, along with water-saving and early-planting measures.";
  } else if (d.risk_status === "Mild Dry Anomaly") {
    impactPhrase = "For harvests: conditions are slightly dry. Maize is predicted at " + Math.round(d.preds.maize) +
      " kg/ha (" + (maizeDiff >= 0 ? "+" : "") + maizeDiff + " vs normal), while Sorghum is " + Math.round(d.preds.sorghum) +
      " kg/ha. Farmers can reduce risk by planting early-maturing Maize varieties or diversifying with Sorghum.";
  } else {
    impactPhrase = "For harvests: rainfall is adequate. Maize is predicted at " + Math.round(d.preds.maize) +
      " kg/ha (" + (maizeDiff >= 0 ? "+" : "") + maizeDiff + " vs normal), making Maize the primary recommended crop under this scenario, with Sorghum and Millet as backup options.";
  }

  return "<p><b>Weather:</b> " + rainPhrase + " " + tempPhrase + "</p>" +
         "<p><b>Harvest &amp; Advice:</b> " + impactPhrase + "</p>";
}

function updateHarvestEstimates(d) {
  const aM = getArea(areaMaize);
  const aS = getArea(areaSorghum);
  const aL = getArea(areaMillet);

  const prodM_kg = d.preds.maize * aM;
  const prodS_kg = d.preds.sorghum * aS;
  const prodL_kg = d.preds.millet * aL;

  d.plan = {
    maize_ha: aM,
    sorghum_ha: aS,
    millet_ha: aL,
    maize_total_kg: Math.round(prodM_kg),
    sorghum_total_kg: Math.round(prodS_kg),
    millet_total_kg: Math.round(prodL_kg),
    total_area_ha: +(aM + aS + aL).toFixed(1),
    total_harvest_kg: Math.round(prodM_kg + prodS_kg + prodL_kg)
  };

  const fmtTons = kg => (kg / 1000).toFixed(2) + ' tonnes';
  const fmtBags = kg => Math.round(kg / 50).toLocaleString() + ' × 50 kg bags';

  document.getElementById('totalMaize').textContent = fmtTons(prodM_kg);
  document.getElementById('bagsMaize').textContent = Math.round(prodM_kg).toLocaleString() + ' kg (' + fmtBags(prodM_kg) + ')';

  document.getElementById('totalSorghum').textContent = fmtTons(prodS_kg);
  document.getElementById('bagsSorghum').textContent = Math.round(prodS_kg).toLocaleString() + ' kg (' + fmtBags(prodS_kg) + ')';

  document.getElementById('totalMillet').textContent = fmtTons(prodL_kg);
  document.getElementById('bagsMillet').textContent = Math.round(prodL_kg).toLocaleString() + ' kg (' + fmtBags(prodL_kg) + ')';

  document.getElementById('totalArea').textContent = (aM + aS + aL).toFixed(1);
  const totalKg = prodM_kg + prodS_kg + prodL_kg;
  document.getElementById('totalHarvest').textContent = fmtTons(totalKg) + ' (' + Math.round(totalKg).toLocaleString() + ' kg / ' + fmtBags(totalKg) + ')';
}

async function update() {
  const rVal = Number(rain.value);
  const tVal = Number(temp.value);
  document.getElementById('rainVal').textContent = (rVal >= 0 ? '+' : '') + rVal + '%';
  document.getElementById('tempVal').textContent = (tVal >= 0 ? '+' : '') + tVal.toFixed(1) + ' °C';

  const res = await fetch('/predict?rain_delta=' + rVal + '&temp_delta=' + tVal);
  const d = await res.json();
  lastData = d;

  document.getElementById('rainMm').textContent = Math.round(d.rain_mm).toLocaleString() + ' mm';
  document.getElementById('tempC').textContent = d.temp_mean.toFixed(2) + ' °C';
  document.getElementById('zscore').textContent = d.z_score.toFixed(2);
  document.getElementById('bounds').textContent = Math.round(d.rain_min) + '–' + Math.round(d.rain_max) + ' mm';

  ['maize', 'sorghum', 'millet'].forEach(c => {
    document.getElementById(c).textContent = Math.round(d.preds[c]).toLocaleString() + ' kg/ha';
    const diff = d.preds[c] - d.hist_means[c];
    const el = document.getElementById(c + 'Delta');
    el.textContent = (diff >= 0 ? '+' : '') + Math.round(diff).toLocaleString() + ' kg/ha vs hist. mean';
    el.style.color = diff >= 0 ? '#083d26' : '#b42318';
  });

  const box = document.getElementById('alertBox');
  if (d.z_score < -1.0) {
    box.className = 'alert drought';
    box.textContent = '🚨 Drought Risk: Rainfall Z-score < -1.0 (severe below-normal rainfall scenario).';
  } else if (d.z_score < 0) {
    box.className = 'alert mild';
    box.textContent = '⚠️ Mild dry anomaly (Z-score between -1.0 and 0).';
  } else {
    box.className = 'alert good';
    box.textContent = '✅ Normal / above-normal rainfall scenario (Z-score ≥ 0).';
  }

  const plainHtml = buildPlainEnglish(d);
  document.getElementById('plainEnglishBox').innerHTML = plainHtml;
  d.plain_english = plainHtml.replace(/<[^>]+>/g, ' ').replace(/\s+/g, ' ').trim();

  updateHarvestEstimates(d);
  document.getElementById('recBox').innerHTML = '<b>Crop Advisory (MVP Rule):</b> ' + d.recommendation;
}

function downloadScenarioCSV() {
  if (!lastData) return;
  const d = lastData;
  const header = [
    "Crop",
    "Planted_Area_ha",
    "Scenario_Predicted_Yield_kgha",
    "Estimated_Total_Harvest_kg",
    "Estimated_Total_Harvest_tonnes",
    "Estimated_50kg_Bags",
    "Historical_Mean_Yield_kgha",
    "Yield_Difference_kgha",
    "Rainfall_Change_pct",
    "Temp_Change_C",
    "Scenario_Rainfall_mm",
    "Scenario_Temp_Mean_C",
    "Rainfall_ZScore",
    "Risk_Status",
    "Crop_Advisory",
    "Plain_English_Summary"
  ];
  const crops = [
    ["Maize", "maize", "maize", d.plan.maize_ha, d.plan.maize_total_kg],
    ["Sorghum", "sorghum", "sorghum", d.plan.sorghum_ha, d.plan.sorghum_total_kg],
    ["Millet", "millet", "millet", d.plan.millet_ha, d.plan.millet_total_kg]
  ];
  const rows = [header];
  crops.forEach(([label, pKey, hKey, areaHa, totalKg]) => {
    const pred = Math.round(d.preds[pKey]);
    const hist = Math.round(d.hist_means[hKey]);
    const diff = pred - hist;
    rows.push([
      label,
      areaHa,
      pred,
      totalKg,
      (totalKg / 1000).toFixed(2),
      Math.round(totalKg / 50),
      hist,
      diff,
      d.rain_delta,
      d.temp_delta.toFixed(1),
      Math.round(d.rain_mm),
      d.temp_mean.toFixed(2),
      d.z_score.toFixed(2),
      d.risk_status,
      d.recommendation,
      d.plain_english || ""
    ]);
  });

  const csvContent = rows.map(r =>
    r.map(v => '"' + String(v).replace(/"/g, '""') + '"').join(",")
  ).join("\r\n");

  const blob = new Blob([csvContent], { type: "text/csv;charset=utf-8;" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  const sign = d.rain_delta >= 0 ? "plus" : "minus";
  a.download = "EuSaV_Scenario_Rain" + sign + Math.abs(d.rain_delta) + "pct_Temp" + d.temp_delta.toFixed(1) + "C.csv";
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  URL.revokeObjectURL(url);
}

function downloadScenarioTXT() {
  if (!lastData) return;
  const d = lastData;
  const now = new Date();
  const dateStr = now.toLocaleString();

  const maizeDiff = Math.round(d.preds.maize - d.hist_means.maize);
  const sorghumDiff = Math.round(d.preds.sorghum - d.hist_means.sorghum);
  const milletDiff = Math.round(d.preds.millet - d.hist_means.millet);

  const lines = [
    "============================================================",
    "EuSaV BIOTECH — MALAWI CLIMATE SCENARIO REPORT",
    "Built on Family, Driven by Science",
    "============================================================",
    "Generated: " + dateStr,
    "Model: Crop-Specific Random Forest (ERA5 + FAOSTAT Malawi 1961–2024)",
    "",
    "1. CLIMATE SCENARIO INPUTS",
    "------------------------------------------------------------",
    "Rainfall change vs baseline : " + (d.rain_delta >= 0 ? "+" : "") + d.rain_delta + "%",
    "Temperature change          : " + (d.temp_delta >= 0 ? "+" : "") + d.temp_delta.toFixed(1) + " °C",
    "Scenario Annual Rainfall    : " + Math.round(d.rain_mm) + " mm (historical mean: " + Math.round(d.base_rain_mean) + " mm)",
    "Scenario Mean Temperature   : " + d.temp_mean.toFixed(2) + " °C (historical mean: " + d.base_tmean.toFixed(2) + " °C)",
    "Rainfall Z-Score            : " + d.z_score.toFixed(2),
    "Risk Classification         : " + d.risk_status,
    "",
    "2. AI-PREDICTED YIELD & PLANTING PLAN ESTIMATE",
    "------------------------------------------------------------",
    "Crop     | Area(ha) | Pred Yield | Total Harvest       | vs Mean",
    "---------+----------+------------+---------------------+---------",
    "Maize    | " + String(d.plan.maize_ha).padEnd(8) + " | " + (Math.round(d.preds.maize) + " kg/ha").padEnd(10) + " | " + ((d.plan.maize_total_kg/1000).toFixed(2) + " t (" + Math.round(d.plan.maize_total_kg/50) + " bags)").padEnd(19) + " | " + (maizeDiff >= 0 ? "+" : "") + maizeDiff,
    "Sorghum  | " + String(d.plan.sorghum_ha).padEnd(8) + " | " + (Math.round(d.preds.sorghum) + " kg/ha").padEnd(10) + " | " + ((d.plan.sorghum_total_kg/1000).toFixed(2) + " t (" + Math.round(d.plan.sorghum_total_kg/50) + " bags)").padEnd(19) + " | " + (sorghumDiff >= 0 ? "+" : "") + sorghumDiff,
    "Millet   | " + String(d.plan.millet_ha).padEnd(8) + " | " + (Math.round(d.preds.millet) + " kg/ha").padEnd(10) + " | " + ((d.plan.millet_total_kg/1000).toFixed(2) + " t (" + Math.round(d.plan.millet_total_kg/50) + " bags)").padEnd(19) + " | " + (milletDiff >= 0 ? "+" : "") + milletDiff,
    "---------+----------+------------+---------------------+---------",
    "TOTAL    | " + String(d.plan.total_area_ha).padEnd(8) + " |            | " + ((d.plan.total_harvest_kg/1000).toFixed(2) + " t (" + Math.round(d.plan.total_harvest_kg/50) + " bags)"),
    "",
    "3. CROP ADVISORY (MVP RULE)",
    "------------------------------------------------------------",
    d.recommendation,
    "",
    "4. WHAT THIS MEANS IN PLAIN ENGLISH",
    "------------------------------------------------------------",
    d.plain_english || "",
    "",
    "5. NOTES & SCIENTIFIC LIMITATIONS",
    "------------------------------------------------------------",
    "- Total harvest estimates multiply national predicted yield (kg/ha) by user-entered planted area (ha).",
    "- Assumes uniform field conditions; does not account for district soil/management differences.",
    "- MVP based on national annual historical relationships (Millet FAOSTAT series starts 1978).",
    "- Random Forest models cannot extrapolate beyond historical climate/management range.",
    "- Month 2 integrates DREB gene / variety trial traits and district-level forecasts.",
    "- © EuSaV BIOTECH",
    "============================================================"
  ];

  const txtContent = lines.join("\r\n");
  const blob = new Blob([txtContent], { type: "text/plain;charset=utf-8;" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  const sign = d.rain_delta >= 0 ? "plus" : "minus";
  a.download = "EuSaV_Scenario_Report_Rain" + sign + Math.abs(d.rain_delta) + "pct_Temp" + d.temp_delta.toFixed(1) + "C.txt";
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  URL.revokeObjectURL(url);
}

rain.addEventListener('input', update);
temp.addEventListener('input', update);
areaMaize.addEventListener('input', () => { if (lastData) updateHarvestEstimates(lastData); });
areaSorghum.addEventListener('input', () => { if (lastData) updateHarvestEstimates(lastData); });
areaMillet.addEventListener('input', () => { if (lastData) updateHarvestEstimates(lastData); });
update();
</script>
</body>
</html>
""".replace("__LOGO_HTML__", LOGO_HTML).replace("__MAIZE_IMG__", MAIZE_IMG).replace("__SORGHUM_IMG__", SORGHUM_IMG).replace("__MILLET_IMG__", MILLET_IMG)

class Handler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        return

    def do_GET(self):
        parsed = urlparse(self.path)
        if parsed.path == "/":
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            self.wfile.write(HTML_PAGE.encode("utf-8"))
            return

        if parsed.path == "/predict":
            qs = parse_qs(parsed.query)
            rain_delta = float(qs.get("rain_delta", [0])[0])
            temp_delta = float(qs.get("temp_delta", [0])[0])

            rain_mm = BASELINE["rain_mean"] * (1 + rain_delta / 100.0)
            tmean = BASELINE["tmean"] + temp_delta
            tmax = BASELINE["tmax"] + temp_delta
            tmin = BASELINE["tmin"] + temp_delta
            z = (rain_mm - BASELINE["rain_mean"]) / BASELINE["rain_std"]

            X = pd.DataFrame([[rain_mm, tmean, tmax, tmin]], columns=features)
            preds = {crop.lower(): float(model.predict(X)[0]) for crop, model in models.items()}

            if z < -1.0:
                risk_status = "Drought Risk"
                rec = "Sorghum / Millet (drought-tolerant cereals preferred under severe deficit)."
            elif z < 0:
                risk_status = "Mild Dry Anomaly"
                rec = "Sorghum or early-maturing Maize varieties."
            else:
                risk_status = "Normal / Above-Normal"
                rec = "Maize (favorable rainfall scenario)."

            payload = {
                "rain_delta": rain_delta,
                "temp_delta": temp_delta,
                "rain_mm": rain_mm,
                "rain_min": BASELINE["rain_min"],
                "rain_max": BASELINE["rain_max"],
                "base_rain_mean": BASELINE["rain_mean"],
                "base_tmean": BASELINE["tmean"],
                "temp_mean": tmean,
                "z_score": z,
                "risk_status": risk_status,
                "preds": preds,
                "hist_means": {
                    "maize": BASELINE["maize_mean"],
                    "sorghum": BASELINE["sorghum_mean"],
                    "millet": BASELINE["millet_mean"],
                },
                "recommendation": rec,
            }
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(payload).encode("utf-8"))
            return

        self.send_response(404)
        self.end_headers()

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8000))
    host = "0.0.0.0" if os.environ.get("PORT") else "localhost"
    url = f"http://localhost:{port}"
    print(f"EuSaV MVP Web Dashboard running on {host}:{port}")
    if not os.environ.get("PORT"):
        webbrowser.open(url)
    ThreadingHTTPServer((host, port), Handler).serve_forever()
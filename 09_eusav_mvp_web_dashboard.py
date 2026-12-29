import os
import glob
import json
import base64
import joblib
import webbrowser
import pandas as pd
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from urllib.parse import urlparse, parse_qs

# 1. Load clean dataset & saved models
OUT_DIR = "outputs" if os.path.exists("outputs") else "../outputs"
df = pd.read_csv(os.path.join(OUT_DIR, "malawi_ml_dataset.csv"))

features = ["Rainfall_mm", "Temp_Mean_C", "Temp_Max_C", "Temp_Min_C"]
models = {
    "Maize": joblib.load(os.path.join(OUT_DIR, "models", "maize_rf_model.joblib")),
    "Sorghum": joblib.load(os.path.join(OUT_DIR, "models", "sorghum_rf_model.joblib")),
    "Millet": joblib.load(os.path.join(OUT_DIR, "models", "millet_rf_model.joblib")),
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

# 2. Auto-detect and Base64-embed EuSaV logo (works 100% offline)
def build_logo_html():
    search_dirs = [".", "../", "../docs", "../dashboard", "docs"]
    patterns = ["eusav_logo.*", "*logo*.png", "*logo*.jpg", "*logo*.jpeg", "*eusav*.png", "*eusav*.jpg"]
    for d in search_dirs:
        if not os.path.isdir(d):
            continue
        for pat in patterns:
            matches = glob.glob(os.path.join(d, pat))
            for path in matches:
                ext = os.path.splitext(path)[1].lower()
                if ext in [".png", ".jpg", ".jpeg", ".webp"]:
                    mime = "image/png" if ext == ".png" else ("image/webp" if ext == ".webp" else "image/jpeg")
                    with open(path, "rb") as f:
                        b64 = base64.b64encode(f.read()).decode("utf-8")
                    print("Logo embedded from:", path)
                    return f'<img src="data:{mime};base64,{b64}" alt="EuSaV Biotech Logo" class="logo-img">'
    print("Logo image not found — using text badge. Save logo as 'eusav_logo.png' to show image.")
    return '<div class="logo-fallback">EuSaV</div>'

LOGO_HTML = build_logo_html()

HTML_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>EuSaV Biotech — Malawi Crop Yield Scenario Predictor</title>
<style>
  :root {
    --green-dark: #0b4f33;
    --green-main: #107c4f;
    --green-soft: #e8f3ec;
    --bg: #f2f6f3;
    --card: #ffffff;
    --text: #14261d;
    --muted: #5c7165;
    --border: #d7e5dc;
    --red: #b42318;
    --red-bg: #fef3f2;
    --amber: #b54708;
    --amber-bg: #fffaeb;
    --blue: #175cd3;
    --blue-bg: #eff8ff;
  }
  * { box-sizing: border-box; }
  body {
    font-family: 'Segoe UI Variable Display', 'Segoe UI', system-ui, -apple-system, Roboto, Helvetica, Arial, sans-serif;
    background: var(--bg);
    color: var(--text);
    margin: 0;
    padding: 26px 18px;
    -webkit-font-smoothing: antialiased;
  }
  .wrap {
    max-width: 980px;
    margin: 0 auto;
    background: var(--card);
    border-radius: 18px;
    padding: 26px 32px 24px;
    box-shadow: 0 12px 32px rgba(11, 79, 51, 0.08);
    border: 1px solid var(--border);
  }
  .topbar {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 16px;
    padding-bottom: 18px;
    border-bottom: 1px solid var(--border);
    margin-bottom: 22px;
  }
  .brand {
    display: flex;
    align-items: center;
    gap: 14px;
  }
  .logo-img {
    height: 64px;
    width: auto;
    object-fit: contain;
  }
  .logo-fallback {
    width: 64px;
    height: 64px;
    border-radius: 12px;
    background: var(--green-dark);
    color: #fff;
    font-weight: 800;
    font-size: 16px;
    display: flex;
    align-items: center;
    justify-content: center;
  }
  h1 {
    margin: 0;
    color: var(--green-dark);
    font-size: 22px;
    font-weight: 800;
    letter-spacing: -0.02em;
    line-height: 1.2;
  }
  .sub {
    color: var(--muted);
    font-size: 13px;
    margin-top: 3px;
  }
  .badge {
    background: var(--green-soft);
    color: var(--green-dark);
    border: 1px solid #bfdccb;
    padding: 6px 12px;
    border-radius: 999px;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 0.04em;
    text-transform: uppercase;
    white-space: nowrap;
  }
  .grid {
    display: grid;
    grid-template-columns: 1.15fr 1fr;
    gap: 18px;
  }
  .panel {
    background: #f8fbf9;
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 18px 20px;
  }
  .panel-title {
    font-size: 11px;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.07em;
    color: var(--muted);
    margin-bottom: 12px;
  }
  label {
    display: flex;
    justify-content: space-between;
    align-items: center;
    font-weight: 600;
    margin-top: 14px;
    font-size: 13.5px;
  }
  label:first-of-type { margin-top: 0; }
  input[type=range] {
    width: 100%;
    margin: 10px 0 4px;
    accent-color: var(--green-main);
    cursor: pointer;
  }
  .val {
    font-weight: 800;
    color: var(--green-main);
    font-variant-numeric: tabular-nums;
  }
  .presets {
    display: flex;
    gap: 8px;
    flex-wrap: wrap;
    margin-top: 14px;
  }
  .preset-btn {
    background: #ffffff;
    border: 1px solid #b9d4c3;
    color: var(--green-dark);
    padding: 6px 12px;
    border-radius: 8px;
    font-size: 12px;
    font-weight: 600;
    cursor: pointer;
  }
  .preset-btn:hover { background: var(--green-soft); }
  .summary-row {
    display: flex;
    justify-content: space-between;
    padding: 8px 0;
    border-bottom: 1px dashed #d2e3d8;
    font-size: 14px;
  }
  .summary-row:last-child { border-bottom: none; }
  .summary-label { color: var(--muted); font-weight: 500; }
  .summary-val {
    font-weight: 800;
    color: var(--green-dark);
    font-variant-numeric: tabular-nums;
  }
  .cards {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 14px;
    margin-top: 20px;
  }
  .card {
    background: var(--green-soft);
    border: 1px solid #c9e1d2;
    border-radius: 14px;
    padding: 18px 14px;
    text-align: center;
  }
  .card .lbl {
    font-size: 11px;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: var(--muted);
  }
  .card .num {
    font-size: 30px;
    font-weight: 800;
    color: var(--green-dark);
    margin-top: 6px;
    font-variant-numeric: tabular-nums;
    letter-spacing: -0.02em;
  }
  .delta {
    font-size: 12px;
    font-weight: 700;
    margin-top: 4px;
    font-variant-numeric: tabular-nums;
  }
  .alert {
    margin-top: 18px;
    padding: 13px 16px;
    border-radius: 10px;
    font-weight: 700;
    font-size: 14px;
  }
  .drought { background: var(--red-bg); color: var(--red); border: 1px solid #fecdca; }
  .mild { background: var(--amber-bg); color: var(--amber); border: 1px solid #fedf89; }
  .good { background: var(--green-soft); color: var(--green-dark); border: 1px solid #a6d9b9; }
  .plain-box {
    margin-top: 16px;
    padding: 16px 20px;
    background: #f8fafc;
    border: 1px solid #d0d5dd;
    border-left: 5px solid var(--green-main);
    border-radius: 10px;
    font-size: 14px;
    line-height: 1.55;
    color: #1d2939;
  }
  .plain-box h3 {
    margin: 0 0 8px 0;
    font-size: 13px;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: var(--green-dark);
  }
  .plain-box p { margin: 0 0 8px 0; }
  .plain-box p:last-child { margin-bottom: 0; }
  .rec {
    margin-top: 14px;
    padding: 14px 18px;
    background: var(--blue-bg);
    border-left: 5px solid var(--blue);
    border-radius: 8px;
    font-size: 14px;
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 12px;
    flex-wrap: wrap;
  }
  .csv-btn {
    background: var(--green-dark);
    color: #ffffff;
    border: none;
    padding: 9px 16px;
    border-radius: 8px;
    font-weight: 700;
    font-size: 13px;
    cursor: pointer;
    white-space: nowrap;
  }
  .csv-btn:hover { background: var(--green-main); }
  .foot {
    margin-top: 20px;
    padding-top: 12px;
    border-top: 1px solid var(--border);
    font-size: 11.5px;
    color: var(--muted);
    display: flex;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 8px;
  }
  @media (max-width: 720px) {
    .grid, .cards { grid-template-columns: 1fr; }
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
    <div class="badge">MVP v1.3 · ERA5 + FAOSTAT 1961–2024</div>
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

  <div class="plain-box">
    <h3>🗣️ What This Means in Plain English</h3>
    <div id="plainEnglishBox">Updating explanation...</div>
  </div>

  <div class="rec">
    <div id="recBox">Crop advisory will appear here.</div>
    <button class="csv-btn" id="downloadBtn" onclick="downloadScenarioCSV()">⬇ Download Scenario CSV</button>
  </div>

  <div class="foot">
    <span>Sources: ERA5 (World Bank CCKP) &amp; FAOSTAT Malawi (1961–2024).</span>
    <span>Model: Crop-specific Random Forest · Month 2 adds DREB gene/variety traits.</span>
  </div>
</div>

<script>
const rain = document.getElementById('rain');
const temp = document.getElementById('temp');
let lastData = null;

function setScenario(r, t) {
  rain.value = r;
  temp.value = t;
  update();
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
    el.style.color = diff >= 0 ? '#0b4f33' : '#b42318';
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
  d.plain_english = plainHtml.replace(/<[^>]+>/g, ' ').replace(/\\s+/g, ' ').trim();

  document.getElementById('recBox').innerHTML = '<b>Crop Advisory (MVP Rule):</b> ' + d.recommendation;
}

function downloadScenarioCSV() {
  if (!lastData) return;
  const d = lastData;
  const header = [
    "Crop",
    "Scenario_Predicted_Yield_kgha",
    "Historical_Mean_Yield_kgha",
    "Difference_kgha",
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
    ["Maize", "maize", "maize"],
    ["Sorghum", "sorghum", "sorghum"],
    ["Millet", "millet", "millet"]
  ];
  const rows = [header];
  crops.forEach(([label, pKey, hKey]) => {
    const pred = Math.round(d.preds[pKey]);
    const hist = Math.round(d.hist_means[hKey]);
    const diff = pred - hist;
    rows.push([
      label,
      pred,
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
  ).join("\\r\\n");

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

rain.addEventListener('input', update);
temp.addEventListener('input', update);
update();
</script>
</body>
</html>
""".replace("__LOGO_HTML__", LOGO_HTML)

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
    port = 8000
    url = f"http://localhost:{port}"
    print(f"EuSaV MVP Web Dashboard running at {url}")
    print("Press Ctrl+C to stop.")
    webbrowser.open(url)
    ThreadingHTTPServer(("localhost", port), Handler).serve_forever()
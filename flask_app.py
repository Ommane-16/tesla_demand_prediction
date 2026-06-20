"""
Tesla Delivery Prediction — Flask API
======================================
Endpoints:
  GET  /              → Health check + model info
  GET  /predict       → HTML form for single prediction
  POST /predict       → Single prediction
  POST /predict/batch → Batch predictions (list of inputs)
  GET  /metrics       → Last-trained model metrics
  GET  /features      → Feature names & label encoder classes
"""

from flask import Flask, request, jsonify, render_template_string
import joblib, json, traceback
import numpy  as np
import pandas as pd
from pathlib import Path

# ── App setup ─────────────────────────────────────────────────────────────────
app = Flask(__name__)

MODEL_PATH   = Path("outputs/tesla_model.pkl")
METRICS_PATH = Path("outputs/metrics.json")

# ── Load artefacts once at startup ────────────────────────────────────────────
artefacts = joblib.load(MODEL_PATH)
MODEL         = artefacts["model"]
SCALER        = artefacts["scaler"]
FEATURE_NAMES = artefacts["feature_names"]
LE_MAP        = artefacts["le_map"]

with open(METRICS_PATH) as f:
    METRICS = json.load(f)

print(f"✅ Model loaded  |  R²={METRICS.get('R2', 'N/A'):.4f}  "
      f"MAE={METRICS.get('MAE', 'N/A'):,.0f}")


# ── Preprocessing ─────────────────────────────────────────────────────────────
REQUIRED_FIELDS = [
    "Year", "Month", "Region", "Model", "Model_Category", "Vehicle_Segment",
    "Performance_Tier", "Avg_Price_USD", "Battery_Capacity_kWh", "Range_km",
    "Charging_Stations", "Seating_Capacity", "Model_Launch", "Years_In_Market",
    "Production_Efficiency", "Fulfillment_Rate", "Range_Per_kWh",
    "CO2_Per_Vehicle_tons", "CO2_Per_Vehicle_kg", "Revenue_Per_Charging_Station",
    "Model_Avg_Price_USD", "Model_Max_Battery_kWh", "Model_Max_Range_km",
]

def preprocess(d: dict) -> pd.DataFrame:
    quarter = f"Q{(int(d['Month'])-1)//3 + 1}"
    row = pd.DataFrame([{
        "Year"                        : d["Year"],
        "Month"                       : d["Month"],
        "Avg Price (USD)"             : d["Avg_Price_USD"],
        "Battery Capacity kWh"        : d["Battery_Capacity_kWh"],
        "Range (km)"                  : d["Range_km"],
        "Charging Stations"           : d["Charging_Stations"],
        "Seating Capacity"            : d["Seating_Capacity"],
        "Model Launch"                : d["Model_Launch"],
        "Years In Market"             : d["Years_In_Market"],
        "Production_Efficiency"       : d["Production_Efficiency"],
        "Fulfillment_Rate"            : d["Fulfillment_Rate"],
        "Range Per kWh"               : d["Range_Per_kWh"],
        "CO2 Per Vehicle tons"        : d["CO2_Per_Vehicle_tons"],
        "CO2 Per Vehicle kg"          : d["CO2_Per_Vehicle_kg"],
        "Revenue Per Charging Station": d["Revenue_Per_Charging_Station"],
        "Model Avg Price USD"         : d["Model_Avg_Price_USD"],
        "Model Max Battery kWh"       : d["Model_Max_Battery_kWh"],
        "Model Max Range km"          : d["Model_Max_Range_km"],
        "Region"                      : d["Region"],
        "Model"                       : d["Model"],
        "Model Category"              : d["Model_Category"],
        "Vehicle_Segment"             : d["Vehicle_Segment"],
        "Performance Tier"            : d["Performance_Tier"],
        "Quater"                      : quarter,
    }])

    # Feature engineering (mirrors notebook)
    row["Is_Q4"]          = (row["Quater"] == "Q4").astype(int)
    row["Quarter_num"]    = row["Quater"].str.replace("Q", "").astype(int)
    row["Month_sin"]      = np.sin(2 * np.pi * row["Month"] / 12)
    row["Month_cos"]      = np.cos(2 * np.pi * row["Month"] / 12)
    row["Year_norm"]      = row["Year"] - 2015
    row["Value_Score"]    = row["Range (km)"] / (row["Avg Price (USD)"] / 1_000)
    row["Battery_Util"]   = row["Range (km)"] / row["Battery Capacity kWh"].replace(0, np.nan)
    row["Maturity_Score"] = np.log1p(row["Years In Market"])
    row["CO2_per_kWh"]    = row["CO2 Per Vehicle kg"] / row["Battery Capacity kWh"].replace(0, np.nan)

    CAT_MAP = {
        "Region"         : "Region_enc",
        "Model"          : "Model_enc",
        "Model Category" : "Model Category_enc",
        "Vehicle_Segment": "Vehicle_Segment_enc",
        "Performance Tier":"Performance Tier_enc",
        "Quater"         : "Quater_enc",
    }
    for col, enc_col in CAT_MAP.items():
        if col in LE_MAP:
            try:
                row[enc_col] = LE_MAP[col].transform(row[col].astype(str))
            except ValueError:
                row[enc_col] = 0  # unknown category fallback
    row = row.drop(columns=list(CAT_MAP.keys()), errors="ignore")
    row = row.replace([np.inf, -np.inf], np.nan).fillna(0)
    row = row.reindex(columns=FEATURE_NAMES, fill_value=0)
    return row


def run_predict(data: dict) -> dict:
    """Validate → preprocess → scale → predict."""
    missing = [f for f in REQUIRED_FIELDS if f not in data]
    if missing:
        return {"error": f"Missing fields: {missing}"}
    row  = preprocess(data)
    pred = int(MODEL.predict(SCALER.transform(row))[0])
    quarter = f"Q{(int(data['Month'])-1)//3 + 1}"
    return {
        "predicted_deliveries": pred,
        "input_summary": {
            "model"   : data["Model"],
            "region"  : data["Region"],
            "year"    : data["Year"],
            "month"   : data["Month"],
            "quarter" : quarter,
        }
    }


# ── Routes ────────────────────────────────────────────────────────────────────
HOME_HTML = """
<!DOCTYPE html>
<html>
<head>
  <title>Tesla Delivery Prediction API</title>
  <style>
    * { box-sizing: border-box; margin: 0; padding: 0; }
    body { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
           background: #171A20; color: #f4f4f4; padding: 40px; }
    h1   { color: #E31937; font-size: 2rem; margin-bottom: 8px; }
    h2   { color: #5C9EAD; font-size: 1.1rem; margin: 24px 0 10px; }
    p    { color: #aaa; margin-bottom: 16px; font-size: 0.95rem; }
    .card { background: #393C41; border-radius: 10px; padding: 20px;
            margin-bottom: 16px; border-left: 4px solid #E31937; }
    .badge { display: inline-block; background: #E31937; color: white;
             padding: 2px 10px; border-radius: 12px; font-size: 0.78rem;
             font-weight: bold; margin-right: 8px; }
    .badge.get  { background: #5C9EAD; }
    .badge.post { background: #E31937; }
    code { background: #1e2228; padding: 12px 16px; border-radius: 6px;
           display: block; font-size: 0.85rem; overflow-x: auto;
           color: #7EC699; margin-top: 8px; white-space: pre; }
    .kpi-row { display: flex; gap: 16px; flex-wrap: wrap; margin: 16px 0; }
    .kpi { background: #393C41; border-radius: 8px; padding: 16px 24px;
           text-align: center; border: 1px solid #555; min-width: 130px; }
    .kpi-val  { font-size: 1.6rem; font-weight: bold; color: #E31937; }
    .kpi-label{ font-size: 0.8rem; color: #aaa; margin-top: 4px; }
  </style>
</head>
<body>
  <h1>🚗 Tesla Delivery Prediction API</h1>
  <p>Production ML model — XGBoost with Optuna tuning</p>

  <div class="kpi-row">
    <div class="kpi"><div class="kpi-val">{{ r2 }}</div><div class="kpi-label">R² Score</div></div>
    <div class="kpi"><div class="kpi-val">{{ mae }}</div><div class="kpi-label">MAE (units)</div></div>
    <div class="kpi"><div class="kpi-val">{{ mape }}</div><div class="kpi-label">MAPE</div></div>
    <div class="kpi"><div class="kpi-val">{{ n_features }}</div><div class="kpi-label">Features</div></div>
  </div>

  <h2>Endpoints</h2>

  <div class="card">
    <span class="badge get">GET</span><strong>/</strong> — This page
  </div>

  <div class="card">
    <span class="badge get">GET</span><strong>/predict</strong> — HTML form for predictions
  </div>

  <div class="card">
    <span class="badge get">GET</span><strong>/metrics</strong> — Model performance metrics
  </div>

  <div class="card">
    <span class="badge get">GET</span><strong>/features</strong> — Feature names & valid categories
  </div>

  <div class="card">
    <span class="badge post">POST</span><strong>/predict</strong> — Single prediction (JSON)
    <code>{
  "Year": 2025, "Month": 10,
  "Region": "North America", "Model": "Model Y",
  "Model_Category": "Mass Market", "Vehicle_Segment": "Compact SUV",
  "Performance_Tier": "Mid", "Avg_Price_USD": 43990,
  "Battery_Capacity_kWh": 75, "Range_km": 530,
  "Charging_Stations": 2500, "Seating_Capacity": 5,
  "Model_Launch": 2020, "Years_In_Market": 5,
  "Production_Efficiency": 0.95, "Fulfillment_Rate": 0.97,
  "Range_Per_kWh": 7.1, "CO2_Per_Vehicle_tons": 0.0,
  "CO2_Per_Vehicle_kg": 0.0,
  "Revenue_Per_Charging_Station": 430000.0,
  "Model_Avg_Price_USD": 43990,
  "Model_Max_Battery_kWh": 82, "Model_Max_Range_km": 560
}</code>
  </div>

  <div class="card">
    <span class="badge post">POST</span><strong>/predict/batch</strong> — Multiple predictions
    <code>{ "records": [ {...}, {...} ] }</code>
  </div>
</body>
</html>
"""

PREDICT_FORM_HTML = """
<!DOCTYPE html>
<html>
<head>
  <title>Predict Tesla Deliveries</title>
  <style>
    * { box-sizing: border-box; margin: 0; padding: 0; }
    body { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
           background: #171A20; color: #f4f4f4; padding: 40px; }
    h1   { color: #E31937; margin-bottom: 8px; }
    .container { max-width: 800px; margin: 0 auto; }
    .form-group { margin-bottom: 20px; }
    label { display: block; margin-bottom: 5px; color: #5C9EAD; font-weight: bold; }
    input, select { width: 100%; padding: 10px; background: #393C41; border: 1px solid #555;
                    color: white; border-radius: 5px; font-size: 14px; }
    input:focus, select:focus { outline: none; border-color: #E31937; }
    button { background: #E31937; color: white; border: none; padding: 12px 30px;
             border-radius: 5px; font-size: 16px; cursor: pointer; font-weight: bold; }
    button:hover { background: #b8142e; }
    .result { margin-top: 30px; padding: 20px; background: #393C41; border-radius: 10px;
              border-left: 4px solid #E31937; }
    .prediction { font-size: 2rem; font-weight: bold; color: #E31937; margin: 10px 0; }
    .error { color: #ff6b6b; }
    .back { display: inline-block; margin-top: 20px; color: #5C9EAD; text-decoration: none; }
    .back:hover { text-decoration: underline; }
    .row { display: flex; gap: 20px; }
    .row .form-group { flex: 1; }
  </style>
</head>
<body>
  <div class="container">
    <h1>🔮 Predict Tesla Deliveries</h1>
    <p>Fill in the form below to get a delivery prediction</p>

    <form method="POST" action="/predict">
      <div class="row">
        <div class="form-group">
          <label>Year</label>
          <input type="number" name="Year" value="2025" required>
        </div>
        <div class="form-group">
          <label>Month (1-12)</label>
          <input type="number" name="Month" value="10" min="1" max="12" required>
        </div>
      </div>

      <div class="row">
        <div class="form-group">
          <label>Region</label>
          <input type="text" name="Region" value="North America" required>
        </div>
        <div class="form-group">
          <label>Model</label>
          <input type="text" name="Model" value="Model Y" required>
        </div>
      </div>

      <div class="row">
        <div class="form-group">
          <label>Model Category</label>
          <input type="text" name="Model_Category" value="Mass Market" required>
        </div>
        <div class="form-group">
          <label>Vehicle Segment</label>
          <input type="text" name="Vehicle_Segment" value="Compact SUV" required>
        </div>
      </div>

      <div class="row">
        <div class="form-group">
          <label>Performance Tier</label>
          <input type="text" name="Performance_Tier" value="Mid" required>
        </div>
        <div class="form-group">
          <label>Avg Price (USD)</label>
          <input type="number" name="Avg_Price_USD" value="43990" required>
        </div>
      </div>

      <div class="row">
        <div class="form-group">
          <label>Battery Capacity (kWh)</label>
          <input type="number" step="any" name="Battery_Capacity_kWh" value="75" required>
        </div>
        <div class="form-group">
          <label>Range (km)</label>
          <input type="number" step="any" name="Range_km" value="530" required>
        </div>
      </div>

      <div class="row">
        <div class="form-group">
          <label>Charging Stations</label>
          <input type="number" name="Charging_Stations" value="2500" required>
        </div>
        <div class="form-group">
          <label>Seating Capacity</label>
          <input type="number" name="Seating_Capacity" value="5" required>
        </div>
      </div>

      <div class="row">
        <div class="form-group">
          <label>Model Launch Year</label>
          <input type="number" name="Model_Launch" value="2020" required>
        </div>
        <div class="form-group">
          <label>Years In Market</label>
          <input type="number" step="any" name="Years_In_Market" value="5" required>
        </div>
      </div>

      <div class="row">
        <div class="form-group">
          <label>Production Efficiency</label>
          <input type="number" step="any" name="Production_Efficiency" value="0.95" required>
        </div>
        <div class="form-group">
          <label>Fulfillment Rate</label>
          <input type="number" step="any" name="Fulfillment_Rate" value="0.97" required>
        </div>
      </div>

      <div class="row">
        <div class="form-group">
          <label>Range Per kWh</label>
          <input type="number" step="any" name="Range_Per_kWh" value="7.1" required>
        </div>
        <div class="form-group">
          <label>CO2 Per Vehicle (tons)</label>
          <input type="number" step="any" name="CO2_Per_Vehicle_tons" value="0.0" required>
        </div>
      </div>

      <div class="row">
        <div class="form-group">
          <label>CO2 Per Vehicle (kg)</label>
          <input type="number" step="any" name="CO2_Per_Vehicle_kg" value="0.0" required>
        </div>
        <div class="form-group">
          <label>Revenue Per Charging Station</label>
          <input type="number" step="any" name="Revenue_Per_Charging_Station" value="430000" required>
        </div>
      </div>

      <div class="row">
        <div class="form-group">
          <label>Model Avg Price (USD)</label>
          <input type="number" step="any" name="Model_Avg_Price_USD" value="43990" required>
        </div>
        <div class="form-group">
          <label>Model Max Battery (kWh)</label>
          <input type="number" step="any" name="Model_Max_Battery_kWh" value="82" required>
        </div>
      </div>

      <div class="form-group">
        <label>Model Max Range (km)</label>
        <input type="number" step="any" name="Model_Max_Range_km" value="560" required>
      </div>

      <button type="submit">🚀 Predict Deliveries</button>
    </form>

    {% if result %}
    <div class="result">
      {% if result.error %}
        <h3>❌ Error</h3>
        <p class="error">{{ result.error }}</p>
      {% else %}
        <h3>📊 Prediction Result</h3>
        <div class="prediction">{{ "{:,}".format(result.predicted_deliveries) }} vehicles</div>
        <p><strong>Model:</strong> {{ result.input_summary.model }}<br>
        <strong>Region:</strong> {{ result.input_summary.region }}<br>
        <strong>Period:</strong> {{ result.input_summary.quarter }} {{ result.input_summary.year }}</p>
      {% endif %}
    </div>
    {% endif %}

    <a href="/" class="back">← Back to API Info</a>
  </div>
</body>
</html>
"""

@app.route("/", methods=["GET"])
def home():
    return render_template_string(HOME_HTML,
        r2        = f"{METRICS.get('R2', 0):.4f}",
        mae       = f"{METRICS.get('MAE', 0):,.0f}",
        mape      = f"{METRICS.get('MAPE', 0):.2f}%",
        n_features= len(FEATURE_NAMES),
    )


@app.route("/predict", methods=["GET"])
def predict_form():
    """Show HTML form for prediction"""
    return render_template_string(PREDICT_FORM_HTML, result=None)


@app.route("/predict", methods=["POST"])
def predict():
    try:
        # Check if form data (from HTML form) or JSON
        if request.form:
            data = {
                "Year": int(request.form.get("Year")),
                "Month": int(request.form.get("Month")),
                "Region": request.form.get("Region"),
                "Model": request.form.get("Model"),
                "Model_Category": request.form.get("Model_Category"),
                "Vehicle_Segment": request.form.get("Vehicle_Segment"),
                "Performance_Tier": request.form.get("Performance_Tier"),
                "Avg_Price_USD": float(request.form.get("Avg_Price_USD")),
                "Battery_Capacity_kWh": float(request.form.get("Battery_Capacity_kWh")),
                "Range_km": float(request.form.get("Range_km")),
                "Charging_Stations": float(request.form.get("Charging_Stations")),
                "Seating_Capacity": float(request.form.get("Seating_Capacity")),
                "Model_Launch": float(request.form.get("Model_Launch")),
                "Years_In_Market": float(request.form.get("Years_In_Market")),
                "Production_Efficiency": float(request.form.get("Production_Efficiency")),
                "Fulfillment_Rate": float(request.form.get("Fulfillment_Rate")),
                "Range_Per_kWh": float(request.form.get("Range_Per_kWh")),
                "CO2_Per_Vehicle_tons": float(request.form.get("CO2_Per_Vehicle_tons")),
                "CO2_Per_Vehicle_kg": float(request.form.get("CO2_Per_Vehicle_kg")),
                "Revenue_Per_Charging_Station": float(request.form.get("Revenue_Per_Charging_Station")),
                "Model_Avg_Price_USD": float(request.form.get("Model_Avg_Price_USD")),
                "Model_Max_Battery_kWh": float(request.form.get("Model_Max_Battery_kWh")),
                "Model_Max_Range_km": float(request.form.get("Model_Max_Range_km")),
            }
            result = run_predict(data)
            return render_template_string(PREDICT_FORM_HTML, result=result)
        else:
            # JSON request
            data = request.get_json(force=True)
            result = run_predict(data)
            if "error" in result:
                return jsonify({"status": "error", **result}), 400
            return jsonify({"status": "ok", **result})
    except Exception as e:
        if request.form:
            return render_template_string(PREDICT_FORM_HTML, result={"error": str(e)})
        return jsonify({"status": "error", "error": traceback.format_exc()}), 500


@app.route("/predict/batch", methods=["POST"])
def predict_batch():
    try:
        body    = request.get_json(force=True)
        records = body.get("records", [])
        if not records:
            return jsonify({"status": "error", "error": "'records' list is empty"}), 400

        results = []
        for i, rec in enumerate(records):
            r = run_predict(rec)
            r["index"] = i
            results.append(r)

        errors = [r for r in results if "error" in r]
        preds  = [r for r in results if "error" not in r]
        return jsonify({
            "status"      : "ok",
            "total"       : len(records),
            "success"     : len(preds),
            "failed"      : len(errors),
            "predictions" : preds,
            "errors"      : errors,
        })
    except Exception:
        return jsonify({"status": "error", "error": traceback.format_exc()}), 500


@app.route("/metrics", methods=["GET"])
def metrics():
    return jsonify({
        "status" : "ok",
        "metrics": {k: v for k, v in METRICS.items() if k not in ("cv_results", "best_params")},
        "best_params": METRICS.get("best_params", {}),
    })


@app.route("/features", methods=["GET"])
def features():
    return jsonify({
        "status"       : "ok",
        "feature_count": len(FEATURE_NAMES),
        "feature_names": FEATURE_NAMES,
        "valid_categories": {
            col: list(le.classes_) for col, le in LE_MAP.items()
        },
        "required_input_fields": REQUIRED_FIELDS,
    })


# ── Entry point ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("\n" + "═"*55)
    print("  Tesla Delivery Prediction — Flask API")
    print("  http://127.0.0.1:5000")
    print("  Prediction form: http://127.0.0.1:5000/predict")
    print("═"*55 + "\n")
    app.run(debug=True, host="0.0.0.0", port=5000)
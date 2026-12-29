
from flask import Flask, request, jsonify
from flask_cors import CORS
from catboost import CatBoostRegressor
import pandas as pd
from pathlib import Path

app = Flask(__name__)

# Izinkan frontend mengakses backend
CORS(app)

# Lokasi model
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model" / "catboost_tuned.cbm"

# Memuat model CatBoost Tuned
model = CatBoostRegressor()
model.load_model(str(MODEL_PATH))

FEATURES = [
    "Soil_Type",
    "Rainfall_mm",
    "Temperature_Celsius",
    "Fertilizer_Used",
    "Irrigation_Used",
    "Weather_Condition",
    "Days_to_Harvest"
]

@app.route("/", methods=["GET"])
def home():
    return jsonify({
        "status": "success",
        "message": "Rice Yield Prediction API is running",
        "model": "CatBoost Tuned"
    })

@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "healthy"})

@app.route("/api/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json()

        if not data:
            return jsonify({
                "success": False,
                "error": "Input JSON tidak ditemukan"
            }), 400

        missing = [f for f in FEATURES if f not in data]

        if missing:
            return jsonify({
                "success": False,
                "error": f"Fitur belum diisi: {missing}"
            }), 400

        row = {
            "Soil_Type": str(data["Soil_Type"]),
            "Rainfall_mm": float(data["Rainfall_mm"]),
            "Temperature_Celsius": float(data["Temperature_Celsius"]),
            "Fertilizer_Used": str(data["Fertilizer_Used"]),
            "Irrigation_Used": str(data["Irrigation_Used"]),
            "Weather_Condition": str(data["Weather_Condition"]),
            "Days_to_Harvest": int(data["Days_to_Harvest"])
        }

        X = pd.DataFrame([row], columns=FEATURES)

        prediction = float(model.predict(X)[0])

        return jsonify({
            "success": True,
            "prediction": round(prediction, 4),
            "unit": "ton/ha",
            "model": "CatBoost Tuned"
        })

    except (ValueError, TypeError) as e:
        return jsonify({
            "success": False,
            "error": str(e)
        }), 400

    except Exception as e:
        app.logger.exception("Prediction error")
        return jsonify({
            "success": False,
            "error": "Terjadi kesalahan pada proses prediksi"
        }), 500

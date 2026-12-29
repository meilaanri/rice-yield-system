
import json
import pandas as pd
from pathlib import Path
from http.server import BaseHTTPRequestHandler
from catboost import CatBoostRegressor

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "model" / "catboost_tuned.cbm"

model = CatBoostRegressor()
model.load_model(str(MODEL_PATH))

class handler(BaseHTTPRequestHandler):

    def do_POST(self):
        try:
            length = int(self.headers.get("Content-Length", 0))
            data = json.loads(self.rfile.read(length))

            row = {
                "Soil_Type": str(data["Soil_Type"]),
                "Rainfall_mm": float(data["Rainfall_mm"]),
                "Temperature_Celsius": float(data["Temperature_Celsius"]),
                "Fertilizer_Used": str(data["Fertilizer_Used"]),
                "Irrigation_Used": str(data["Irrigation_Used"]),
                "Weather_Condition": str(data["Weather_Condition"]),
                "Days_to_Harvest": int(data["Days_to_Harvest"])
            }

            columns = [
                "Soil_Type",
                "Rainfall_mm",
                "Temperature_Celsius",
                "Fertilizer_Used",
                "Irrigation_Used",
                "Weather_Condition",
                "Days_to_Harvest"
            ]

            X = pd.DataFrame([row], columns=columns)

            prediction = float(model.predict(X)[0])

            result = json.dumps({
                "success": True,
                "prediction": round(prediction, 4),
                "unit": "ton/ha"
            })

            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            self.wfile.write(result.encode())

        except Exception as e:
            self.send_response(400)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps({
                "success": False,
                "error": str(e)
            }).encode())

    def do_OPTIONS(self):
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()

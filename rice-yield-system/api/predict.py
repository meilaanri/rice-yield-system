
import json
from pathlib import Path
from http.server import BaseHTTPRequestHandler
from catboost import CatBoostRegressor

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "model" / "catboost_tuned.cbm"

model = CatBoostRegressor()
model.load_model(str(MODEL_PATH))

class handler(BaseHTTPRequestHandler):

    def send_json(self, status, data):
        result = json.dumps(data).encode("utf-8")

        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()
        self.wfile.write(result)

    def do_OPTIONS(self):
        self.send_json(200, {"success": True})

    def do_POST(self):
        try:
            length = int(self.headers.get("Content-Length", 0))
            data = json.loads(self.rfile.read(length))

            features = [
                str(data["Soil_Type"]),
                float(data["Rainfall_mm"]),
                float(data["Temperature_Celsius"]),
                str(data["Fertilizer_Used"]),
                str(data["Irrigation_Used"]),
                str(data["Weather_Condition"]),
                int(data["Days_to_Harvest"])
            ]

            prediction = float(model.predict([features])[0])

            self.send_json(200, {
                "success": True,
                "prediction": round(prediction, 4),
                "unit": "ton/ha",
                "model": "CatBoost Tuned"
            })

        except Exception as e:
            self.send_json(400, {
                "success": False,
                "error": str(e)
            })

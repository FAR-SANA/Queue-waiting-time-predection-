from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel
from typing import List
import numpy as np
import joblib
from tensorflow.keras.models import load_model

# ---------------- APP ----------------
app = FastAPI()

# ---------------- LOAD MODEL ----------------
try:
    model = load_model("best_model.h5")
    scaler = joblib.load("scaler.pkl")

    print("✅ Model Loaded Successfully")
    print("✅ Scaler Loaded Successfully")
    print("Model Input Shape:", model.input_shape)

except Exception as e:
    print("❌ Error Loading Model/Scaler:", e)

# ---------------- STATIC & TEMPLATES ----------------
app.mount("/static", StaticFiles(directory="static"), name="static")
templates = Jinja2Templates(directory="templates")

# ---------------- CONSTANT ----------------
SEQUENCE_LENGTH = 20

# ---------------- REQUEST MODEL ----------------
class PredictionRequest(BaseModel):
    data: List[float]

# ---------------- HOME PAGE ----------------
@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse(
        request=request,
        name="index.html"
    )

# ---------------- PREDICT ----------------
@app.post("/predict")
async def predict(request: PredictionRequest):
    try:
        values = np.array(
            request.data,
            dtype=np.float32
        ).reshape(-1, 1)

        scaled = scaler.transform(values)

        X = scaled.reshape(
            1,
            len(request.data),
            1
        )

        prediction_scaled = model.predict(
            X,
            verbose=0
        )

        prediction = scaler.inverse_transform(
            prediction_scaled
        )

        return {
            "predicted_time": round(
                float(prediction[0][0]),
                2
            )
        }

    except Exception as e:
        return JSONResponse(
            status_code=500,
            content={"error": str(e)}
        )
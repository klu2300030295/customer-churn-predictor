from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
import tensorflow as tf
import joblib
import pandas as pd

# --------------------------------------------------
# Create FastAPI App
# --------------------------------------------------

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --------------------------------------------------
# Serve Frontend Folder
# --------------------------------------------------

app.mount("/static", StaticFiles(directory="frontend"), name="static")

@app.get("/", response_class=HTMLResponse)
def serve_frontend():
    with open("frontend/index.html", "r", encoding="utf-8") as f:
        return f.read()

# --------------------------------------------------
# Load Model & Tools
# --------------------------------------------------

model = tf.keras.models.load_model("model.h5")
scaler = joblib.load("scaler.pkl")
contract_encoder = joblib.load("contract_encoder.pkl")

# --------------------------------------------------
# Prediction Endpoint
# --------------------------------------------------

@app.post("/predict")
def predict(data: dict):

    try:
        # -----------------------------
        # Input Validation
        # -----------------------------

        tenure = float(data["tenure"])
        monthly = float(data["MonthlyCharges"])
        total = float(data["TotalCharges"])
        contract_raw = data["Contract"]

        if tenure < 0:
            return {"error": "Tenure cannot be negative."}

        if monthly < 0 or monthly > 500:
            return {"error": "Monthly charges value unrealistic."}

        if total < 0 or total > 20000:
            return {"error": "Total charges value unrealistic."}

        # -----------------------------
        # Encode Contract
        # -----------------------------

        contract_encoded = contract_encoder.transform([contract_raw])[0]

        # -----------------------------
        # Prepare Model Input
        # -----------------------------

        input_df = pd.DataFrame([{
            "tenure": tenure,
            "MonthlyCharges": monthly,
            "TotalCharges": total,
            "Contract": contract_encoded
        }])

        input_scaled = scaler.transform(input_df)

        # -----------------------------
        # Predict
        # -----------------------------

        prediction_prob = float(model.predict(input_scaled)[0][0])

        # Improved thresholds
        if prediction_prob >= 0.70:
            prediction_label = "High Risk"
        elif prediction_prob >= 0.45:
            prediction_label = "Medium Risk"
        else:
            prediction_label = "Low Risk"

        # -----------------------------
        # Explanation aligned with probability
        # -----------------------------

        explanation = []

        if prediction_label == "High Risk":
            explanation.append("Customer shows strong churn probability pattern")

        elif prediction_label == "Medium Risk":
            explanation.append("Customer shows moderate churn indicators")

        else:
            explanation.append("Customer shows stable retention behavior")

        # Add feature-based reasoning
        if tenure < 6:
            explanation.append("Short tenure contributes to churn risk")

        if monthly > 85:
            explanation.append("Higher monthly billing increases churn tendency")

        if contract_raw == "Month-to-month":
            explanation.append("Flexible contract increases switching possibility")

        # -----------------------------
        # Action URL
        # -----------------------------

        if prediction_label == "High Risk":
            action_url = "https://www.yourcompany.com/retention-strategy"
        elif prediction_label == "Medium Risk":
            action_url = "https://www.yourcompany.com/engagement-plan"
        else:
            action_url = "https://www.yourcompany.com/customer-success"

        # -----------------------------
        # Return Response
        # -----------------------------

        return {
            "prediction": prediction_label,
            "churn_probability": round(prediction_prob, 4),
            "explanation": explanation,
            "action_url": action_url
        }

    except Exception as e:
        return {"error": str(e)}
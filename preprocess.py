import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler
import joblib
import os

 
def load_and_preprocess(path=r"C:\Users\hp\Downloads\archive (4)\WA_Fn-UseC_-Telco-Customer-Churn.csv"):

    # --------------------------------------------------
    # Detect CSV file if folder is provided
    # --------------------------------------------------
    if os.path.isdir(path):
        csv_files = [f for f in os.listdir(path) if f.endswith(".csv")]
        if not csv_files:
            raise FileNotFoundError("No CSV file found in the folder.")
        path = os.path.join(path, csv_files[0])

    print(f"Loading dataset from: {path}")

    # --------------------------------------------------
    # Load dataset
    # --------------------------------------------------
    df = pd.read_csv(path)

    # --------------------------------------------------
    # Ensure required columns exist
    # --------------------------------------------------
    required_columns = ["tenure", "MonthlyCharges", "TotalCharges", "Contract", "Churn"]
    for col in required_columns:
        if col not in df.columns:
            raise ValueError(f"Missing required column: {col}")

    # --------------------------------------------------
    # Clean and convert data
    # --------------------------------------------------

    # Convert TotalCharges to numeric
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

    # Drop rows with missing values
    df = df.dropna(subset=required_columns)

    # Keep only required columns
    df = df[required_columns]

    # --------------------------------------------------
    # Encode Contract
    # --------------------------------------------------
    contract_encoder = LabelEncoder()
    df["Contract"] = contract_encoder.fit_transform(df["Contract"])

    # Encode Target
    df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0})

    # --------------------------------------------------
    # Feature & Target Split
    # --------------------------------------------------
    X = df.drop("Churn", axis=1)
    y = df["Churn"]

    # --------------------------------------------------
    # Scaling
    # --------------------------------------------------
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # --------------------------------------------------
    # Save Preprocessing Objects
    # --------------------------------------------------
    joblib.dump(contract_encoder, "contract_encoder.pkl")
    joblib.dump(scaler, "scaler.pkl")
    joblib.dump(X.columns.tolist(), "feature_names.pkl")

    print(f"Dataset shape after cleaning: {df.shape}")
    print("Preprocessing completed successfully.")

    return X_scaled, y, X.columns
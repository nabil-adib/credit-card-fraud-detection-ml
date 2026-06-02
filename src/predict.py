import joblib
import pandas as pd

# Load trained model
model = joblib.load("models/fraud_rf_model.pkl")

# IMPORTANT:
# You must provide ALL 30 features exactly like training data
# (Time, V1–V28, Amount)

sample = pd.DataFrame([{
    "Time": 0.0,
    "V1": -1.3,
    "V2": 0.5,
    "V3": 1.2,
    "V4": -0.7,
    "V5": 0.3,
    "V6": -0.2,
    "V7": 0.4,
    "V8": -0.1,
    "V9": 0.6,
    "V10": -0.3,
    "V11": 0.9,
    "V12": -1.1,
    "V13": 0.2,
    "V14": -0.4,
    "V15": 0.1,
    "V16": -0.5,
    "V17": 0.3,
    "V18": -0.2,
    "V19": 0.4,
    "V20": 0.05,
    "V21": -0.01,
    "V22": 0.02,
    "V23": -0.03,
    "V24": 0.01,
    "V25": 0.1,
    "V26": -0.05,
    "V27": 0.02,
    "V28": -0.01,
    "Amount": 120.5
}])

# Predict probability of fraud
prob = model.predict_proba(sample)[0][1]

# Your tuned threshold
threshold = 0.31

prediction = int(prob > threshold)

print("Fraud probability:", prob)
print("Threshold:", threshold)
print("Fraud prediction (1 = fraud, 0 = normal):", prediction)
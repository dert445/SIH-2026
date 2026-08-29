import pandas as pd
import numpy as np
import joblib


# ============================================================
# 1. LOAD TRAINED MODEL
# ============================================================

MODEL_PATH = "final_osteoarthritis_model.pkl"

pipeline = joblib.load(MODEL_PATH)

print("=" * 65)
print("          OSTEOARTHRITIS RISK PREDICTION")
print("=" * 65)


# ============================================================
# 2. GET PATIENT INFORMATION
# ============================================================

print("\nEnter patient information:\n")

age = float(input("Age: "))
bmi = float(input("BMI: "))

occupation_risk_level = float(
    input("Occupation risk level: ")
)

latitude = float(input("Latitude: "))
longitude = float(input("Longitude: "))
elevation_m = float(input("Elevation (m): "))

squat_toilet = int(
    input("Squat toilet (0 = No, 1 = Yes): ")
)

diet_adequate = int(
    input("Diet adequate (0 = No, 1 = Yes): ")
)

hypertension = int(
    input("Hypertension (0 = No, 1 = Yes): ")
)

diabetes = int(
    input("Diabetes (0 = No, 1 = Yes): ")
)

sex = input("Sex: ")
bmi_category = input("BMI category: ")
occupation = input("Occupation: ")
topology = input("Topology: ")
state = input("State: ")
district = input("District: ")


# ============================================================
# 3. CREATE INPUT DATAFRAME
# ============================================================

patient = pd.DataFrame([{
    "age": age,
    "bmi": bmi,
    "occupation_risk_level": occupation_risk_level,
    "latitude": latitude,
    "longitude": longitude,
    "elevation_m": elevation_m,
    "squat_toilet": squat_toilet,
    "diet_adequate": diet_adequate,
    "hypertension": hypertension,
    "diabetes": diabetes,
    "sex": sex,
    "bmi_category": bmi_category,
    "occupation": occupation,
    "topology": topology,
    "state": state,
    "district": district
}])


# ============================================================
# 4. PREDICT ETA
# ============================================================

eta = pipeline.predict(patient)[0]


# ============================================================
# 5. ETA → PROBABILITIES
# ============================================================

p_early = 1 / (1 + np.exp(eta - 2.5))

p_severe = 1 / (1 + np.exp(4 - eta))

p_moderate = 1 - p_early - p_severe


# ============================================================
# 6. DETERMINE MOST LIKELY SEVERITY
# ============================================================

probabilities = {
    "Early": p_early,
    "Moderate": p_moderate,
    "Severe": p_severe
}

predicted_severity = max(
    probabilities,
    key=probabilities.get
)


# ============================================================
# 7. DISPLAY RESULTS
# ============================================================

print("\n")
print("=" * 65)
print("                    PREDICTION RESULT")
print("=" * 65)

print(f"\nRisk Score (η): {eta:.4f}")

print("\nSeverity probabilities:")

print(f"Early:       {p_early * 100:.2f}%")
print(f"Moderate:    {p_moderate * 100:.2f}%")
print(f"Severe:      {p_severe * 100:.2f}%")

print("\n" + "-" * 65)

print(f"Predicted Severity: {predicted_severity}")

print("-" * 65)

print("\nPrediction complete.")
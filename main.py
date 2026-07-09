mport joblib
import pandas as pd

# ============================================================
# CREDIT SCORING PREDICTION SYSTEM
# ============================================================

print("=" * 60)
print("             CREDIT SCORING PREDICTION SYSTEM")
print("=" * 60)

# ============================================================
# LOAD TRAINED MODEL
# ============================================================

try:
    model = joblib.load("credit_scoring_model.pkl")
    label_encoder = joblib.load("label_encoder.pkl")
    print("✅ Model loaded successfully!\n")
except FileNotFoundError:
    print("❌ Error: Model files not found.")
    print("Please run train_model.py first.")
    exit()

# ============================================================
# FUNCTION TO VALIDATE INPUT
# ============================================================

def get_float(prompt, minimum=0):
    while True:
        try:
            value = float(input(prompt))
            if value < minimum:
                print(f"Please enter a value greater than or equal to {minimum}.")
                continue
            return value
        except ValueError:
            print("Please enter a valid number.")

# ============================================================
# GET APPLICANT DETAILS
# ============================================================

print("Enter Applicant Details:\n")

age = get_float("Age: ", 18)
annual_income = get_float("Annual Income: ", 0)
outstanding_debt = get_float("Outstanding Debt: ", 0)
delayed_payments = get_float("Number of Delayed Payments: ", 0)

# ============================================================
# CREATE INPUT DATAFRAME
# ============================================================

applicant = pd.DataFrame([{
    "Age": age,
    "Annual_Income": annual_income,
    "Outstanding_Debt": outstanding_debt,
    "Num_of_Delayed_Payment": delayed_payments
}])

# ============================================================
# MAKE PREDICTION
# ============================================================

prediction = model.predict(applicant)[0]
probabilities = model.predict_proba(applicant)[0]

credit_score = label_encoder.inverse_transform([prediction])[0]
confidence = max(probabilities) * 100

# ============================================================
# DISPLAY RESULT
# ============================================================

print("\n" + "=" * 60)
print("                  PREDICTION RESULT")
print("=" * 60)

print(f"Predicted Credit Score : {credit_score}")
print(f"Confidence Score       : {confidence:.2f}%")

if credit_score.lower() == "good":
    print("Creditworthiness       : Excellent")
    print("Recommendation         : Eligible for Credit Approval")
elif credit_score.lower() == "standard":
    print("Creditworthiness       : Average")
    print("Recommendation         : Moderate Credit Risk")
else:
    print("Creditworthiness       : Poor")
    print("Recommendation         : High Credit Risk")

print("=" * 60)
print("Prediction completed successfully.")
print("=" * 60)

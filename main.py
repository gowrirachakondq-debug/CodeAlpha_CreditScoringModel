import joblib
import pandas as pd

# =====================================================================
# 1. LOAD THE TRAINED MODEL AND ENCODER
# =====================================================================
try:
    model = joblib.load('credit_scoring_model.pkl')
    label_encoder = joblib.load('label_encoder.pkl')
    print("Successfully loaded the trained Credit Scoring Model!\n")
except FileNotFoundError:
    print("Error: Model files not found. Please run 'train_model.py' first to train and save the model.")
    exit()

# =====================================================================
# 2. SIMULATE NEW APPLICANT DATA FOR PREDICTION
# =====================================================================
print("="*50)
print("          CREDITWORTHINESS PREDICTION SYSTEM          ")
print("="*50)

# Feel free to change these test values to see how the prediction changes!
new_applicant = {
    'Age': 28.0,
    'Annual_Income': 45000.0,
    'Outstanding_Debt': 1200.0,
    'Num_of_Delayed_Payment': 1.0
}

# Convert the dictionary to a pandas DataFrame (matching the structure used in training)
features = ['Age', 'Annual_Income', 'Outstanding_Debt', 'Num_of_Delayed_Payment']
input_df = pd.DataFrame([new_applicant], columns=features)

# =====================================================================
# 3. MAKE THE PREDICTION
# =====================================================================
# Predict the numerical class (0, 1, or 2)
predicted_class = model.predict(input_df)

# Decode the number back to its actual text label ('Good', 'Standard', 'Poor')
predicted_label = label_encoder.inverse_transform(predicted_class)[0]

# Display applicant details and results
print("\nApplicant Profiles:")
for key, value in new_applicant.items():
    print(f" -> {key}: {value}")

print("-"*50)
print(f"PREDICTED CREDIT SCORE CATEGORY: {predicted_label.upper()}")
print("="*50)
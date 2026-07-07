import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score
import joblib

# =====================================================================
# 1. LOAD THE DATASET
# =====================================================================
# Points directly to the file nested inside the 'data/train.csv' directory
csv_path = "data/train.csv/train.csv"
print(f"Loading dataset from: {csv_path}...")
data = pd.read_csv(csv_path)

# =====================================================================
# 2. DATA CLEANING & PREPROCESSING
# =====================================================================
print("Cleaning messy text characters from numerical columns...")

# List of numeric columns that were imported as 'str' (text) due to messy characters
cols_to_clean = ['Age', 'Annual_Income', 'Outstanding_Debt', 'Num_of_Delayed_Payment']

for col in cols_to_clean:
    # Remove any character that is NOT a digit or a decimal point (strips underscores, quotes, letters)
    data[col] = data[col].astype(str).str.replace(r'[^\d.]', '', regex=True)
    
    # Convert text strings to proper numeric types. Flawed entries turn into blank NaN fields
    data[col] = pd.to_numeric(data[col], errors='coerce')
    
    # Fill in blank fields automatically using the column's median value
    data[col] = data[col].fillna(data[col].median())

# Encode the credit score target labels ('Good', 'Standard', 'Poor') into numbers (0, 1, 2)
print("Encoding target credit score labels...")
label_encoder = LabelEncoder()
data['Credit_Score'] = label_encoder.fit_transform(data['Credit_Score'].astype(str))

# =====================================================================
# 3. SPLITTING FEATURES AND TARGETS
# =====================================================================
# Define the cleaned columns as our input features (X) and credit score as the target (y)
features = ['Age', 'Annual_Income', 'Outstanding_Debt', 'Num_of_Delayed_Payment']
X = data[features]
y = data['Credit_Score']

# Split the dataset: 80% for training the model, 20% for testing its performance
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print(f"\nDataset Ready:")
print(f" -> Training set size: {X_train.shape[0]} rows")
print(f" -> Testing set size:  {X_test.shape[0]} rows")

# =====================================================================
# 4. MODEL TRAINING
# =====================================================================
print("\nTraining Random Forest Classifier... (Using all CPU cores)")
# n_jobs=-1 utilizes your laptop's full processing power to train much faster
model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
model.fit(X_train, y_train)

# =====================================================================
# 5. EVALUATION METRICS (As per Internship instructions)
# =====================================================================
y_pred = model.predict(X_test)

print("\n" + "="*50)
print("             FINAL MODEL PERFORMANCE REPORT            ")
print("="*50)
print(f"Overall Model Accuracy: {accuracy_score(y_test, y_pred) * 100:.2f}%\n")

print("Detailed Metrics (Precision, Recall, F1-Score):")
# zero_division=0 safely handles edge cases where certain classes aren't predicted
print(classification_report(y_test, y_pred, target_names=[str(c) for c in label_encoder.classes_], zero_division=0))
print("="*50)

# =====================================================================
# 6. SAVE MODEL FOR SUBMISSION
# =====================================================================
print("\nSaving trained artifacts...")
joblib.dump(model, 'credit_scoring_model.pkl')
joblib.dump(label_encoder, 'label_encoder.pkl')
print("Saved successfully! Files created: 'credit_scoring_model.pkl' & 'label_encoder.pkl'")
print("\nTask 1 Code Execution Complete!")
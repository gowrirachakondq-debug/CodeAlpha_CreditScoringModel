import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    roc_auc_score,
    confusion_matrix
)

# ============================================================
# CREDIT SCORING MODEL
# ============================================================

print("=" * 60)
print("          CREDIT SCORING MODEL TRAINING")
print("=" * 60)

# ============================================================
# LOAD DATASET
# ============================================================

csv_path = "data/train.csv/train.csv"

print(f"\nLoading dataset from: {csv_path}")

data = pd.read_csv(csv_path, low_memory=False)

# ============================================================
# DATA PREPROCESSING
# ============================================================

print("\nCleaning dataset...")

columns_to_clean = [
    "Age",
    "Annual_Income",
    "Outstanding_Debt",
    "Num_of_Delayed_Payment"
]

for column in columns_to_clean:

    data[column] = (
        data[column]
        .astype(str)
        .str.replace(r"[^\d.]", "", regex=True)
    )

    data[column] = pd.to_numeric(
        data[column],
        errors="coerce"
    )

    data[column] = data[column].fillna(
        data[column].median()
    )

# ============================================================
# ENCODE TARGET
# ============================================================

print("Encoding Credit Score labels...")

label_encoder = LabelEncoder()

data["Credit_Score"] = label_encoder.fit_transform(
    data["Credit_Score"].astype(str)
)

# ============================================================
# FEATURES & TARGET
# ============================================================

features = [
    "Age",
    "Annual_Income",
    "Outstanding_Debt",
    "Num_of_Delayed_Payment"
]

X = data[features]
y = data["Credit_Score"]

# ============================================================
# TRAIN TEST SPLIT
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print(f"\nTraining Samples : {len(X_train)}")
print(f"Testing Samples  : {len(X_test)}")

# ============================================================
# TRAIN MODEL
# ============================================================

print("\nTraining Random Forest Classifier...")

model = RandomForestClassifier(
    n_estimators=200,
    random_state=42,
    n_jobs=-1
)

model.fit(X_train, y_train)

# ============================================================
# PREDICTION
# ============================================================

y_pred = model.predict(X_test)

y_prob = model.predict_proba(X_test)

# ============================================================
# EVALUATION
# ============================================================

accuracy = accuracy_score(y_test, y_pred)

roc_auc = roc_auc_score(
    y_test,
    y_prob,
    multi_class="ovr"
)

print("\n" + "=" * 60)
print("              MODEL PERFORMANCE")
print("=" * 60)

print(f"Accuracy : {accuracy * 100:.2f}%")
print(f"ROC-AUC  : {roc_auc:.4f}")

print("\nClassification Report\n")

print(
    classification_report(
        y_test,
        y_pred,
        target_names=label_encoder.classes_,
        zero_division=0
    )
)

print("Confusion Matrix\n")

print(confusion_matrix(y_test, y_pred))

print("=" * 60)

# ============================================================
# SAVE MODEL
# ============================================================

joblib.dump(model, "credit_scoring_model.pkl")
joblib.dump(label_encoder, "label_encoder.pkl")

print("\nModel saved successfully!")
print("Files created:")
print("✔ credit_scoring_model.pkl")
print("✔ label_encoder.pkl")

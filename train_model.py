import os
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)


# --------------------------------------------------
# 1. Load dataset
# --------------------------------------------------

data_path = "data/European_Bank.csv"

df = pd.read_csv(data_path)

print("Dataset loaded successfully.")
print("Dataset shape:", df.shape)


# --------------------------------------------------
# 2. Remove unnecessary columns
# --------------------------------------------------

remove_columns = [
    "Year",
    "CustomerId",
    "Surname"
]

df_model = df.drop(columns=remove_columns)


# --------------------------------------------------
# 3. Separate features and target
# --------------------------------------------------

X = df_model.drop(columns="Exited")
y = df_model["Exited"]


# --------------------------------------------------
# 4. Define feature types
# --------------------------------------------------

numeric_features = [
    "CreditScore",
    "Age",
    "Tenure",
    "Balance",
    "NumOfProducts",
    "HasCrCard",
    "IsActiveMember",
    "EstimatedSalary"
]

categorical_features = [
    "Geography",
    "Gender"
]


# --------------------------------------------------
# 5. Create preprocessing pipeline
# --------------------------------------------------

preprocessor = ColumnTransformer(
    transformers=[
        (
            "num",
            StandardScaler(),
            numeric_features
        ),
        (
            "cat",
            OneHotEncoder(handle_unknown="ignore"),
            categorical_features
        )
    ]
)


# --------------------------------------------------
# 6. Train-test split
# --------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("Training samples:", X_train.shape[0])
print("Testing samples :", X_test.shape[0])


# --------------------------------------------------
# 7. Create Gradient Boosting model
# --------------------------------------------------

gradient_boosting_pipeline = Pipeline(
    steps=[
        (
            "preprocessor",
            preprocessor
        ),
        (
            "model",
            GradientBoostingClassifier(
                n_estimators=100,
                learning_rate=0.1,
                max_depth=3,
                random_state=42
            )
        )
    ]
)


# --------------------------------------------------
# 8. Train model
# --------------------------------------------------

print("\nTraining Gradient Boosting model...")

gradient_boosting_pipeline.fit(
    X_train,
    y_train
)

print("Model training completed.")


# --------------------------------------------------
# 9. Make predictions
# --------------------------------------------------

y_pred = gradient_boosting_pipeline.predict(X_test)

y_probability = gradient_boosting_pipeline.predict_proba(
    X_test
)[:, 1]


# --------------------------------------------------
# 10. Calculate evaluation metrics
# --------------------------------------------------

accuracy = accuracy_score(y_test, y_pred)

precision = precision_score(
    y_test,
    y_pred
)

recall = recall_score(
    y_test,
    y_pred
)

f1 = f1_score(
    y_test,
    y_pred
)

roc_auc = roc_auc_score(
    y_test,
    y_probability
)


# --------------------------------------------------
# 11. Display results
# --------------------------------------------------

print("\n========================================")
print("Gradient Boosting Model Results")
print("========================================")

print(f"Accuracy  : {accuracy:.4f}")
print(f"Precision : {precision:.4f}")
print(f"Recall    : {recall:.4f}")
print(f"F1-Score  : {f1:.4f}")
print(f"ROC-AUC   : {roc_auc:.4f}")


# --------------------------------------------------
# 12. Save trained model
# --------------------------------------------------

os.makedirs("models", exist_ok=True)

model_path = "models/gradient_boosting_churn_model.pkl"

joblib.dump(
    gradient_boosting_pipeline,
    model_path
)

print("\nModel saved successfully.")
print("Saved to:", model_path)

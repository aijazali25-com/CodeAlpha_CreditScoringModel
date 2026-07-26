"""
CodeAlpha - Machine Learning Internship
Task 1: Credit Scoring Model
-----------------------------------------
Objective: Predict an individual's creditworthiness (good/bad credit risk)
using financial history data.

Author: [Your Name]
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report, roc_curve
)

np.random.seed(42)

# -------------------------------------------------------
# 1. CREATE / LOAD DATASET
# -------------------------------------------------------
# Simulated financial dataset (income, debts, payment history, etc.)
# This mimics real-world credit scoring datasets (e.g., German Credit Data)

n_samples = 2000

income = np.random.normal(50000, 20000, n_samples).clip(10000, 200000)
debt = np.random.normal(15000, 10000, n_samples).clip(0, 100000)
age = np.random.randint(18, 70, n_samples)
loan_amount = np.random.normal(20000, 12000, n_samples).clip(1000, 100000)
credit_history_length = np.random.randint(0, 30, n_samples)
num_late_payments = np.random.poisson(1.5, n_samples)
num_credit_lines = np.random.randint(1, 15, n_samples)
debt_to_income = debt / income

# Target variable: creditworthiness (1 = Good credit, 0 = Bad credit)
# Built from a logical scoring rule + random noise (simulates real-world risk factors)
risk_score = (
    -0.00002 * income
    + 0.00004 * debt
    + 0.05 * num_late_payments
    + 0.02 * debt_to_income * 100
    - 0.01 * credit_history_length
    - 0.03 * num_credit_lines * -1
    + np.random.normal(0, 1, n_samples)
)

threshold = np.percentile(risk_score, 70)
creditworthy = (risk_score < threshold).astype(int)  # 1 = good credit

df = pd.DataFrame({
    "income": income,
    "debt": debt,
    "age": age,
    "loan_amount": loan_amount,
    "credit_history_length": credit_history_length,
    "num_late_payments": num_late_payments,
    "num_credit_lines": num_credit_lines,
    "debt_to_income": debt_to_income,
    "creditworthy": creditworthy
})

df.to_csv("credit_data.csv", index=False)
print("Dataset created: credit_data.csv")
print(df.head())
print("\nClass distribution:\n", df["creditworthy"].value_counts())

# -------------------------------------------------------
# 2. DATA PREPROCESSING
# -------------------------------------------------------
X = df.drop("creditworthy", axis=1)
y = df["creditworthy"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# -------------------------------------------------------
# 3. MODEL TRAINING (3 classifiers compared)
# -------------------------------------------------------
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Decision Tree": DecisionTreeClassifier(max_depth=6, random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=200, max_depth=8, random_state=42)
}

results = {}

for name, model in models.items():
    if name == "Logistic Regression":
        model.fit(X_train_scaled, y_train)
        y_pred = model.predict(X_test_scaled)
        y_prob = model.predict_proba(X_test_scaled)[:, 1]
    else:
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1]

    results[name] = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred),
        "recall": recall_score(y_test, y_pred),
        "f1": f1_score(y_test, y_pred),
        "roc_auc": roc_auc_score(y_test, y_prob),
        "y_pred": y_pred,
        "y_prob": y_prob,
        "model": model
    }

# -------------------------------------------------------
# 4. RESULTS SUMMARY
# -------------------------------------------------------
print("\n===== MODEL PERFORMANCE COMPARISON =====")
summary_rows = []
for name, r in results.items():
    print(f"\n--- {name} ---")
    print(f"Accuracy : {r['accuracy']:.4f}")
    print(f"Precision: {r['precision']:.4f}")
    print(f"Recall   : {r['recall']:.4f}")
    print(f"F1-Score : {r['f1']:.4f}")
    print(f"ROC-AUC  : {r['roc_auc']:.4f}")
    summary_rows.append([name, r['accuracy'], r['precision'], r['recall'], r['f1'], r['roc_auc']])

summary_df = pd.DataFrame(summary_rows, columns=["Model", "Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"])
summary_df.to_csv("model_comparison_results.csv", index=False)
print("\nSaved comparison table to model_comparison_results.csv")

best_model_name = summary_df.sort_values("ROC-AUC", ascending=False).iloc[0]["Model"]
print(f"\nBest performing model: {best_model_name}")

# -------------------------------------------------------
# 5. VISUALIZATIONS
# -------------------------------------------------------
plt.style.use("default")

# 5a. ROC Curve comparison
plt.figure(figsize=(7, 6))
for name, r in results.items():
    fpr, tpr, _ = roc_curve(y_test, r["y_prob"])
    plt.plot(fpr, tpr, label=f"{name} (AUC = {r['roc_auc']:.3f})")
plt.plot([0, 1], [0, 1], "k--", label="Random Guess")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve - Model Comparison")
plt.legend()
plt.tight_layout()
plt.savefig("roc_curve.png", dpi=150)
plt.close()

# 5b. Confusion matrix for best model
best_pred = results[best_model_name]["y_pred"]
cm = confusion_matrix(y_test, best_pred)
plt.figure(figsize=(5, 4))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=["Bad Credit", "Good Credit"],
            yticklabels=["Bad Credit", "Good Credit"])
plt.title(f"Confusion Matrix - {best_model_name}")
plt.ylabel("Actual")
plt.xlabel("Predicted")
plt.tight_layout()
plt.savefig("confusion_matrix.png", dpi=150)
plt.close()

# 5c. Feature importance (Random Forest)
rf_model = results["Random Forest"]["model"]
importances = pd.Series(rf_model.feature_importances_, index=X.columns).sort_values(ascending=True)
plt.figure(figsize=(7, 5))
importances.plot(kind="barh", color="teal")
plt.title("Feature Importance - Random Forest")
plt.xlabel("Importance Score")
plt.tight_layout()
plt.savefig("feature_importance.png", dpi=150)
plt.close()

# 5d. Model comparison bar chart
plt.figure(figsize=(8, 5))
metrics_to_plot = ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"]
summary_df.set_index("Model")[metrics_to_plot].plot(kind="bar", figsize=(9, 5))
plt.title("Model Performance Comparison")
plt.ylabel("Score")
plt.xticks(rotation=0)
plt.legend(loc="lower right")
plt.tight_layout()
plt.savefig("model_comparison_chart.png", dpi=150)
plt.close()

print("\nAll charts saved: roc_curve.png, confusion_matrix.png, feature_importance.png, model_comparison_chart.png")
print("\nDone! Task 1 - Credit Scoring Model completed successfully.")

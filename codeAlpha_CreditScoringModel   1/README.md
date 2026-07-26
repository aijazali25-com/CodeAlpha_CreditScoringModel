# CodeAlpha_CreditScoringModel

## 📌 Task 1: Credit Scoring Model
**Internship:** Machine Learning — CodeAlpha

### 🎯 Objective
Predict an individual's creditworthiness (Good Credit vs Bad Credit) using past financial data such as income, debt, payment history, and credit history.

### 🛠 Approach
- Feature engineering from simulated financial history data
- Three classification algorithms trained and compared:
  - Logistic Regression
  - Decision Tree
  - Random Forest
- Model evaluation using **Accuracy, Precision, Recall, F1-Score, and ROC-AUC**

### 📂 Files in this Repository
| File | Description |
|------|-------------|
| `credit_scoring_model.py` | Main Python script (data generation, training, evaluation) |
| `credit_data.csv` | Generated dataset used for training/testing |
| `model_comparison_results.csv` | Performance metrics of all 3 models |
| `roc_curve.png` | ROC curve comparison chart |
| `confusion_matrix.png` | Confusion matrix of best-performing model |
| `feature_importance.png` | Feature importance (Random Forest) |
| `model_comparison_chart.png` | Bar chart comparing all model metrics |
| `Task1_Credit_Scoring_Report.pdf` | Full project report |

### 📊 Results Summary
| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|-------|----------|-----------|--------|----------|---------|
| Logistic Regression | 0.7975 | 0.8179 | 0.9143 | 0.8634 | 0.8502 |
| Decision Tree | 0.7925 | 0.7994 | 0.9393 | 0.8637 | 0.7992 |
| Random Forest | **0.8000** | 0.8125 | 0.9286 | **0.8667** | **0.8536** |

**Best Model: Random Forest** — highest overall Accuracy, F1-Score, and ROC-AUC.

### ▶ How to Run
```bash
pip install pandas numpy scikit-learn matplotlib seaborn
python credit_scoring_model.py
```

### 🧰 Tech Stack
Python, Pandas, NumPy, Scikit-learn, Matplotlib, Seaborn

---
**Internship:** CodeAlpha Machine Learning Program
**Website:** www.codealpha.tech

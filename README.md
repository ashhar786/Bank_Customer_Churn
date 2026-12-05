# Bank Customer Churn Risk Predictor
Predictive modeling and risk scoring for bank customer churn using machine learning.

## Project Overview

This project focuses on predicting customer churn in a banking dataset using Machine Learning.

The system predicts the probability that a customer may leave the bank and assigns a risk level based on the predicted churn probability.

The project also uses SHAP explainability to understand which customer features influence the model's predictions and provides an interactive Streamlit application for individual customer risk prediction.

---

## Project Objectives

- Analyze customer data using Exploratory Data Analysis (EDA).
- Identify important factors associated with customer churn.
- Build and compare multiple Machine Learning classification models.
- Select the best-performing model.
- Predict customer churn probability.
- Assign customers to Low, Medium, or High risk levels.
- Explain model predictions using feature importance and SHAP.
- Provide an interactive web application using Streamlit.

---

## Dataset

The project uses `European_Bank.csv`.

The dataset contains **10,000 customer records** and **14 columns**.

### Important Features

| Feature | Description |
|---|---|
| CreditScore | Customer credit score |
| Geography | Customer's country |
| Gender | Customer gender |
| Age | Customer age |
| Tenure | Number of years with the bank |
| Balance | Customer account balance |
| NumOfProducts | Number of bank products used |
| HasCrCard | Whether the customer has a credit card |
| IsActiveMember | Whether the customer is an active member |
| EstimatedSalary | Estimated customer salary |
| Exited | Churn target |

`Exited = 0` represents customers who stayed with the bank.

`Exited = 1` represents customers who churned.

---

## Exploratory Data Analysis

The dataset was analyzed to understand customer characteristics and their relationship with churn.

Important observations included:

- Germany had a higher observed churn rate than France and Spain.
- Customers in the 46–55 and 56–65 age groups showed high observed churn rates.
- Customers with 3 or 4 products showed very high observed churn rates, although these groups were relatively small.
- Inactive members had a higher observed churn rate than active members.
- Balance showed an association with churn, particularly for customers with very high balances.
- HasCrCard, Tenure, and EstimatedSalary showed relatively weak differences in observed churn rates.

---

## Data Preprocessing

The following preprocessing steps were performed:

- Removed `Year`.
- Removed `CustomerId` because it is an identifier.
- Removed `Surname`.
- Separated features and target variable.
- Used an 80/20 train-test split.
- Used stratification to maintain the churn distribution.
- Standardized numerical features using `StandardScaler`.
- Encoded categorical features using `OneHotEncoder`.
- Used a `ColumnTransformer` and Machine Learning pipelines.

The final model dataset contained **10 features** before categorical encoding.

---

## Machine Learning Models

Five classification models were trained and evaluated:

1. Logistic Regression
2. Decision Tree
3. Random Forest
4. Gradient Boosting
5. XGBoost

The models were evaluated using:

- Accuracy
- Precision
- Recall
- F1-Score
- ROC-AUC

---

## Model Comparison

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 0.8080 | 0.5891 | 0.1867 | 0.2836 | 0.7748 |
| Decision Tree | 0.8560 | 0.7874 | 0.4005 | 0.5309 | 0.8423 |
| Random Forest | 0.8565 | 0.7500 | 0.4423 | 0.5564 | 0.8484 |
| **Gradient Boosting** | **0.8690** | **0.7821** | **0.4939** | **0.6054** | **0.8702** |
| XGBoost | 0.8660 | 0.7837 | 0.4717 | 0.5890 | 0.8685 |

### Selected Model

**Gradient Boosting** was selected as the final model because it achieved the highest:

- Accuracy: **86.90%**
- Recall: **49.39%**
- F1-Score: **60.54%**
- ROC-AUC: **87.02%**

Its precision was also **78.21%**.

---

## Churn Risk Scoring

The trained model generates a churn probability between 0 and 1.

The probability is converted into a percentage and classified into three project-defined risk levels:

| Churn Probability | Risk Level |
|---|---|
| Below 30% | Low |
| 30% to below 60% | Medium |
| 60% or higher | High |

These thresholds are defined for this project and are not universal banking standards.

### Test Set Risk Distribution

| Risk Level | Customers | Percentage |
|---|---:|---:|
| Low | 1581 | 79.05% |
| Medium | 233 | 11.65% |
| High | 186 | 9.30% |

---

## Feature Importance

The Gradient Boosting model identified the following features as important for churn prediction:

- Age
- Number of Products
- Active Member Status
- Balance
- Germany
- Credit Score
- Estimated Salary
- Gender

Feature importance describes how useful a feature is to the trained model and should not be interpreted as proof of causation.

---

## SHAP Explainability

SHAP was used to explain the predictions of the Gradient Boosting model.

The SHAP analysis showed that important features included:

- Number of Products
- Age
- Active Member Status
- Germany
- Balance
- Gender
- Estimated Salary
- Credit Score

An individual SHAP waterfall analysis was also performed for a high-risk customer with a predicted churn probability of **74.92%**.

This helps explain which features contributed positively or negatively to the model's prediction.

---

## Streamlit Application

![Bank Customer Churn Risk Predictor]

The application predicts:
- Churn probability
- Risk level
- Retention recommendation

A Streamlit web application was developed for individual customer churn risk prediction.

Users can enter:

- Credit Score
- Geography
- Gender
- Age
- Tenure
- Balance
- Number of Products
- Credit Card Status
- Active Member Status
- Estimated Salary

The application returns:

- Churn Probability
- Risk Level
- Risk interpretation
- Retention recommendation

### Example

For a high-risk customer:

```text
Churn Probability: 74.92%
Risk Level: High
```

The application recommends prioritizing the customer for retention and personalized support.

---

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- XGBoost
- SHAP
- Joblib
- Streamlit
- Jupyter Notebook
- VS Code
- Git/GitHub

---

## Project Structure

```text
BANK_CUSTOMER_CHURN
│
├── .venv
│
├── data
│   └── European_Bank.csv
│
├── models
│   └── gradient_boosting_churn_model.pkl
│
├── notebooks
│   └── churn_analysis.ipynb
│
├── app.py
├── train_model.py
├── requirements.txt
└── README.md
```

---

## How to Run the Project

### 1. Clone the repository

```bash
git clone <your-github-repository-url>
```

### 2. Open the project

```bash
cd Bank_Customer_Churn
```

### 3. Create a virtual environment

```bash
python -m venv .venv
```

### 4. Activate the environment on Windows

```powershell
.venv\Scripts\activate
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

### 6. Run the Streamlit application

```bash
streamlit run app.py
```

---

## Project Outcome

The project successfully developed a Machine Learning based customer churn prediction system.

The final Gradient Boosting model achieved an ROC-AUC of **0.8702** and was integrated into a Streamlit application that provides individual customer churn probabilities and risk levels.

The project also includes SHAP-based explainability to make the model's predictions easier to understand.
```

### Step 2 — Save the README

Press:

**`Ctrl + S`**

Then your project should contain:

```text
D:\Bank_Customer_Churn
│
├── .venv
├── data
├── models
├── notebooks
├── app.py
├── train_model.py
├── requirements.txt
└── README.md
```

### One important point

In the README, I used your **actual model results and actual risk-distribution results**, rather than adding made-up performance numbers.

Once you've pasted and saved it, tell me **“README saved”**. Then we'll do the next important step: **cleaning/checking `train_model.py` and making sure the project can be run from the root folder**, before GitHub.


## Live Application

**Bank Customer Churn Risk Dashboard**

[Click here to open the live application](https://bankcustomerchurn-pexmeehj7nq9fkbvqhvsww.streamlit.app/)

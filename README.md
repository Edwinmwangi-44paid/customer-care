# Customer Care, Fraud Detection & Credit Risk

A machine learning repository containing three end-to-end Jupyter notebooks for customer churn prediction, mobile money fraud/anomaly detection, and credit risk / loan default modeling.

## Notebooks

### 1. Customer Care Churn Prediction ([customercare.ipynb](customercare.ipynb))

Predicts customer churn using synthetic transaction and support-ticket data:

- **Synthetic Data Generation**: 2,000 customers with `tenure_months`, `monthly_tx_count`, `avg_tx_value_kes`, `days_since_last_tx`, `support_tickets_90d`, `failed_tx_rate`, and a derived `churned` target.
- **Exploratory Data Analysis (EDA)**: Visualizes churn patterns across days since last transaction, 90-day support tickets, and average transaction value (KES).
- **Feature Engineering**: Adds `monthly_volume_kes` and `tx_per_tenure_month`.
- **Modeling & Evaluation**: Trains a balanced `RandomForestClassifier` (`n_estimators=150`, `max_depth=8`) with a stratified 75/25 train-test split, evaluated using ROC-AUC, a classification report, and feature importance plots.

### 2. Mobile Money Fraud & Anomaly Detection ([Mobile Money Fraud and Anomally datection.ipynb](Mobile%20Money%20Fraud%20and%20Anomally%20datection.ipynb))

Detects fraudulent mobile money transactions using imbalanced classification techniques:

- **Synthetic Data Generation**: 15,000 chronological transactions (`SEND_MONEY`, `PAYBILL`, `BUY_GOODS`, `WITHDRAW`) with `amount_kes`, `sender_balance_before`, `new_device_flag`, `pin_attempts`, and a derived `is_fraud` target.
- **Feature Engineering**: Extracts `hour`, `is_late_night`, `balance_drain_ratio`, `log_amount_kes`, `mins_since_prev_tx`, `amount_vs_user_avg`, and one-hot encoded transaction types.
- **Modeling & Evaluation**: Compares `LogisticRegression` (with `StandardScaler`) and `GradientBoostingClassifier` (`n_estimators=150`) on a 75/25 chronological split, evaluated with ROC-AUC, PR-AUC, Precision-Recall curves, and threshold-based confusion matrix metrics.

### 3. Credit Risk & Loan Default Prediction ([Credit Risk and loan.ipynb](Credit%20Risk%20and%20loan.ipynb))

Predicts loan default probability using synthetic borrower and mobile-inflow data:

- **Synthetic Data Generation**: 8,000 loans with `age`, `monthly_income_kes`, `loan_amount_kes`, `loan_term_months`, `past_repaid_loans`, `late_payment_12m`, `mobile_inflow_30d_kes`, `savings_consistency_score`, and a derived `defaulted` target.
- **Feature Engineering**: Adds `debt_to_income_ratio` and `inflow_to_loan_ratio`.
- **Modeling & Evaluation**: Tunes a `HistGradientBoostingClassifier` using `GridSearchCV` with 5-fold `StratifiedKFold`, evaluated on a stratified 75/25 split using ROC-AUC, Brier score, and observed default rate by predicted risk tier.

## Tech Stack

- Python 3.13+
- `numpy`
- `pandas`
- `matplotlib`
- `scikit-learn`

## Getting Started

1. Clone the repository:
   ```bash
   git clone https://github.com/Edwinmwangi-44paid/customer-care.git
   cd customer-care
   ```

2. Install dependencies:
   ```bash
   pip install matplotlib numpy pandas scikit-learn
   ```

3. Open and run either notebook in Jupyter, VS Code, or Antigravity.

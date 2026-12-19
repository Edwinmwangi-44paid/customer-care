# Customer Care Churn Prediction

A machine learning notebook for predicting customer churn using synthetic transaction and support-ticket data, exploratory data analysis, feature engineering, and a Random Forest classifier.

## Overview

[customercare.ipynb](customercare.ipynb) walks through an end-to-end churn prediction workflow:

1. **Synthetic Data Generation**: Generates a dataset of 2,000 customers with behavioral and transactional features (`tenure_months`, `monthly_tx_count`, `avg_tx_value_kes`, `days_since_last_tx`, `support_tickets_90d`, `failed_tx_rate`) and a derived `churned` target.
2. **Exploratory Data Analysis (EDA)**: Visualizes churn patterns across days since last transaction, 90-day support tickets, and average transaction value (KES).
3. **Feature Engineering**: Adds `monthly_volume_kes` and `tx_per_tenure_month`.
4. **Modeling & Evaluation**: Trains a balanced `RandomForestClassifier` (`n_estimators=150`, `max_depth=8`) with a stratified 75/25 train-test split, evaluated using ROC-AUC, a classification report, and feature importance plots.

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

3. Open and run `customercare.ipynb` in Jupyter, VS Code, or Antigravity.

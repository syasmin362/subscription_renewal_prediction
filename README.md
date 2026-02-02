# Predicting Subscription Renewals Before the Billing Cycle

## Overview

For subscription-based businesses, retaining existing customers is just as important as acquiring new ones.  
This project builds a **binary classification model** to predict whether a customer will **renew their subscription in the upcoming billing cycle**.

Rather than focusing only on accuracy, the emphasis is on **decision-making**. In many real-world settings, the cost of missing a customer who is likely to churn is higher than the cost of reaching out to someone who would have stayed anyway. Because of this, the project explicitly explores **threshold selection** and **cost-aware evaluation**.

The analysis uses the publicly available **Telco Customer Churn** dataset from IBM, which contains customer-level information such as tenure, service usage, contract type, payment method, and churn status.

---

## Dataset

The original dataset contains **7,043 customers** and **21 feature columns**, with each row representing one customer.  
The target variable in the raw data is `Churn`, which indicates whether the customer left in the last month.

For this project, `Churn` is reframed into a more intuitive target:

- **`RenewedNextCycle = 1`** → customer stays (`Churn = "No"`)
- **`RenewedNextCycle = 0`** → customer does not renew

This framing better reflects how the model would be used prior to a billing event.

---

## Data Preparation

All data preparation steps are documented in  
`notebooks/1_data_prep.ipynb`.

Key steps include:

- **Target engineering:** creation of `RenewedNextCycle` from the original `Churn` column.
- **Cleaning `TotalCharges`:** conversion from string to numeric, with missing values imputed using the median.
- **Feature engineering:**
  - Removal of high-cardinality identifiers such as `customerID`.
  - Creation of `avg_charges_per_month` to better capture spending behaviour.
- **Leakage prevention:** only features available prior to the renewal decision are used.
- **Snapshot creation:** a clean, modelling-ready dataset is saved to  
  `data/processed/features_snapshot_pre_billing.csv`.

The final processed dataset contains **1,759 customer snapshots**.

---

## Modelling Approach

The modelling workflow is implemented in  
`notebooks/2_modeling.ipynb`.

### Baseline
A naive baseline predicts that all customers will renew, establishing a minimum performance benchmark.

### Preprocessing Pipeline
- Numeric features are standardised.
- Categorical features are one-hot encoded.
- A unified preprocessing and modelling pipeline is built using scikit-learn.

### Logistic Regression
A logistic regression model (`max_iter=1000`) serves as an interpretable baseline and achieves a **ROC-AUC of ~0.84** on the test set.

### Random Forest
A random forest model with 300 trees and `min_samples_leaf = 20` is trained as a comparison model.  
It achieves a similar **ROC-AUC of ~0.84** while capturing non-linear relationships and enabling feature importance analysis.

### Threshold Selection
Because false negatives are more costly than false positives, the default classification threshold of 0.5 is adjusted.  
A threshold of **0.35** is selected to prioritise recall, resulting in approximately **97% recall** for renewing customers while maintaining reasonable precision.

---

## Results Summary

| Model | ROC-AUC | Notes |
|---|---|---|
| Logistic Regression | ~0.84 | Simple, interpretable, strong baseline |
| Random Forest | ~0.84 | Captures non-linear effects and feature interactions |

At the selected threshold, the model prioritises identifying customers at risk of non-renewal, even at the cost of some unnecessary outreach.

![Top 15 Feature Importances](feature_importance.png)

---

## Repository Structure
subscription_renewal_prediction/
├── data/
│ ├── raw/ # raw Telco churn dataset
│ └── processed/ # leakage-safe modelling snapshot
├── notebooks/
│ ├── 1_data_prep.ipynb # data cleaning and feature engineering
│ └── 2_modeling.ipynb # modelling, thresholding and evaluation
├── src/
│ ├── preprocessing.py # reusable data cleaning functions
│ ├── models.py # model training functions
│ └── evaluation.py # evaluation utilities
├── feature_importance.png # feature importance plot
├── requirements.txt # Python dependencies
└── README.md


## Getting Started

You can reproduce the results on your own machine by following these steps:

1. **Clone the repository** and navigate into its directory:

   ```bash
   git clone <repo‑url>
   cd subscription_renewal_prediction
   ```
2. **Install dependencies** (ideally in a virtual environment):

   ```bash
   pip install -r requirements.txt
   ```
3. **Prepare the data** by executing the data preparation notebook or script:

   ```bash
   jupyter notebook notebooks/1_data_prep.ipynb
   # or convert it to a script and run
   ```

   This will create `data/processed/features_snapshot_pre_billing.csv`.
4. **Run the modelling notebook** to train models, evaluate performance and generate the feature importance plot:

   ```bash
   jupyter notebook notebooks/2_modeling.ipynb
   ```

## Limitations and Future Work

* The dataset does not include explicit timestamps, so customer snapshots are assumed to be available prior to the renewal decision.
* Cost assumptions used for threshold selection are illustrative; real-world deployment would require business-specific calibration.
* Future work could explore gradient boosting models (e.g. XGBoost) and more extensive hyperparameter tuning.
* In a production setting, ongoing monitoring would be required to track model performance over time.

## References

* GeeksforGeeks. 
    Customer Churn Analysis Prediction



# Customer Churn Prediction

Predicts which telecom customers are likely to cancel (churn), so a retention team
can reach them first. One script does everything: `build_churn_model.py`.

## Why churn matters

Customer churn is a common problem across many industries. You must invest in gaining new customers if you want your business to expand. Each time a client leaves, a sizable investment is lost. It will take time and effort to replace them. A company can save a significant amount of money by anticipating when a customer is likely to quit and providing them with incentives to stay.

## Datasets

Two CSV files, one row per customer, aligned in the same order:

- **`Telco-Customer-Churn.csv`** the full dataset: 7,043 customers and 21 columns
  covering demographics, account details, which services they subscribe to, and
  whether they churned. This is where the `Churn` label (Yes/No) comes from.
- **`selected_feaures.csv`**  a slimmed-down set of the 10 features used for
  modeling: `Dependents`, `tenure`, `OnlineSecurity`, `OnlineBackup`,
  `DeviceProtection`, `TechSupport`, `Contract`, `PaperlessBilling`,
  `MonthlyCharges`, and `TotalCharges`. It has no label — that's pulled from the
  full file.

About 27% of customers in the data churned, so the classes are imbalanced (most
customers stay), which the model accounts for.

## Setup

Put both CSVs in the same folder as the script, then install the requirements:

```bash
pip install -r requirements.txt
```

## Run

```bash
python build_churn_model.py
```

Results are saved to an `outputs/` folder: the trained model
(`churn_model.joblib`), a scored list of all customers (`scored_customers.csv`),
and charts for the data, model performance, and churn drivers.

## Files

```
build_churn_model.py       the pipeline (run this)
Telco-Customer-Churn.csv    raw data + churn label
selected_feaures.csv        the 10 features used (keep this exact name)
requirements.txt            dependencies
```

## Results

XGBoost model, tested on held-out data: **ROC-AUC 0.845**. Contacting the top 20%
highest-risk customers catches about **half of all churners** — 2.5× better than
random. Biggest churn driver by far: month-to-month contracts.

## Tuning

Edit the two cost values at the top of the script to match your business:

```python
COST_FN = 500.0   # cost of missing a churner
COST_FP =  50.0   # cost of a wasted retention offer
```
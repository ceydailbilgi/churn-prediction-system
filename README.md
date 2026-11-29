# Customer Churn Prediction System

An end-to-end churn prediction project: customer data is prepared with SQL (JOIN / GROUP BY), a gradient-boosted model is trained and tuned, and a Streamlit app returns a churn probability for a customer profile.

> **Note:** The repository ships with a **synthetic demo dataset** so anyone can run it without a database. Metrics below come from that synthetic data and say nothing about real-world performance. To use real data, load it into SQL Server with `sql/schema.sql` and train with `--source sql`.

## Tech stack
- **Data:** SQL Server (`pyodbc`), Pandas, NumPy
- **Modeling:** XGBoost, Scikit-Learn `Pipeline` + `OneHotEncoder`
- **Tuning:** Optuna (TPE sampler, 5-fold stratified cross-validation, ROC-AUC objective)
- **App:** Streamlit, Plotly

## How it works
1. `train_model.py` loads data (`--source synthetic` or `--source sql`).
2. 20% of the data is held out as a **test set** and used only once, at the end.
3. Optuna tunes hyperparameters with cross-validation on the remaining 80%. Preprocessing is fitted inside each fold, so there is no data leakage.
4. The model is evaluated on the held-out test set, then refitted on all data and saved as `churn_model.pkl`.
5. `app.py` loads the model and shows live predictions, the churn rate by contract type, and the test-set metrics.

## Results (synthetic demo data, 2,000 rows)
| Metric | Value |
|---|---|
| Cross-validation ROC-AUC | 0.765 |
| Test ROC-AUC | 0.695 |
| Test accuracy | 0.648 |
| Test F1 | 0.596 |

The synthetic labels are deliberately noisy, so the scores are moderate. Run the project on your own data to get meaningful numbers.

## Run it locally
```bash
git clone https://github.com/ceydailbilgi/churn-prediction-system.git
cd churn-prediction-system
pip install -r requirements.txt

python train_model.py --source synthetic     # creates churn_model.pkl, metrics.json, data_summary.csv
streamlit run app.py
```

### Using SQL Server instead
1. Run `sql/schema.sql` in SQL Server Management Studio and load your data.
2. (Optional) set `CHURN_DB_SERVER`, `CHURN_DB_NAME` and `CHURN_DB_DRIVER` environment variables. Defaults: `localhost`, `ChurnDB`, `SQL Server`.
3. Run `python train_model.py --source sql`.

## Project structure
```
├── app.py              # Streamlit dashboard
├── train_model.py      # data loading, Optuna tuning, evaluation, model export
├── sql/schema.sql      # SQL Server table definitions
├── metrics.json        # latest test-set metrics
├── data_summary.csv    # churn rate by contract type (feeds the dashboard chart)
└── requirements.txt
```
<img width="1334" height="1258" alt="image" src="https://github.com/user-attachments/assets/2bc41092-822a-4d2b-84a1-0251c0de2abd" />


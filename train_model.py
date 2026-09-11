import pandas as pd
import pyodbc
import xgboost as xgb
import optuna
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
import joblib

def fetch_data_from_sql_server():
    """SQL Server'dan verileri çeker."""
    conn_str = (
        "Driver={SQL Server};"
        "Server=localhost;"  # SSMS Server Name
        "Database=ChurnDB;"
        "Trusted_Connection=yes;"
    )
    
    conn = pyodbc.connect(conn_str)
    
    query = """
    SELECT 
        c.customer_id,
        c.tenure_months,
        c.contract_type,
        s.monthly_charges,
        s.total_charges,
        s.internet_service,
        s.tech_support,
        COUNT(t.ticket_id) AS total_support_tickets,
        ISNULL(AVG(CAST(t.resolved_in_hours AS FLOAT)), 0) AS avg_resolution_time,
        s.is_churned
    FROM customers c
    JOIN subscriptions s ON c.customer_id = s.customer_id
    LEFT JOIN support_tickets t ON c.customer_id = t.customer_id
    GROUP BY c.customer_id, c.tenure_months, c.contract_type, s.monthly_charges, s.total_charges, s.internet_service, s.tech_support, s.is_churned
    """
    
    df = pd.read_sql(query, conn)
    conn.close()
    return df

def generate_synthetic_data(n_samples=100):
    """Sentetik veri kümesi oluşturur."""
    np.random.seed(42)
    tenure = np.random.randint(1, 72, n_samples)
    monthly = np.random.uniform(20, 120, n_samples)
    total = tenure * monthly
    contracts = np.random.choice(['Monthly', 'OneYear', 'TwoYear'], n_samples)
    internet = np.random.choice(['DSL', 'Fiber', 'No'], n_samples)
    tech_support = np.random.choice([0, 1], n_samples)
    tickets = np.random.randint(0, 10, n_samples)
    res_time = np.random.uniform(0, 48, n_samples)
    
    # NumPy dizisi ile doğru hesaplama (np.where kullanımı)
    tech_support_discount = np.where(tech_support == 1, 0.2, 0)
    churn_prob = (tickets * 0.1) + (1 / tenure) - tech_support_discount
    churn = (churn_prob > 0.3).astype(int)
    
    return pd.DataFrame({
        'tenure_months': tenure,
        'contract_type': contracts,
        'monthly_charges': monthly,
        'total_charges': total,
        'internet_service': internet,
        'tech_support': tech_support,
        'total_support_tickets': tickets,
        'avg_resolution_time': res_time,
        'is_churned': churn
    })

def train_and_optimize():
    try:
        print("SQL Server'dan veriler çekiliyor...")
        df = fetch_data_from_sql_server()
        if len(df) < 10:
            print("⚠️ Veritabanındaki veri sayısı az. Model eğitimi için sentetik verilerle zenginleştiriliyor...")
            df = pd.concat([df, generate_synthetic_data(100)], ignore_index=True)
    except Exception as e:
        print(f"⚠️ Veritabanına bağlanılamadı. Sentetik veri seti kullanılıyor: {e}")
        df = generate_synthetic_data(100)

    X = df.drop(columns=['customer_id', 'is_churned'], errors='ignore')
    y = df['is_churned']

    categorical_cols = ['contract_type', 'internet_service']
    numerical_cols = ['tenure_months', 'monthly_charges', 'total_charges', 'total_support_tickets', 'avg_resolution_time']

    preprocessor = ColumnTransformer(
        transformers=[
            ('num', 'passthrough', numerical_cols),
            ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_cols)
        ]
    )

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    def objective(trial):
        params = {
            'n_estimators': trial.suggest_int('n_estimators', 20, 100),
            'max_depth': trial.suggest_int('max_depth', 2, 6),
            'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3)
        }
        
        clf = xgb.XGBClassifier(**params, eval_metric='logloss')
        X_train_proc = preprocessor.fit_transform(X_train)
        X_test_proc = preprocessor.transform(X_test)
        
        clf.fit(X_train_proc, y_train)
        preds = clf.predict(X_test_proc)
        return accuracy_score(y_test, preds)

    print("Hiperparametre optimizasyonu (Optuna) başlatılıyor...")
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction='maximize')
    study.optimize(objective, n_trials=10)

    print(f"En Başarılı Parametreler: {study.best_params}")

    final_model = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('classifier', xgb.XGBClassifier(**study.best_params, eval_metric='logloss'))
    ])
    
    final_model.fit(X, y)
    joblib.dump(final_model, 'churn_model.pkl')
    print("✅ Model başarıyla eğitildi ve 'churn_model.pkl' olarak kaydedildi!")

if __name__ == "__main__":
    train_and_optimize()
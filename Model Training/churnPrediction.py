import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

df = pd.read_csv("Feature Engineering/customer_features.csv")


features = [
    'total_spent',
    'total_quantity',
    'avg_discount',
    'unique_products',
    'unique_categories',
    'total_orders',
    'recency',
    'frequency',
    'monetary'
]

X = df[features]
y = df['churn_flag']


X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)


scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled  = scaler.transform(X_test)


def evaluate(model, X_test, y_test, name="Model"):
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    print(f"\n===== {name} Performance =====")
    print("Accuracy :", accuracy_score(y_test, y_pred))
    print("Precision:", precision_score(y_test, y_pred))
    print("Recall   :", recall_score(y_test, y_pred))
    print("F1 Score :", f1_score(y_test, y_pred))
    print("ROC-AUC  :", roc_auc_score(y_test, y_prob))


log_model = LogisticRegression(max_iter=1000)
log_model.fit(X_train_scaled, y_train)

evaluate(log_model, X_test_scaled, y_test, "Logistic Regression")


rf_model = RandomForestClassifier(
    n_estimators=300,
    max_depth=10,
    random_state=42
)

rf_model.fit(X_train, y_train)

evaluate(rf_model, X_test, y_test, "Random Forest")


xgb = XGBClassifier(
    n_estimators=300,
    learning_rate=0.05,
    max_depth=6,
    subsample=0.8,
    colsample_bytree=0.8,
    eval_metric="logloss",
    random_state=42
)

xgb.fit(X_train, y_train)

evaluate(xgb, X_test, y_test, "XGBoost")


df['churn_probability'] = xgb.predict_proba(X)[:, 1]
df['churn_predicted']   = xgb.predict(X)

df.to_csv("Model Training/churn_prediction.csv", index=False)
print("\nChurn prediction completed! Saved: churn_prediction.csv")

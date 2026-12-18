import os
import joblib
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import average_precision_score, roc_auc_score
from onnxmltools import convert_lightgbm
from onnxmltools.convert.common.data_types import FloatTensorType

os.makedirs("models", exist_ok=True)
os.makedirs("data", exist_ok=True)

# 1. Load IEEE-CIS Transaction Data (fast test ke liye nrows=200_000, final run me hata dena)
DATA_PATH = "Fraud Risk Inference Service/data/train_transaction.csv"
use_cols = [
    "TransactionDT",
    "TransactionAmt",
    "ProductCD",
    "card1",
    "card2",
    "card3",
    "card5",
    "addr1",
    "C1",
    "D1",
    "isFraud",
]
df = pd.read_csv(DATA_PATH, usecols=use_cols, nrows=200_000)

# Encode ProductCD (W, H, C, S, R -> 0..4)
df["ProductCD_code"] = df["ProductCD"].astype("category").cat.codes.astype(np.float32)

# 2. Sort by user (card1) and time (TransactionDT) for velocity features
df = df.sort_values(["card1", "TransactionDT"]).reset_index(drop=True)

grp = df.groupby("card1")["TransactionAmt"]
df["tx_count_prev"] = df.groupby("card1").cumcount().astype(np.float32)
df["user_avg_amt"] = grp.expanding().mean().shift(1).reset_index(level=0, drop=True).fillna(0.0)
df["amt_to_avg_ratio"] = np.where(
    df["user_avg_amt"] > 0, df["TransactionAmt"] / df["user_avg_amt"], 1.0
).astype(np.float32)

FEATURES = [
    "TransactionAmt",
    "ProductCD_code",
    "card1",
    "card2",
    "card3",
    "card5",
    "addr1",
    "C1",
    "D1",
    "tx_count_prev",
    "amt_to_avg_ratio",
]
TARGET = "isFraud"

# Fill missing values with -1 for clean ONNX float32 input
df[FEATURES] = df[FEATURES].fillna(-1.0).astype(np.float32)

# 3. Strict Time-Based Split (80% train, 20% test)
cutoff_dt = df["TransactionDT"].quantile(0.8)
train_df = df[df["TransactionDT"] <= cutoff_dt]
test_df = df[df["TransactionDT"] > cutoff_dt]

X_train, y_train = train_df[FEATURES], train_df[TARGET].values
X_test, y_test = test_df[FEATURES], test_df[TARGET].values

# Save reference sample for Evidently AI drift monitoring
X_train.sample(n=min(10_000, len(X_train)), random_state=42).to_parquet(
    "data/reference_sample.parquet", index=False
)

# 4. Train LightGBM
model = lgb.LGBMClassifier(
    n_estimators=200,
    learning_rate=0.05,
    num_leaves=31,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1,
)
model.fit(X_train, y_train)

y_prob = model.predict_proba(X_test)[:, 1]
print(f"ROC-AUC: {roc_auc_score(y_test, y_prob):.4f}")
print(f"PR-AUC:  {average_precision_score(y_test, y_prob):.4f}")

joblib.dump(model, "models/lgbm_fraud.pkl")

# 5. Export to ONNX (zipmap=False for fast raw NumPy output)
initial_type = [("float_input", FloatTensorType([None, len(FEATURES)]))]
onnx_model = convert_lightgbm(
    model,
    initial_types=initial_type,
    zipmap=False,
)
with open("models/lgbm_fraud.onnx", "wb") as f:
    f.write(onnx_model.SerializeToString())

print("Saved models/lgbm_fraud.pkl and models/lgbm_fraud.onnx successfully.")
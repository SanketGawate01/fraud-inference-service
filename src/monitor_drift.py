import pandas as pd
from evidently import Report
from evidently.presets import DataDriftPreset

FEATURE_NAMES = [
    "TransactionAmt", "ProductCD_code", "card1", "card2", "card3",
    "card5", "addr1", "C1", "D1", "tx_count_prev", "amt_to_avg_ratio",
]

ref_df = pd.read_parquet("data/reference_sample.parquet")[FEATURE_NAMES]

# Corrupted concurrent-write rows skip karo aur numeric enforce karo
prod_df = pd.read_csv("data/production_logs.csv", on_bad_lines="skip")[FEATURE_NAMES]
prod_df = prod_df.apply(pd.to_numeric, errors="coerce").dropna()

report = Report(metrics=[DataDriftPreset()])
snapshot = report.run(reference_data=ref_df, current_data=prod_df)

snapshot.save_html("data/drift_report.html")
print(f"Drift report generated on {len(prod_df)} clean production predictions -> data/drift_report.html")
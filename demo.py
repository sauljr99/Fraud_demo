import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from pathlib import Path

np.random.seed(42)
N = 2000

df = pd.DataFrame({
   "transaction_id": np.arange(1, N + 1),
   "amount": np.round(np.random.gamma(2.0, 25.0, N), 2),
   "hour": np.random.randint(0, 24, N),
   "transactions_last_24h": np.random.poisson(2, N),
})

df["hour"] = df["hour"].astype(int)
df["transactions_last_24h"] = df["transactions_last_24h"].astype(int)

# Inject 3% fake anomalies
df["label_is_anomaly"] = 0
k = int(N * 0.03)
idx = np.random.choice(df.index, size=k, replace=False)

df.loc[idx, "label_is_anomaly"] = 1
df.loc[idx, "amount"] *= np.random.uniform(8, 30, size=k)
df.loc[idx, "hour"] = np.random.choice([0,1,2,3,4], size=k)
df.loc[idx, "transactions_last_24h"] += np.random.randint(20, 60, size=k)

# Save transactions file
root = Path(__file__).resolve().parents[1]
transactions_path = root / "data" / "transactions.csv"
df.to_csv(transactions_path, index=False)

# Run Isolation Forest
X = df[["amount", "hour", "transactions_last_24h"]]

model = IsolationForest(contamination=0.03, random_state=42)
model.fit(X)

df["prediction"] = model.predict(X)
flagged = df[df["prediction"] == -1]

print("Injected anomalies:", df["label_is_anomaly"].sum())
print("Flagged suspicious:", len(flagged))
print("\nTop 10 suspicious transactions:")
print(flagged.sort_values("amount", ascending=False).head(10))

# Save audit file
audit_path = root / "data" / "transactions_to_audit.csv"
flagged.to_csv(audit_path, index=False)
print("\nAudit file saved to:", audit_path)
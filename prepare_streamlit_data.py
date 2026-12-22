"""Create k=3 customer assignments consumed by the Streamlit dashboard."""
from pathlib import Path

import pandas as pd
from sklearn.cluster import KMeans


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "processed"
SCALED_FILE = DATA / "df_scaled.csv"
CUSTOMERS_FILE = DATA / "customers_clusters.csv"
OUTPUT_FILE = DATA / "customers_clusters_k3.csv"

for path in (SCALED_FILE, CUSTOMERS_FILE):
    if not path.exists():
        raise FileNotFoundError(
            f"{path.relative_to(ROOT)} introuvable. Exécutez d’abord les étapes de "
            "standardisation et clustering pour créer les deux exports requis."
        )

features = pd.read_csv(SCALED_FILE).to_numpy(dtype=float)
customers = pd.read_csv(CUSTOMERS_FILE, low_memory=False)
if len(features) != len(customers):
    raise ValueError(
        f"Les fichiers ne sont pas alignés : {len(features)} lignes de variables, "
        f"{len(customers)} clients."
    )

customers["cluster"] = KMeans(
    n_clusters=3, n_init=20, random_state=42
).fit_predict(features)
customers.to_csv(OUTPUT_FILE, index=False)

summary = customers.groupby("cluster").agg(
    clients=("Customer_ID", "size"),
    ca_usd=("Total_Spending_USD", "sum"),
)
summary["poids_clients_pct"] = 100 * summary["clients"] / len(customers)
summary["poids_ca_pct"] = 100 * summary["ca_usd"] / summary["ca_usd"].sum()
print(summary.round(2).to_string())
print(f"\nExport prêt pour Streamlit : {OUTPUT_FILE.relative_to(ROOT)}")

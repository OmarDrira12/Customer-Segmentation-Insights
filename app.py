from pathlib import Path

import pandas as pd
import streamlit as st


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data" / "processed"
CUSTOMERS_FILE = DATA_DIR / "customers_clusters_k3.csv"
ANOMALIES_FILE = DATA_DIR / "anomaly_detection_all_customers.csv"

SEGMENTS = {
    0: {
        "name": "Acheteurs très actifs à forte valeur",
        "action": "Tester le cross-sell premium, les avantages fidélité et un suivi prioritaire de rétention.",
        "color": "#087f73",
    },
    1: {
        "name": "Clients sans achat terminé",
        "action": "Tester une campagne de conversion avec rappel de wishlist et offre limitée de première commande.",
        "color": "#4b76bd",
    },
    2: {
        "name": "Acheteurs à activité intermédiaire",
        "action": "Encourager le deuxième achat avec des recommandations complémentaires et une relance personnalisée.",
        "color": "#8065b7",
    },
}


@st.cache_data(show_spinner="Chargement des données clients…")
def load_customers(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, low_memory=False)
    df["cluster"] = pd.to_numeric(df["cluster"], errors="raise").astype(int)
    for column in [
        "Total_Spending_USD",
        "Completed_Orders",
        "Total_Sessions",
        "Customer_Lifetime_Value_USD",
        "Customer_Satisfaction_Score",
        "Churn_Risk_Score",
        "Recency_Days",
    ]:
        if column in df:
            df[column] = pd.to_numeric(df[column], errors="coerce")
    return df


@st.cache_data(show_spinner=False)
def load_anomalies(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, low_memory=False)


def money(value: float) -> str:
    return f"{value:,.2f} $".replace(",", " ").replace(".", ",")


def integer(value: float) -> str:
    return f"{value:,.0f}".replace(",", " ")


st.set_page_config(page_title="Segmentation clients", page_icon="📊", layout="wide")
st.title("Segmentation clients e-commerce")
st.caption("Analyse comportementale · K-Means · K = 3")

if not CUSTOMERS_FILE.exists():
    st.error(f"Fichier introuvable : `{CUSTOMERS_FILE.relative_to(ROOT)}`")
    st.markdown(
        "Placez `df_scaled.csv` et `customers_clusters.csv` dans `data/processed/`, "
        "puis exécutez `python prepare_streamlit_data.py` pour créer les affectations k=3. "
        "Les données clients ne sont pas versionnées dans Git."
    )
    st.stop()

customers = load_customers(CUSTOMERS_FILE)
required = {"Customer_ID", "cluster", "Total_Spending_USD"}
missing = required.difference(customers.columns)
if missing:
    st.error("Colonnes nécessaires manquantes : " + ", ".join(sorted(missing)))
    st.stop()

clusters = sorted(customers["cluster"].dropna().unique().tolist())
if len(clusters) != 3:
    st.error(f"Le fichier doit contenir trois segments k=3; {len(clusters)} segment(s) détecté(s).")
    st.stop()

customers["Segment"] = customers["cluster"].map(
    {cluster: SEGMENTS.get(cluster, {}).get("name", f"Segment {cluster}") for cluster in clusters}
)
total_revenue = customers["Total_Spending_USD"].sum()

with st.sidebar:
    st.header("Filtres")
    selected_clusters = st.multiselect(
        "Segments", options=clusters,
        default=clusters,
        format_func=lambda value: f"{value} · {SEGMENTS.get(value, {}).get('name', 'Segment')}",
    )
    search = st.text_input("Rechercher un client", placeholder="ID, pays ou montant dépensé")
    min_churn = st.slider("Score de churn minimum", 0, 100, 0, 5)

filtered = customers[customers["cluster"].isin(selected_clusters)].copy()
if search:
    searchable_columns = [
        column for column in ["Customer_ID", "Customer_Name", "Country", "Total_Spending_USD"]
        if column in filtered
    ]
    matches = pd.Series(False, index=filtered.index)
    for column in searchable_columns:
        matches |= filtered[column].astype(str).str.contains(search, case=False, na=False)
    filtered = filtered[matches]
if "Churn_Risk_Score" in filtered and min_churn:
    filtered = filtered[filtered["Churn_Risk_Score"] >= min_churn]

filtered_revenue = filtered["Total_Spending_USD"].sum()
revenue_share = 100 * filtered_revenue / total_revenue if total_revenue else 0
c1, c2, c3, c4 = st.columns(4)
c1.metric("Clients filtrés", integer(len(filtered)))
c2.metric("Poids clients", f"{100 * len(filtered) / len(customers):.2f} %" if len(customers) else "0 %")
c3.metric("CA filtré", money(filtered_revenue))
c4.metric("Poids dans le CA", f"{revenue_share:.2f} %")

tab_overview, tab_clients = st.tabs(["Segments & recommandations", "Clients"])

with tab_overview:
    st.subheader("Vue d’ensemble des segments")
    summary = customers.groupby("cluster").agg(
        Clients=("Customer_ID", "size"),
        CA_USD=("Total_Spending_USD", "sum"),
        Depenses_medianes=("Total_Spending_USD", "median"),
        Commandes_med=("Completed_Orders", "median") if "Completed_Orders" in customers else ("Customer_ID", "size"),
        Sessions_med=("Total_Sessions", "median") if "Total_Sessions" in customers else ("Customer_ID", "size"),
        Recence_med=("Recency_Days", "median") if "Recency_Days" in customers else ("Customer_ID", "size"),
    ).reset_index()
    summary["Segment"] = summary["cluster"].map(customers.drop_duplicates("cluster").set_index("cluster")["Segment"])
    summary["Poids clients (%)"] = 100 * summary["Clients"] / len(customers)
    summary["Poids CA (%)"] = 100 * summary["CA_USD"] / total_revenue if total_revenue else 0
    summary["Action recommandée"] = summary["cluster"].map(
        {cluster: SEGMENTS.get(cluster, {}).get("action", "Analyser le profil et définir une campagne ciblée.") for cluster in clusters}
    )

    left, right = st.columns([1.15, 0.85])
    with left:
        st.dataframe(
            summary[["cluster", "Segment", "Clients", "Poids clients (%)", "CA_USD", "Poids CA (%)", "Depenses_medianes", "Commandes_med", "Sessions_med", "Recence_med"]],
            hide_index=True, use_container_width=True,
            column_config={
                "cluster": st.column_config.NumberColumn("Segment #", format="%d"),
                "CA_USD": st.column_config.NumberColumn("CA total", format="$%.2f"),
                "Depenses_medianes": st.column_config.NumberColumn("Dépenses médianes", format="$%.2f"),
                "Poids clients (%)": st.column_config.NumberColumn("Poids clients", format="%.2f %%"),
                "Poids CA (%)": st.column_config.NumberColumn("Poids CA", format="%.2f %%"),
                "Commandes_med": st.column_config.NumberColumn("Commandes médianes", format="%.1f"),
                "Sessions_med": st.column_config.NumberColumn("Sessions médianes", format="%.1f"),
                "Recence_med": st.column_config.NumberColumn("Récence médiane (j)", format="%.1f"),
            },
        )
    with right:
        st.markdown("**Part du chiffre d’affaires par segment**")
        chart = summary.set_index("Segment")[["Poids CA (%)"]]
        st.bar_chart(chart, height=230)

    st.subheader("Profil et action métier")
    profile_cluster = st.selectbox(
        "Choisir un segment à examiner", options=clusters,
        format_func=lambda value: f"{value} · {SEGMENTS.get(value, {}).get('name', 'Segment')}",
    )
    profile = summary.loc[summary["cluster"] == profile_cluster].iloc[0]
    p1, p2, p3 = st.columns(3)
    p1.metric("Taille", f"{integer(profile['Clients'])} clients", f"{profile['Poids clients (%)']:.2f} % de la base")
    p2.metric("Chiffre d’affaires", money(profile["CA_USD"]), f"{profile['Poids CA (%)']:.2f} % du CA")
    p3.metric("Dépenses médianes", money(profile["Depenses_medianes"]))
    st.info(SEGMENTS.get(profile_cluster, {}).get("action", "Analyser le profil du segment et créer une campagne ciblée."))

    st.subheader("Clients à relancer ou à examiner")
    segment_customers = filtered[filtered["cluster"] == profile_cluster].copy()
    if "Churn_Risk_Score" in segment_customers:
        at_risk = segment_customers[segment_customers["Churn_Risk_Score"] >= 60]
        st.write(f"**Relance churn :** {integer(len(at_risk))} client(s) de ce segment ont un score de churn ≥ 60.")
    else:
        at_risk = pd.DataFrame()

    if ANOMALIES_FILE.exists():
        anomalies = load_anomalies(ANOMALIES_FILE)
        method_col = next((name for name in anomalies.columns if name.startswith("Nombre de méthodes")), None)
        if method_col and "Customer_ID" in anomalies:
            flagged_ids = anomalies.loc[pd.to_numeric(anomalies[method_col], errors="coerce") >= 2, "Customer_ID"]
            flagged = segment_customers[segment_customers["Customer_ID"].isin(flagged_ids)]
            st.write(f"**Contrôle des anomalies :** {integer(len(flagged))} client(s) signalés par au moins deux méthodes dans ce segment.")
            if not flagged.empty:
                columns = [c for c in ["Customer_ID", "Customer_Name", "Total_Spending_USD", "Completed_Orders", "Returned_Orders", "Cancelled_Orders", "Churn_Risk_Score"] if c in flagged]
                st.dataframe(flagged[columns].head(100), hide_index=True, use_container_width=True)
                st.caption("Un signal atypique n’est pas une preuve de fraude ; vérifiez commandes, retours et montants avant toute intervention.")
    else:
        st.caption("Export d’anomalies absent : le contrôle correspondant n’est pas affiché.")

with tab_clients:
    st.subheader("Détail des clients filtrés")
    display_columns = [c for c in ["Customer_ID", "Segment", "Country", "Customer_Age", "Completed_Orders", "Total_Spending_USD", "Churn_Risk_Score"] if c in filtered]
    page_size = st.selectbox("Clients par page", [25, 50, 100], index=0)
    page_count = max(1, (len(filtered) + page_size - 1) // page_size)
    if "client_page" not in st.session_state:
        st.session_state.client_page = 1
    st.session_state.client_page = min(st.session_state.client_page, page_count)
    page = st.number_input("Page", min_value=1, max_value=page_count, step=1, key="client_page")
    start = (int(page) - 1) * page_size
    page_rows = filtered.iloc[start : start + page_size]
    st.caption(f"Affichage de {integer(start + 1) if len(filtered) else 0} à {integer(min(start + page_size, len(filtered)))} sur {integer(len(filtered))} client(s) · affectations K-Means k=3")
    st.dataframe(page_rows[display_columns], hide_index=True, use_container_width=True)
    st.download_button(
        "Télécharger les clients filtrés (CSV)",
        filtered[display_columns].to_csv(index=False).encode("utf-8-sig"),
        file_name="clients_segments_k3.csv", mime="text/csv",
    )

with st.expander("Méthode et limites"):
    st.markdown(
        "La segmentation affichée vient de K-Means avec **k=3**, entraîné sur la matrice "
        "standardisée (`n_init=20`, `random_state=42`). Le nombre 3 sert à distinguer "
        "des profils métier séparés. Les métriques internes favorisent k=2 : silhouette "
        "0,3549 contre 0,3340 pour k=3 ; Davies–Bouldin 1,3150 contre 1,4472 ; "
        "Calinski–Harabasz 51 761 contre 34 632. Le choix de k=3 est donc une décision "
        "d’interprétation métier, pas le meilleur score géométrique."
    )
    st.caption(
        "Les noms des segments résument les profils observés. Les scores de churn et "
        "les alertes d’anomalie doivent être vérifiés au niveau client ; une alerte "
        "n’établit pas une fraude et les recommandations doivent être évaluées par test."
    )

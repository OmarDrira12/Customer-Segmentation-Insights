# 🛒 Customer Segmentation & Insights

**Unsupervised Machine Learning for E-Commerce Customer Segmentation**

An end-to-end data science project focused on discovering hidden customer behavioral patterns through exploratory data analysis, feature engineering, dimensionality reduction, clustering and anomaly detection. The project transforms customer data into actionable business insights through an interactive Streamlit dashboard.

---

## 📌 1. Project Overview

E-commerce platforms collect large amounts of customer data. However, treating all customers in the same way can lead to inefficient marketing campaigns and missed business opportunities.

This project aims to identify distinct customer groups based on their purchasing behavior, engagement, spending patterns and other behavioral indicators.

### Main Objectives

- Explore and understand customer behavior through EDA.
- Prepare and transform data for machine learning.
- Apply dimensionality reduction techniques.
- Compare clustering configurations and determine an appropriate number of clusters.
- Identify unusual customer behaviors using anomaly detection algorithms.
- Interpret customer segments and derive business recommendations.
- Develop an interactive dashboard to explore segmentation results.

---

## 📂 2. Dataset

**Dataset:** [E-Commerce Customer Behavior Dataset 2026](https://www.kaggle.com/datasets/datascikhan/e-commerce-customer-behavior-dataset-2026)

The dataset contains customer-related information describing purchasing activity, spending behavior, engagement and customer satisfaction.

### Key Features

The project works with customer attributes such as:

- `Customer_ID`: Unique customer identifier.
- `Customer_Age`: Customer age.
- `Country`: Customer location.
- `Total_Spending_USD`: Total customer spending.
- `Completed_Orders`: Number of completed orders.
- `Total_Sessions`: Number of customer sessions.
- `Customer_Lifetime_Value_USD`: Customer lifetime value.
- `Customer_Satisfaction_Score`: Customer satisfaction.
- `Churn_Risk_Score`: Customer churn risk indicator.
- `Recency_Days`: Number of days since the last purchase.

**Note:** The dataset itself is not stored in this repository. The processed files must be generated locally before running the dashboard.

---

## 🧭 3. Project Methodology

The project follows a structured data science workflow:

**Data Exploration → Feature Engineering → Standardization → Dimensionality Reduction → Clustering → Anomaly Detection → Customer Profiling → Business Recommendations**

### 3.1 Exploratory Data Analysis (EDA)

The first stage focuses on understanding the dataset and identifying important patterns.

- Dataset structure and statistical summaries.
- Missing values and duplicate records.
- Univariate and multivariate analysis.
- Feature distributions and correlations.
- Identification of potential outliers.
- Exploration of customer purchasing behavior.

### 3.2 Feature Engineering

This stage prepares the original dataset for machine learning.

- Selection of relevant customer features.
- Creation and transformation of useful variables.
- Handling numerical and categorical data where appropriate.
- Preparation of the feature matrix for subsequent analysis.

### 3.3 Data Standardization

Standardization ensures that features with different numerical scales do not disproportionately influence distance-based algorithms.

The project uses a standardized feature matrix for the clustering process.

### 3.4 Dimensionality Reduction

Dimensionality reduction helps simplify the representation of customer data while preserving relevant information.

Principal Component Analysis (PCA) is used to study the data structure and support visualization and analysis.

### 3.5 Customer Clustering

K-Means is used to group customers according to similarities in their behavioral characteristics.

The project investigates different values of K and evaluates clustering quality using internal validation metrics:

- Elbow Method.
- Silhouette Score.
- Davies-Bouldin Index.
- Calinski-Harabasz Index.

**Final dashboard configuration: K-Means with K = 3.**

Although the internal validation metrics favor K = 2, K = 3 is retained as a business-oriented choice to distinguish three interpretable customer profiles.

The final configuration uses:

- `n_clusters = 3`
- `n_init = 20`
- `random_state = 42`

### 3.6 Anomaly Detection

Anomaly detection is used to identify customers with unusual behavioral patterns.

The project includes an analysis of customer anomalies and an exported anomaly report used by the dashboard.

Customers flagged by multiple detection methods can be examined for further investigation.

An anomaly is an indicator requiring verification, not proof of fraudulent behavior.

### 3.7 Customer Profiling & Interpretation

After clustering, each group is analyzed to understand its behavioral characteristics.

The dashboard distinguishes three customer profiles:

| Cluster | Customer Segment | Business Interpretation |
|---|---|---|
| 0 | Highly Active, High-Value Buyers | Customers with strong purchasing activity and high spending. |
| 1 | Customers Without Completed Purchases | Customers who have not completed purchases. |
| 2 | Intermediate-Activity Buyers | Customers with moderate purchasing activity. |

Each segment is associated with specific marketing and retention recommendations.

---

## 📊 4. Interactive Streamlit Dashboard

The project includes an interactive dashboard developed with Streamlit.

It provides two main sections:

### A. Segments & Recommendations

- Overview of the three customer segments.
- Number and percentage of customers per segment.
- Total revenue and revenue contribution per segment.
- Median customer spending.
- Median completed orders, sessions and recency.
- Revenue distribution visualization.
- Individual segment profiling.
- Personalized business recommendations.
- Identification of customers with elevated churn risk.
- Examination of customers flagged by anomaly detection.

### B. Customer Explorer

An interactive customer exploration interface providing:

- Customer search by ID, country or spending amount.
- Filtering by customer segment.
- Filtering by minimum churn risk score.
- Configurable pagination (25, 50 or 100 customers).
- Display of relevant customer information.
- CSV export of filtered customer records.

---

## 💡 5. Business Recommendations

The segmentation results support different marketing strategies depending on customer behavior.

| Customer Segment | Recommended Strategy |
|---|---|
| Highly Active, High-Value Buyers | Premium cross-selling, loyalty benefits and priority retention. |
| Customers Without Completed Purchases | Conversion campaigns, wishlist reminders and first-purchase incentives. |
| Intermediate-Activity Buyers | Encourage repeat purchases through complementary recommendations and personalized follow-ups. |

Additional business actions include:

- Monitoring customers with elevated churn risk.
- Investigating unusual purchasing patterns.
- Designing targeted marketing campaigns.
- Evaluating campaign effectiveness through experiments.

---

## 🗂️ 6. Repository Structure

```text
Customer-Segmentation-Insights/
│
├── notebooks/
│   └── Jupyter notebooks for the different
│       stages of the data science workflow
│
├── static/
│   └── segmentation-dashboard.html
│
├── app.py
│   └── Interactive Streamlit dashboard
│
├── prepare_streamlit_data.py
│   └── Generates the final K-Means k=3 assignments
│
├── requirements.txt
│   └── Project dependencies
│
└── README.md
```

### Local Data Structure

The following directories and files must be generated locally:

```text
data/
└── processed/
    ├── df_scaled.csv
    ├── customers_clusters.csv
    ├── customers_clusters_k3.csv
    └── anomaly_detection_all_customers.csv
```

The anomaly detection export is optional for the dashboard. If it is absent, the corresponding anomaly information is not displayed.

The generated customer data is excluded from the Git repository.

---

## 🚀 7. Installation & Execution

### Step 1: Clone the Repository

```bash
git clone https://github.com/OmarDrira12/Customer-Segmentation-Insights.git

cd Customer-Segmentation-Insights
```

### Step 2: Create a Virtual Environment

**Windows:**

```bash
python -m venv .venv

.venv\Scripts\activate
```

**Linux / macOS:**

```bash
python -m venv .venv

source .venv/bin/activate
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Prepare the Dataset

Download the dataset from Kaggle and execute the project notebooks in the appropriate order.

Generate the following processed files:

- `data/processed/df_scaled.csv`
- `data/processed/customers_clusters.csv`

The files must contain aligned customer records in the same order.

If anomaly detection results are available, also generate:

- `data/processed/anomaly_detection_all_customers.csv`

### Step 5: Generate K-Means k=3 Assignments

Execute:

```bash
python prepare_streamlit_data.py
```

This script applies K-Means with three clusters and generates:

```text
data/processed/customers_clusters_k3.csv
```

### Step 6: Launch the Dashboard

```bash
streamlit run app.py
```

Streamlit will launch the application in your browser.

---

## 🛠️ 8. Technologies & Libraries

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Pandas | Data manipulation and analysis |
| Scikit-learn | Machine learning and clustering |
| Streamlit | Interactive dashboard development |
| Jupyter Notebook | Data exploration and experimentation |

---

## ⚠️ 9. Limitations & Future Improvements

- Evaluate clustering stability using different initialization strategies.
- Investigate alternative clustering algorithms.
- Improve customer profiling through additional behavioral features.
- Develop more advanced customer lifetime value analysis.
- Evaluate retention strategies through A/B testing.
- Extend the dashboard with additional visualizations and analytical capabilities.

---

## 👥 10. Project Contributors

**Customer Segmentation & Insights**

Omar Drira 
Mohamed Yassine Boudawara

---

*Academic project focused on unsupervised machine learning, customer analytics and business intelligence.*

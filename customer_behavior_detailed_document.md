# 🛒✨ **Customer Behavior, Sales Forecasting & Churn Prediction Platform**

### **A Complete End-to-End Retail Analytics & Machine Learning Project**

🚀 **Synthetic Data Generation** • 📊 **EDA** • 🧠 **ML Models** • 🔮 **Forecasting** • 🧩 **Segmentation** • 📈 **Power BI Dashboard**

---

# 🌟 **Overview**

This project is a **full real-world retail analytics pipeline**, built completely from scratch using **synthetically generated realistic data**. Instead of directly using dummy API data (DummyJSON), I built a custom dataset that mirrors real-world customer purchasing behavior.

The project covers:

- Customer Behavioral Analytics
- Churn Prediction using Machine Learning
- Sales Forecasting (Daily & Monthly)
- Customer Segmentation (PCA + KMeans)
- SQL-based Master Dataset Creation
- Power BI Dashboard (6 Pages)

This repository demonstrates **industry-grade data science workflows**.

---

# ⚙️ **Tech Stack**

### **Languages & Tools**

- Python 3.10+
- SQL (PostgreSQL)
- Power BI

### **Python Libraries**

- Pandas, NumPy
- Scikit-learn
- Matplotlib, Seaborn
- Statsmodels (ARIMA)
- PCA, KMeans
- XGBoost / RandomForest

### **Features & Techniques**

- RFM Analysis
- Feature Engineering
- Customer Segmentation
- Time-Series Forecasting
- Synthetic Data Generation

---

# 📦 **Why I Did NOT Use DummyJSON Data**

DummyJSON initially seemed useful, but after exploring it deeply, I discovered **major limitations**:

❌ No real purchase timestamps ⇒ **No forecasting possible**\
❌ Nested cart arrays ⇒ poor relational structure\
❌ Unrealistic customer demographics\
❌ Weak product variety\
❌ No churn signal ⇒ no lifecycle analytics\
❌ No proper user → order → product history

Because of these issues, using dummyjson would lead to **weak models and shallow insights**.

### ✔ Solution: **I Generated a Custom Synthetic Dataset**

Using Python, I created a realistic dataset with:

- Proper user → cart → product linking
- Realistic order dates spread over months
- Randomized but controlled price, rating, discount distributions
- Brand/category patterns
- Customer attributes like age, gender, location
- Recency-based churn labeling

This synthetic dataset is **ML-ready**, diverse, and behaves like a real e-commerce dataset.

---

# 🧹 **Data Cleaning & Master Dataset Creation**

### Cleaning Steps:

- Flattened JSON customer data
- Expanded cart product lists into individual rows
- Removed duplicate columns (e.g., dual discount columns)
- Converted all dates into proper datetime
- Missing values handled (brand → "Unknown")
- Renamed inconsistent columns

### Built Final Master Dataset (with SQL & Pandas)

Columns included:

- Customer demographics
- Product metadata (price, rating, category, stock)
- Cart quantity
- Date
- Revenue per transaction

📌 **Final Shape:** `198 rows × 16 columns`

---

# 🔍 **Exploratory Data Analysis**

Performed deep EDA to understand distribution & relationships.

### Key Insights:

- Avg order quantity ≈ 3.2
- Discount mean ≈ 10.8%
- Brand had \~50% missing values (fixed)
- Age range realistic (23–46)
- Category spend patterns vary significantly

Generated visualizations:

- Revenue distribution
- Correlation heatmap
- Category-wise sales
- Discount effect on quantity
- State-wise sales patterns

---

# 🛠 **Feature Engineering (Most Important Part)**

### **Customer-Level Features (RFM + Behavior)**

- total\_spent
- total\_quantity
- unique\_products
- unique\_categories
- most\_bought\_category
- avg\_discount
- recency
- frequency
- monetary
- churn\_flag (recency > 60 ⇒ churn)

### **Product-Level Features**

- total\_units\_sold
- total\_revenue
- avg\_rating
- avg\_price

### **Category-Level Features**

- category\_revenue
- category\_discount
- popularity ratios

### **Time-Series Features**

- daily\_sales.csv
- monthly\_sales.csv

---

# 🧩 **Customer Segmentation (PCA + KMeans)**

### Steps:

1. Standardized numeric features
2. Encoded categorical variables
3. Applied PCA → generated `pca1`, `pca2`
4. Ran KMeans → Generated 3 distinct clusters

### Final Clusters:

- **Cluster 0:** Mid-value buyers
- **Cluster 1:** Churn-risk customers (high recency, low spend)
- **Cluster 2:** High-value loyal customers

Output file → **customer\_segments.csv**

---

# 🧠 **Churn Prediction Model**

### Churn Definition:

```
If recency > 60 days → churn_flag = 1
```

### Models Trained:

- Logistic Regression
- Random Forest (best performing)
- XGBoost

### Metrics Evaluated:

- Precision / Recall
- Accuracy
- Confusion Matrix

Business impact: Identify customers who may stop buying soon.

---

# 🔮 **Sales Forecasting (Daily + Monthly)**

Using `daily_sales.csv` and `monthly_sales.csv`:

- Built ARIMA model
- Identified upward trend
- Detected seasonality patterns
- Estimated future revenue projections

Forecasting insights help with:

- inventory planning
- budgeting
- marketing campaigns

---

# 📊 **Power BI Dashboard (6 Pages)**

### **1️⃣ Executive Summary**

- Total revenue
- Total customers
- Total orders
- High-level KPIs

### **2️⃣ Customer Segmentation**

- PCA clusters
- Behavioral comparison

### **3️⃣ Churn Analytics**

- Active vs Churned users
- RFM metrics

### **4️⃣ Sales Performance**

- Best-selling products
- Category analysis
- Rating + discount impact

### **5️⃣ Sales Forecasting**

- Monthly & daily trends
- Seasonality

### **6️⃣ Additional Insights**

- regional patterns
- demographic insights
- anomalies



```
📈 Final Business Insights
```

- High-value cluster (Cluster 2) drives majority of revenue
- \~40% customers are at risk of churn
- Discounts strongly drive purchasing frequency
- Category performance varies widely
- Sales trend shows consistent growth

---

# 🎯 **Future Improvements**

- Deep learning LSTM-based forecasting
- Real-time dashboard with streaming data
- Recommendation engine
- Customer Lifetime Value (CLTV) modeling

---

# 🧑‍💻 **Author**

**Prince Singh** Data Science & Analytics (GLBITM)


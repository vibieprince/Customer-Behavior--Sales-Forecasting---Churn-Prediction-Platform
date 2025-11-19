import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
import seaborn as sns

# Load data
df = pd.read_csv("Feature Engineering/customer_features.csv")

# Select features for clustering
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


# Standardize data
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Optimal number of clusters (Elbow method)
inertia = []
K = range(2, 10)

for k in K:
    km = KMeans(n_clusters=k, random_state=42)
    km.fit(X_scaled)
    inertia.append(km.inertia_)

plt.figure(figsize=(8,4))
plt.plot(K, inertia, marker='o')
plt.title("Elbow Method - Optimal k")
plt.xlabel("Number of Clusters (k)")
plt.ylabel("Inertia")
plt.show()

# Apply cluster k means
k = 4   # Adjust if elbow suggests different
kmeans = KMeans(n_clusters=k, random_state=42)
df['cluster'] = kmeans.fit_predict(X_scaled)


# pCA (2D) for visualisation
pca = PCA(n_components=2)
pca_result = pca.fit_transform(X_scaled)

df['pca1'] = pca_result[:, 0]
df['pca2'] = pca_result[:, 1]

plt.figure(figsize=(8,6))
sns.scatterplot(data=df, x='pca1', y='pca2', hue='cluster', palette='tab10')
plt.title("Customer Segments (PCA 2D)")
plt.show()

cluster_summary = df.groupby('cluster')[features].mean()
print("\n===== CLUSTER SUMMARY =====\n")
print(cluster_summary)


df.to_csv("Customer Segmentation/customer_segments.csv", index=False)
print("Saved: customer_segments.csv")

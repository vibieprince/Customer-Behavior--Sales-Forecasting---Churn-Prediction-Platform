import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
import seaborn as sns

# =============================================
# 1. LOAD CUSTOMER FEATURE DATA
# =============================================
df = pd.read_csv("Feature Engineering/customer_features.csv")

# Select numeric features for clustering
features = [
    'total_spent', 
    'total_quantity', 
    'avg_discount', 
    'unique_products',
    'unique_categories',
    'frequency',
    'recency',
    'monetary'
]

X = df[features]

# =============================================
# 2. STANDARDIZE THE DATA
# =============================================
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# =============================================
# 3. ELBOW METHOD TO FIND BEST K
# =============================================
inertia = []

for k in range(2, 11):
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    kmeans.fit(X_scaled)
    inertia.append(kmeans.inertia_)

plt.figure(figsize=(8,5))
plt.plot(range(2, 11), inertia, marker='o')
plt.title('Elbow Method - Optimal K')
plt.xlabel('Number of Clusters (k)')
plt.ylabel('Inertia')
plt.show()

# =============================================
# 4. APPLY KMEANS WITH CHOSEN K
# =============================================
k = 4   # <-- After looking at elbow graph you can adjust
kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
df['cluster'] = kmeans.fit_predict(X_scaled)

print("\nCluster assignment complete!")
print(df[['user_id', 'cluster']].head())

# =============================================
# 5. PCA FOR VISUALIZATION
# =============================================
pca = PCA(n_components=2)
pca_components = pca.fit_transform(X_scaled)

df['pca1'] = pca_components[:, 0]
df['pca2'] = pca_components[:, 1]

plt.figure(figsize=(10,6))
sns.scatterplot(
    data=df, 
    x='pca1', 
    y='pca2', 
    hue='cluster', 
    palette='viridis'
)
plt.title("Customer Segments (PCA Visualization)")
plt.show()

# =============================================
# 6. EXPORT FINAL SEGMENTED DATA
# =============================================
df.to_csv("customer_segments.csv", index=False)
print("\n🔥 Customer Segmentation Complete!")
print("File saved: customer_segments.csv")

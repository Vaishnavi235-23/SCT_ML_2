# -----------------------------
# 1. Importing libraries
# -----------------------------
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# -----------------------------
# 2. Load Dataset
# -----------------------------
df = pd.read_csv("Mall_Customers.csv")
print(df.head())

# Keep only relevant features
X = df[['Annual Income (k$)', 'Spending Score (1-100)']]

# -----------------------------
# 3. Data Normalization
# -----------------------------
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# -----------------------------
# 4. Finding optimal number of clusters (Elbow Method)
# -----------------------------
inertia = []
K = range(1, 11)

for k in K:
    kmeans = KMeans(n_clusters=k, random_state=42)
    kmeans.fit(X_scaled)
    inertia.append(kmeans.inertia_)

plt.plot(K, inertia, marker='o')
plt.title("Elbow Method to Determine Optimal K")
plt.xlabel("Number of clusters (K)")
plt.ylabel("Inertia")
plt.grid(True)
plt.show()

# -----------------------------
# 5. Apply K-Means with optimal K = 5 (commonly used)
# -----------------------------
kmeans = KMeans(n_clusters=5, random_state=42)
clusters = kmeans.fit_predict(X_scaled)

df['Cluster'] = clusters

print(df.head())

# -----------------------------
# 6. Visualize Clusters
# -----------------------------
plt.figure(figsize=(8,6))
plt.scatter(X_scaled[:,0], X_scaled[:,1], c=clusters, s=50)
plt.title("Customer Segments using K-Means")
plt.xlabel("Annual Income (scaled)")
plt.ylabel("Spending Score (scaled)")
plt.show()

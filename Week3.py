# ============================================================
# ASSIGNMENTS + MINI PROJECT 3
# IRIS FLOWER CLUSTERING PROJECT
# ============================================================


# ============================================================
# STEP 1: IMPORT REQUIRED LIBRARIES
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_iris
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix, adjusted_rand_score

print("Libraries Imported Successfully!")


# ============================================================
# STEP 2: LOAD IRIS DATASET
# ============================================================

iris = load_iris()

# Convert dataset into DataFrame
df = pd.DataFrame(
    iris.data,
    columns=iris.feature_names
)

# Add actual flower species
df['Species'] = iris.target

print("\nFirst Five Rows of Iris Dataset:")
display(df.head())

print("\nDataset Information:")
df.info()

print("\nStatistical Summary:")
display(df.describe())


# ============================================================
# ASSIGNMENT 1:
# PERFORM K-MEANS ON IRIS DATASET AND VISUALIZE CLUSTERS
# ============================================================

print("\n========== ASSIGNMENT 1 ==========")

# Select input features
X = df.drop('Species', axis=1)

# Standardize the features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Apply K-Means Clustering (K=3)
kmeans = KMeans(
    n_clusters=3,
    random_state=42,
    n_init=10
)

kmeans.fit(X_scaled)

# Predict clusters
clusters = kmeans.labels_

# Add cluster labels to dataset
df['Cluster'] = clusters

print("\nK-Means Clustering Results:")
display(df.head(10))

# Reduce dimensions to 2D for visualization
pca_visual = PCA(n_components=2)

X_pca = pca_visual.fit_transform(X_scaled)

# Visualize clusters
plt.figure(figsize=(8, 5))

plt.scatter(
    X_pca[:, 0],
    X_pca[:, 1],
    c=clusters,
    cmap='viridis',
    s=50
)

plt.title("K-Means Clustering on Iris Dataset")
plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")
plt.colorbar(label="Cluster")

plt.show()


# ============================================================
# ASSIGNMENT 2:
# APPLY PCA TO REDUCE DATASET DIMENSIONS
# ============================================================

print("\n========== ASSIGNMENT 2 ==========")

# Apply PCA to reduce 4 dimensions to 2 dimensions
pca = PCA(n_components=2)

X_reduced = pca.fit_transform(X_scaled)

# Create reduced dataset
pca_df = pd.DataFrame(
    X_reduced,
    columns=['Principal Component 1', 'Principal Component 2']
)

print("\nDataset After PCA:")
display(pca_df.head())

# Display explained variance
print("\nExplained Variance Ratio:")
print(pca.explained_variance_ratio_)

print("\nTotal Explained Variance:")
print(sum(pca.explained_variance_ratio_))

# Visualize PCA components
plt.figure(figsize=(8, 5))

plt.scatter(
    pca_df['Principal Component 1'],
    pca_df['Principal Component 2'],
    c=df['Species'],
    cmap='viridis',
    s=50
)

plt.title("PCA - Dimensionality Reduction of Iris Dataset")
plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")
plt.colorbar(label="Actual Species")

plt.show()


# ============================================================
# MINI PROJECT 3:
# IRIS FLOWER CLUSTERING PROJECT
# ============================================================

print("\n========== MINI PROJECT 3 ==========")


# TASK 1: APPLY K-MEANS (K=3)

print("\nTask 1: Applying K-Means Clustering")

kmeans = KMeans(
    n_clusters=3,
    random_state=42,
    n_init=10
)

df['Predicted_Cluster'] = kmeans.fit_predict(X_scaled)

print("K-Means Applied Successfully!")

print("\nPredicted Clusters:")
print(df['Predicted_Cluster'].value_counts())


# TASK 2: VISUALIZE CLUSTERS USING SCATTER PLOT

print("\nTask 2: Visualizing Clusters")

plt.figure(figsize=(9, 6))

plt.scatter(
    X_pca[:, 0],
    X_pca[:, 1],
    c=df['Predicted_Cluster'],
    cmap='viridis',
    s=60
)

plt.title("Iris Flower Clustering Using K-Means")
plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")
plt.colorbar(label="Predicted Cluster")

plt.show()


# TASK 3: COMPARE PREDICTED CLUSTERS WITH TRUE LABELS

print("\nTask 3: Comparing Predicted Clusters vs True Labels")

# Actual labels
actual_labels = df['Species']

# Predicted labels
predicted_labels = df['Predicted_Cluster']

# Display comparison
comparison_df = pd.DataFrame({
    'Actual Species': actual_labels,
    'Predicted Cluster': predicted_labels
})

print("\nActual vs Predicted Clusters:")
display(comparison_df.head(20))

# Confusion Matrix
cm = confusion_matrix(actual_labels, predicted_labels)

print("\nConfusion Matrix:")
print(cm)

# Visualize Confusion Matrix
plt.figure(figsize=(7, 5))

sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap='Blues'
)

plt.title("Actual Species vs Predicted Clusters")
plt.xlabel("Predicted Cluster")
plt.ylabel("Actual Species")

plt.show()

# Adjusted Rand Index
ari = adjusted_rand_score(actual_labels, predicted_labels)

print("\nAdjusted Rand Index (ARI):", ari)


# ============================================================
# FINAL RESULTS
# ============================================================

print("\n========== FINAL RESULTS ==========")

print("1. Iris Dataset Loaded Successfully.")
print("2. K-Means Clustering (K=3) Applied Successfully.")
print("3. Clusters Visualized Using Scatter Plot.")
print("4. PCA Applied Successfully.")
print("5. Dataset Dimensions Reduced from 4 to 2.")
print("6. Actual Species Compared with Predicted Clusters.")
print("7. Confusion Matrix Generated Successfully.")

print("\nALL ASSIGNMENTS AND MINI PROJECT 3 COMPLETED!")

# ============================================================
# END OF PROGRAM
# ============================================================
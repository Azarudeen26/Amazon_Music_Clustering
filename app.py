# streamlit_amazon_music.py
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, davies_bouldin_score
from sklearn.decomposition import PCA

st.set_page_config(page_title="Amazon Music Clustering", layout="wide", page_icon="🎵")

st.title("🎵 Amazon Music Clustering Dashboard")
st.markdown("Explore clustering of Amazon Music dataset using **KMeans, PCA, and interactive visualizations.**")

# ---- Load Data ----
@st.cache_data
def load_data():
    df = pd.read_csv("G:/My Drive/Data science/Amazon_Music_Clustering/single_genre_artists.csv")
    # Drop unnecessary columns
    df = df.drop(columns=['id_songs','name_song','name_artists','id_artists','genres'])
    df = df.drop(columns=['key','mode','release_date'])
    df = df.drop_duplicates()
    return df

df = load_data()
st.sidebar.header("⚙️ Controls")

# ---- Sidebar Controls ----
scaler_option = st.sidebar.selectbox("Choose Scaling Method", ["StandardScaler", "MinMaxScaler", "None"])
k = st.sidebar.slider("Number of clusters (k)", 2, 10, 5)
pca_option = st.sidebar.radio("PCA Visualization", ["2D", "3D"])
show_elbow = st.sidebar.checkbox("Show Elbow Curve", value=True)
show_heatmap = st.sidebar.checkbox("Show Cluster Heatmap", value=True)
download = st.sidebar.checkbox("Enable CSV Download")

numeric_features = df.select_dtypes(include=[np.number]).columns.tolist()
X = df[numeric_features].copy()

# ---- Scaling ----
if scaler_option == "StandardScaler":
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
elif scaler_option == "MinMaxScaler":
    scaler = MinMaxScaler()
    X_scaled = scaler.fit_transform(X)
else:
    X_scaled = X.values

# ---- KMeans ----
kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
labels = kmeans.fit_predict(X_scaled)
df["Cluster"] = labels

# ---- Metrics ----
sil_score = silhouette_score(X_scaled, labels)
db_index = davies_bouldin_score(X_scaled, labels)

st.subheader("📊 Clustering Evaluation Metrics")
col1, col2 = st.columns(2)
col1.metric("Silhouette Score", f"{sil_score:.3f}")
col2.metric("Davies-Bouldin Index", f"{db_index:.3f}")

# ---- Elbow Curve ----
if show_elbow:
    inertia = []
    K_range = range(2, 11)
    for k_test in K_range:
        km = KMeans(n_clusters=k_test, random_state=42, n_init=10)
        km.fit(X_scaled)
        inertia.append(km.inertia_)
    fig, ax = plt.subplots()
    ax.plot(K_range, inertia, 'bo-')
    ax.set_xlabel("k")
    ax.set_ylabel("Inertia")
    ax.set_title("Elbow Method")
    st.pyplot(fig)

# ---- PCA Visualization ----
st.subheader("🎨 PCA Cluster Visualization")
pca = PCA(n_components=3 if pca_option=="3D" else 2)
X_pca = pca.fit_transform(X_scaled)

if pca_option == "2D":
    fig, ax = plt.subplots()
    scatter = ax.scatter(X_pca[:,0], X_pca[:,1], c=labels, cmap="tab10", s=10)
    ax.set_xlabel("PCA 1")
    ax.set_ylabel("PCA 2")
    plt.colorbar(scatter, ax=ax, label="Cluster")
    st.pyplot(fig)
else:
    from mpl_toolkits.mplot3d import Axes3D
    fig = plt.figure(figsize=(8,6))
    ax = fig.add_subplot(111, projection='3d')
    ax.scatter(X_pca[:,0], X_pca[:,1], X_pca[:,2], c=labels, cmap="tab10", s=10)
    ax.set_xlabel("PCA 1")
    ax.set_ylabel("PCA 2")
    ax.set_zlabel("PCA 3")
    st.pyplot(fig)

# ---- Cluster Profiling ----
st.subheader("📈 Cluster Profiling")
profile = df.groupby("Cluster")[numeric_features].mean()

if show_heatmap:
    fig, ax = plt.subplots(figsize=(12,6))
    sns.heatmap(profile, annot=True, fmt=".2f", cmap="coolwarm")
    plt.title("Cluster Feature Heatmap")
    st.pyplot(fig)

st.write("### Cluster Summary Table")
st.dataframe(profile)

# ---- Feature Distribution ----
st.subheader("📌 Feature Distribution by Cluster")
feature_choice = st.selectbox("Select Feature to Compare", numeric_features)
fig, ax = plt.subplots()
sns.boxplot(x="Cluster", y=feature_choice, data=df, ax=ax, palette="Set2")
st.pyplot(fig)

# ---- Download ----
if download:
    csv = df.to_csv(index=False).encode('utf-8')
    st.download_button("Download Clustered Data", csv, "amazon_music_clusters.csv", "text/csv")


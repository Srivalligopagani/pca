import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import load_wine
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

# ---------------------------------------------------
# PAGE CONFIG
# ---------------------------------------------------

st.set_page_config(
    page_title="PCA Dashboard",
    page_icon="📊",
    layout="wide"
)

# ---------------------------------------------------
# CUSTOM CSS
# ---------------------------------------------------

st.markdown("""
<style>

.hero {
    padding: 25px;
    border-radius: 15px;
    background: linear-gradient(135deg,#2563eb,#06b6d4);
    color: white;
    text-align: center;
    margin-bottom: 20px;
}

.info-box {
    padding: 15px;
    border-radius: 10px;
    background-color: #f8fafc;
    border-left: 5px solid #2563eb;
}

</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------
# HERO
# ---------------------------------------------------

st.markdown("""
<div class='hero'>
<h1>📊 Principal Component Analysis Dashboard</h1>
<p>Dimensionality Reduction using Wine Dataset</p>
</div>
""", unsafe_allow_html=True)

# ---------------------------------------------------
# LOAD DATA
# ---------------------------------------------------

wine = load_wine()

df = pd.DataFrame(
    wine.data,
    columns=wine.feature_names
)

# ---------------------------------------------------
# SIDEBAR
# ---------------------------------------------------

st.sidebar.header("⚙️ PCA Settings")

n_components = st.sidebar.slider(
    "Number of Principal Components",
    2,
    10,
    2
)

# ---------------------------------------------------
# PREPROCESSING
# ---------------------------------------------------

scaler = StandardScaler()

X_scaled = scaler.fit_transform(df)

# ---------------------------------------------------
# PCA
# ---------------------------------------------------

pca = PCA(n_components=n_components)

X_pca = pca.fit_transform(X_scaled)

# ---------------------------------------------------
# METRICS
# ---------------------------------------------------

st.subheader("📈 Dataset Overview")

c1, c2, c3 = st.columns(3)

with c1:
    st.metric("Samples", len(df))

with c2:
    st.metric("Original Features", df.shape[1])

with c3:
    st.metric("Reduced Features", n_components)

# ---------------------------------------------------
# DATASET PREVIEW
# ---------------------------------------------------

st.subheader("📋 Dataset Preview")

st.dataframe(
    df.head(10),
    use_container_width=True
)

# ---------------------------------------------------
# EXPLAINED VARIANCE
# ---------------------------------------------------

st.subheader("📊 Explained Variance Ratio")

variance_df = pd.DataFrame({
    "Component": [f"PC{i+1}" for i in range(n_components)],
    "Variance": pca.explained_variance_ratio_
})

st.dataframe(
    variance_df,
    use_container_width=True
)

fig1, ax1 = plt.subplots(figsize=(8,4))

ax1.bar(
    variance_df["Component"],
    variance_df["Variance"]
)

ax1.set_title("Explained Variance Ratio")
ax1.set_ylabel("Variance")

st.pyplot(fig1)

# ---------------------------------------------------
# PCA DATA
# ---------------------------------------------------

pca_df = pd.DataFrame(
    X_pca[:, :2],
    columns=["PC1", "PC2"]
)

# ---------------------------------------------------
# SCATTER PLOT
# ---------------------------------------------------

st.subheader("🎯 PCA Projection")

fig2, ax2 = plt.subplots(figsize=(8,5))

ax2.scatter(
    pca_df["PC1"],
    pca_df["PC2"]
)

ax2.set_xlabel("PC1")
ax2.set_ylabel("PC2")
ax2.set_title("2D PCA Projection")

st.pyplot(fig2)

# ---------------------------------------------------
# REDUCED DATA
# ---------------------------------------------------

st.subheader("📑 Reduced Dataset")

st.dataframe(
    pca_df.head(20),
    use_container_width=True
)

# ---------------------------------------------------
# DOWNLOAD
# ---------------------------------------------------

csv = pca_df.to_csv(index=False)

st.download_button(
    label="⬇ Download PCA Results",
    data=csv,
    file_name="pca_results.csv",
    mime="text/csv"
)

# ---------------------------------------------------
# THEORY
# ---------------------------------------------------


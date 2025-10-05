## 🎵 Amazon Music Clustering Dashboard

### Table of Contents

Project Overview

Motivation

Dataset

Methodology

Clustering Evaluation Metrics

Insights

Features & Functionalities

Dashboard Architecture

Installation & Setup

Usage

Future Enhancements

Author

---

### Project Overview

The Amazon Music Clustering Dashboard segments songs and artists into distinct clusters based on audio features and popularity metrics. This enables insights into music trends, listener preferences, and track similarities.

---

### Motivation

Clustering music tracks helps in:

Identifying patterns in audio features like energy, danceability, and tempo.

Segmenting songs for recommendation engines or curated playlists.

Profiling artists by popularity and musical style.

---

### Dataset

Source: single_genre_artists.csv

Size: 95,837 songs × 23 features

Key Features: Audio features (danceability, energy, valence), popularity metrics (popularity_songs, popularity_artists), artist info (followers)

Preprocessing: Removed duplicates, dropped non-numeric identifiers, scaled numeric features.

---

### Methodology

Data Scaling: StandardScaler or MinMaxScaler to normalize features.

KMeans Clustering: Number of clusters determined via Elbow Method.

Dimensionality Reduction: PCA (2D/3D) for visualization.

Cluster Profiling: Mean feature values per cluster for insights.

---

### Clustering Evaluation Metrics
Metric	Description	Value
Silhouette Score	Measures cohesion vs separation	0.193
Davies-Bouldin Index	Measures intra-cluster similarity	1.639

---

### Insights

Based on the clustering analysis, the following key insights were observed:

#### Energy vs Danceability Patterns

Cluster 0: High energy, highly danceable songs — ideal for workout and party playlists.

Cluster 1: Moderate energy, low danceability — suitable for calm or background listening.

#### Popularity Distribution

Cluster 2 contains highly popular songs with a high number of artist followers, indicating trending tracks.

Cluster 3 includes niche or less popular songs, which may cater to specific listener tastes.

#### Acousticness & Instrumentalness Trends

Songs in Cluster 4 have high acousticness and instrumentalness, reflecting classical or instrumental genres.

Release Date Influence

Older songs tend to fall into clusters with lower energy and popularity, while recent releases dominate high-energy, high-popularity clusters.

#### Cluster Recommendations

Playlists can be created per cluster based on dominant features:

Workout Mix → Cluster 0

Chill/Relax Mix → Cluster 1

Trending Hits → Cluster 2

Classical/Instrumental Mix → Cluster 4

#### Listener Insights

High-energy clusters attract listeners seeking energetic music.

Acoustic-heavy clusters attract niche audiences, useful for targeted recommendations.

These insights allow Amazon Music to optimize playlists, suggest similar songs, and improve personalization for users.

---

### Features & Functionalities

Interactive scaling and cluster selection.

PCA scatter plot (2D/3D) and heatmaps.

Cluster evaluation metrics.

Feature distribution boxplots.

CSV export of clustered dataset.

---

### Project Structure
Amazon_Music_Clustering/
│
├── single_genre_artists.csv      # Raw dataset with song & artist info
├── Clean_data.ipynb              # Jupyter notebook for data cleaning & preprocessing
├── app.py                        # Streamlit dashboard application
├── requirements.txt              # Python dependencies for the project
├── readme.md                     # Project documentation


---

### Usage

Scale features.

Select number of clusters.

Toggle PCA visualization.

Inspect cluster evaluation metrics.

Download clustered dataset.

---

### 🛠️ Tech Stack

Languages & Libraries: Python, Pandas, NumPy, Scikit-learn

Visualization & Dashboard: Matplotlib, Seaborn, Streamlit

Machine Learning & Clustering: KMeans, PCA, StandardScaler, MinMaxScaler

Development Tools: Jupyter Notebook, VS Code / PyCharm

Data Source: Amazon Music Dataset (single_genre_artists.csv)

---

Author

Name – Azarudeen
GitHub: https://github.com/Azarudeen26

LinkedIn: https://www.linkedin.com/in/azarudeen-a-814193281/
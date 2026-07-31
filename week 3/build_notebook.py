"""
Generates `week3_regression_clustering.ipynb` from code.

Keeping the notebook in a build script means the notebook can always be
regenerated deterministically and reviewed as plain Python in git.

Run:  python build_notebook.py
Then: jupyter nbconvert --to notebook --execute --inplace week3_regression_clustering.ipynb
"""
import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []


def md(text):
    cells.append(nbf.v4.new_markdown_cell(text.strip("\n")))


def code(text):
    cells.append(nbf.v4.new_code_cell(text.strip("\n")))


md(r"""
# Week 3 — Regression & Clustering on Real-World-Style Data

**Vortex Tech AI & ML Internship — Week 3 (Intermediate)**

This notebook covers **two** techniques on two datasets:

1. **Supervised regression** — predict a continuous house **price** from features
   like area, bedrooms and location, using **Linear Regression** and a
   **Random Forest Regressor**, evaluated with **RMSE** and **R²**.
2. **Unsupervised clustering** — group flowers in the classic **Iris** dataset
   with **K-Means**, choosing the number of clusters with the **elbow method**
   and visualising the result in 2D.

Every step is explained in markdown so the reasoning is easy to follow.
""")

# ----------------------------------------------------------------------
md(r"""
## 0. Setup

We load the standard scientific-Python stack. Both datasets ship with the repo
inside `data/`, so the notebook runs **fully offline** — no downloads needed.
""")

code(r"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)
pd.set_option("display.float_format", lambda v: f"{v:,.2f}")
""")

# ======================================================================
md(r"""
# Part A — Regression: Predicting House Prices

**Goal:** predict the continuous target `price` from six numeric features.
""")

code(r"""
house = pd.read_csv("data/house_prices.csv")
print("Shape:", house.shape)
house.head()
""")

md(r"""
### A.1 Quick look at the data

`price` is our **continuous target**. The rest are numeric features. Let's check
for missing values and see how each feature relates to price.
""")

code(r"""
print(house.info())
print("\nMissing values per column:")
print(house.isna().sum())
house.describe()
""")

code(r"""
# Correlation of each feature with price — a first hint at what matters
corr = house.corr(numeric_only=True)["price"].sort_values(ascending=False)
print("Correlation with price:")
print(corr)
""")

code(r"""
# Visualise the two strongest relationships
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
axes[0].scatter(house["area_sqft"], house["price"], s=8, alpha=0.4)
axes[0].set_xlabel("Area (sqft)"); axes[0].set_ylabel("Price"); axes[0].set_title("Price vs Area")
axes[1].scatter(house["distance_to_center_km"], house["price"], s=8, alpha=0.4, color="tab:orange")
axes[1].set_xlabel("Distance to centre (km)"); axes[1].set_ylabel("Price"); axes[1].set_title("Price vs Distance")
plt.tight_layout(); plt.show()
""")

md(r"""
Bigger homes cost more; homes further from the centre cost less — exactly what
we'd expect, which is a good sanity check on the data.

### A.2 Train / test split

We hold out 20% of the data for testing so our metrics reflect performance on
**unseen** homes, not ones the model memorised.
""")

code(r"""
X = house.drop(columns=["price"])
y = house["price"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=RANDOM_STATE
)
print(f"Train: {X_train.shape[0]} rows   Test: {X_test.shape[0]} rows")
""")

md(r"""
### A.3 Model 1 — Linear Regression

A simple, interpretable baseline: it assumes price is a weighted sum of the
features.
""")

code(r"""
lin = LinearRegression()
lin.fit(X_train, y_train)
lin_pred = lin.predict(X_test)

lin_rmse = np.sqrt(mean_squared_error(y_test, lin_pred))
lin_r2 = r2_score(y_test, lin_pred)
print(f"Linear Regression  ->  RMSE: {lin_rmse:,.0f}   R2: {lin_r2:.3f}")
""")

md(r"""
### A.4 Model 2 — Random Forest Regressor

An ensemble of decision trees. It can capture non-linear effects and usually
needs no feature scaling, so it's a strong, low-effort comparison.
""")

code(r"""
rf = RandomForestRegressor(n_estimators=300, random_state=RANDOM_STATE, n_jobs=-1)
rf.fit(X_train, y_train)
rf_pred = rf.predict(X_test)

rf_rmse = np.sqrt(mean_squared_error(y_test, rf_pred))
rf_r2 = r2_score(y_test, rf_pred)
print(f"Random Forest      ->  RMSE: {rf_rmse:,.0f}   R2: {rf_r2:.3f}")
""")

md(r"""
### A.5 Compare the two models

We report **two** metrics as required:

- **RMSE** (Root Mean Squared Error) — average prediction error in price units
  (lower is better).
- **R²** — fraction of price variance explained (1.0 is perfect).
""")

code(r"""
results = pd.DataFrame({
    "Model": ["Linear Regression", "Random Forest"],
    "RMSE": [lin_rmse, rf_rmse],
    "R2":   [lin_r2, rf_r2],
})
results
""")

code(r"""
# Which features does the Random Forest lean on most?
importances = (
    pd.Series(rf.feature_importances_, index=X.columns)
    .sort_values(ascending=False)
)
importances.plot(kind="barh", figsize=(7, 4), color="tab:green")
plt.title("Random Forest — feature importance")
plt.gca().invert_yaxis(); plt.tight_layout(); plt.show()
importances
""")

md(r"""
### A.6 Regression — what the numbers say

- Both models score a **high R²**, meaning most of the variation in price is
  explained by these features.
- **Area** is by far the most important driver of price, followed by distance to
  the centre and the number of bedrooms — consistent with the correlations and
  scatter plots above.
- Linear Regression already does well because the underlying relationship is
  largely additive; the Random Forest is competitive and confirms which features
  matter most.

I'd pick **Linear Regression** here for its **interpretability** (the price
signal is close to linear), and keep the Random Forest as a check that no
important non-linear structure is being missed.
""")

# ======================================================================
md(r"""
# Part B — Clustering: Finding Groups in the Iris Data

We now switch to an **unsupervised** task. The Iris dataset has four flower
measurements; we'll use two of them to find natural groups with **K-Means** —
without ever looking at the species labels while clustering.
""")

code(r"""
iris = pd.read_csv("data/iris.csv")
print("Shape:", iris.shape)
iris.head()
""")

md(r"""
### B.1 Pick features and scale them

We use **petal length** and **petal width** — two numeric columns that separate
the flowers well and keep the plot to 2D. K-Means measures distances, so we
**standardise** the features first (mean 0, standard deviation 1) to stop the
larger-range feature from dominating.
""")

code(r"""
features = ["petal_length", "petal_width"]
X_clust = iris[features].values

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_clust)
print("Scaled feature means:", X_scaled.mean(axis=0).round(2), " (should be ~0)")
print("Scaled feature stds :", X_scaled.std(axis=0).round(2), " (should be ~1)")
""")

md(r"""
### B.2 The elbow method — how many clusters?

We fit K-Means for k = 1…10 and record the **inertia** (total within-cluster
squared distance). Inertia always falls as k rises, but the drop slows sharply
past the "right" k — that bend is the **elbow**.
""")

code(r"""
inertias = []
k_range = range(1, 11)
for k in k_range:
    km = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10)
    km.fit(X_scaled)
    inertias.append(km.inertia_)

plt.figure(figsize=(7, 4))
plt.plot(list(k_range), inertias, "o-")
plt.axvline(3, color="red", linestyle="--", alpha=0.6, label="elbow (k=3)")
plt.xlabel("Number of clusters (k)"); plt.ylabel("Inertia")
plt.title("Elbow method"); plt.legend(); plt.tight_layout(); plt.show()

for k, inertia in zip(k_range, inertias):
    print(f"k={k:2d}  inertia={inertia:8.2f}")
""")

md(r"""
The curve bends most clearly at **k = 3**: going from 2 to 3 clusters still cuts
inertia a lot, but 3 to 4 gives much less. So **k = 3** is a sensible choice —
and it happens to match the three real Iris species, a nice validation of the
method.
""")

code(r"""
chosen_k = 3
kmeans = KMeans(n_clusters=chosen_k, random_state=RANDOM_STATE, n_init=10)
kmeans.fit(X_scaled)
iris["cluster"] = kmeans.labels_
iris["cluster"].value_counts().sort_index()
""")

md(r"""
### B.3 Visualise the clusters

We plot the two features and colour each point by its assigned cluster, marking
the cluster centres with a red X. (We plot on the **original** scale for
readability, converting the scaled centres back with `scaler.inverse_transform`.)
""")

code(r"""
centres = scaler.inverse_transform(kmeans.cluster_centers_)

plt.figure(figsize=(7, 5))
scatter = plt.scatter(
    iris["petal_length"], iris["petal_width"],
    c=iris["cluster"], cmap="viridis", s=30, alpha=0.8
)
plt.scatter(centres[:, 0], centres[:, 1], c="red", marker="X", s=200,
            edgecolor="black", label="centroids")
plt.xlabel("Petal length (cm)"); plt.ylabel("Petal width (cm)")
plt.title(f"K-Means clusters (k={chosen_k})")
plt.legend(); plt.tight_layout(); plt.show()
""")

code(r"""
# Sanity check (allowed since Iris is labelled): do clusters line up with species?
pd.crosstab(iris["species_id"], iris["cluster"],
            rownames=["true species"], colnames=["cluster"])
""")

md(r"""
### B.4 Clustering — what the groups mean

- The elbow pointed to **k = 3**, and the scatter plot shows three fairly clean
  groups along the petal-length / petal-width axes.
- The cross-tab confirms the clusters correspond almost exactly to the three real
  species: one species (small petals) is perfectly separated, and the other two
  overlap slightly where their petal sizes are similar.
- **Real-world reading:** even without labels, K-Means recovered meaningful
  structure — "small-petalled", "medium-petalled" and "large-petalled" flowers.
  The same idea powers things like customer segmentation, where we group people
  by behaviour without predefined categories.

## Summary

| Task | Method | Result |
|------|--------|--------|
| Regression | Linear Regression / Random Forest | High R², area is the top price driver |
| Clustering | K-Means (elbow → k=3) | 3 clusters that match the true Iris species |

Both a supervised model (regression) and an unsupervised model (clustering) were
built, evaluated, and explained end to end.
""")

nb["cells"] = cells
nb["metadata"] = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python"},
}

with open("week3_regression_clustering.ipynb", "w", encoding="utf-8") as f:
    nbf.write(nb, f)
print("Wrote week3_regression_clustering.ipynb")

"""
Regenerates the two datasets used by the Week 3 notebook into `data/`.

- house_prices.csv : a synthetic-but-realistic house-price dataset (regression).
- iris.csv         : scikit-learn's bundled Iris dataset exported to CSV (clustering).

Run:  python prepare_data.py
The CSVs are committed to the repo, so you only need this to reproduce them.
"""
import os
import numpy as np
import pandas as pd
from sklearn.datasets import load_iris

os.makedirs("data", exist_ok=True)

# ---------- house prices (regression target) ----------
rng = np.random.default_rng(42)
n = 1000
area = rng.normal(1500, 450, n).clip(400, 4000)
bedrooms = rng.integers(1, 6, n)
bathrooms = np.clip(np.round(bedrooms * rng.uniform(0.5, 1.0, n)), 1, 4).astype(int)
age = rng.integers(0, 60, n)
distance_km = rng.uniform(1, 30, n).round(1)
garage = rng.integers(0, 3, n)

price = (
    50_000
    + area * 120
    + bedrooms * 8_000
    + bathrooms * 6_000
    - age * 1_200
    - distance_km * 2_500
    + garage * 5_000
    + rng.normal(0, 20_000, n)
).round(-2).clip(30_000, None).astype(int)

pd.DataFrame({
    "area_sqft": area.round(0).astype(int),
    "bedrooms": bedrooms,
    "bathrooms": bathrooms,
    "age_years": age,
    "distance_to_center_km": distance_km,
    "garage_spaces": garage,
    "price": price,
}).to_csv("data/house_prices.csv", index=False)
print("Wrote data/house_prices.csv (1000 rows)")

# ---------- Iris (clustering) ----------
iris = load_iris(as_frame=True).frame
iris.columns = ["sepal_length", "sepal_width", "petal_length", "petal_width", "species_id"]
iris.to_csv("data/iris.csv", index=False)
print("Wrote data/iris.csv (150 rows)")

"""
Regenerates `data/movie_reviews.csv` from the NLTK movie_reviews corpus.

This downloads the corpus once (needs internet), shuffles it, and writes a
`text,label` CSV so the notebook itself can run fully offline afterwards.

Run:  python prepare_data.py
The CSV is committed to the repo, so you only need this to reproduce it.
"""
import os
import nltk
import pandas as pd

os.makedirs("data", exist_ok=True)

nltk.download("movie_reviews", quiet=True)
from nltk.corpus import movie_reviews  # noqa: E402  (import after download)

rows = []
for cat in movie_reviews.categories():          # 'neg', 'pos'
    for fid in movie_reviews.fileids(cat):
        text = movie_reviews.raw(fid).replace("\n", " ").strip()
        rows.append({"text": text, "label": "positive" if cat == "pos" else "negative"})

df = pd.DataFrame(rows).sample(frac=1, random_state=42).reset_index(drop=True)
df.to_csv("data/movie_reviews.csv", index=False)
print("Wrote data/movie_reviews.csv", df.shape)
print(df["label"].value_counts().to_dict())

# Sentiment Analysis — Capstone (Week 4)

**Vortex AI & ML Internship — Week 4 submission (Advanced)**

An end-to-end **NLP** project: classify movie-review text as **positive** or
**negative**. This is the capstone task — raw text in, sentiment out.

## What I built

A single Jupyter notebook,
[`week4_sentiment_analysis.ipynb`](week4_sentiment_analysis.ipynb), that:

1. Loads **2,000 labelled movie reviews** (`data/movie_reviews.csv`, perfectly
   balanced 1,000 positive / 1,000 negative — the NLTK *movie_reviews* corpus).
2. **Cleans** the text: lowercases and strips non-letters with a regular
   expression (`re.sub(r"[^a-zA-Z\s]", "", text)`).
3. Converts text to numeric features with **TF-IDF** (top 5,000 terms,
   English stop-words removed).
4. Splits 80/20 (stratified) and trains a **Logistic Regression** classifier.
5. Evaluates with **accuracy** and **F1-score**, plus a **confusion matrix** and
   the most influential positive/negative words.
6. Tests the model on **3 of my own sentences**.
7. Ends with a written summary and an honest limitation.

## Results (held-out test set, 400 reviews)

| Metric   | Score |
|----------|:-----:|
| Accuracy | **0.830** |
| F1-score | **0.827** |

Well above the 50% chance baseline. The learned word weights are intuitive —
top positive words include *great*, *excellent*, *best*; top negative words
include *bad*, *worst*, *boring*, *stupid*.

### My own test sentences

| Sentence | Predicted |
|----------|:---------:|
| "This was the best experience ever, I absolutely loved every minute of it." | POSITIVE ✅ |
| "This was a complete waste of time and money, utterly boring and disappointing." | NEGATIVE ✅ |
| "The acting was brilliant and the story kept me hooked until the very end." | POSITIVE ✅ |

All three match what a human would say.

## How to run it

**Requirements:** Python 3.11+.

```bash
# 1. (optional) create a virtual environment
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

# 2. install dependencies
pip install -r requirements.txt

# 3. open the notebook and run all cells
jupyter notebook week4_sentiment_analysis.ipynb
```

Or run it headless:

```bash
jupyter nbconvert --to notebook --execute --inplace week4_sentiment_analysis.ipynb
```

The dataset is stored locally as a CSV, so the notebook runs **fully offline** —
no NLTK download needed at run time.

## Project structure

```
week 4/
├── data/
│   └── movie_reviews.csv             # 2,000 labelled reviews (runs offline)
├── week4_sentiment_analysis.ipynb    # the notebook (main deliverable)
├── build_notebook.py                 # script that generates the notebook
├── prepare_data.py                   # script that regenerates the dataset
├── requirements.txt                  # dependencies
└── README.md
```

## Limitation

The model is a **bag-of-words** approach — it ignores word order and context, so
it struggles with **negation and sarcasm**. A sentence like *"this movie was not
good at all"* can be misread because the model sees the positive word *good*
without understanding the *not* that flips its meaning. A larger dataset and a
sequence-aware model (e.g. a transformer) would handle this far better.

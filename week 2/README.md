# Titanic Survival — Binary Classification (Week 2)

**Vortex AI & ML Internship — Week 2 submission**

A simple, honest machine-learning project: train a classification model to predict whether
a Titanic passenger **survived** (1) or **did not survive** (0), then evaluate how well it does.

## What I built

A single Jupyter notebook, [`titanic_classification.ipynb`](titanic_classification.ipynb), that:

1. Loads the cleaned Titanic dataset (`data/titanic.csv`, 891 passengers).
2. Selects a clean feature set and **drops leakage columns** (e.g. `alive`, which is just the
   target relabelled) so the score is trustworthy.
3. Handles missing values (`age` → median, `embarked` → most common port).
4. Encodes categorical features (`sex`, `embarked`) into numbers with `pd.get_dummies`.
5. Splits the data 80/20 (stratified, `random_state=42`).
6. Trains a **Logistic Regression** model and evaluates it on 4 metrics.
7. Trains a **Decision Tree** for comparison.
8. Interprets the results and lists limitations + next steps (markdown cells).

### Features used
`pclass`, `sex`, `age`, `sibsp`, `parch`, `fare`, `embarked` → target `survived`.

## Results (held-out test set, 179 passengers)

| Model               | Accuracy | Precision | Recall | F1    |
|---------------------|:--------:|:---------:|:------:|:-----:|
| Logistic Regression | **0.804** | 0.793     | 0.667  | 0.724 |
| Decision Tree       | 0.788    | 0.844     | 0.551  | 0.667 |

Logistic Regression reaches ~80% accuracy — clearly better than the ~62% baseline of always
guessing "did not survive". The model reproduces the historical "women and children first"
pattern: being male sharply lowers survival odds, while higher passenger class raises them.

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
jupyter notebook titanic_classification.ipynb
```

Or run it headless from the command line:

```bash
jupyter nbconvert --to notebook --execute --inplace titanic_classification.ipynb
```

## Project structure

```
week 2/
├── data/
│   └── titanic.csv               # dataset (local copy, runs offline)
├── titanic_classification.ipynb  # the notebook (main deliverable)
├── build_notebook.py             # script that generates the notebook from code
├── requirements.txt              # pinned dependencies
└── README.md
```

## Limitations & next steps

- Small dataset (891 rows); simple median/mode imputation flattens real variation.
- Dropped potentially useful raw signals (name titles, cabin/deck) to keep things clean.
- **Next:** feature engineering (titles, `family_size`, age/fare buckets), cross-validation
  instead of a single split, and a stronger model such as `RandomForestClassifier`.

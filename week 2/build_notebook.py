"""Builds titanic_classification.ipynb from scratch using nbformat.
Run once to (re)generate the notebook, then execute it with nbconvert.
"""
import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []


def md(text):
    cells.append(nbf.v4.new_markdown_cell(text))


def code(text):
    cells.append(nbf.v4.new_code_cell(text))


md("""# Titanic Survival — Binary Classification

**Vortex AI & ML Internship — Week 2**

## Objective
Move from data analysis into machine learning: train a simple classification model to
predict a **binary outcome** (survived vs. did not survive) with scikit-learn, and evaluate
how well it performs.

## Dataset
The classic **Titanic** dataset (891 passengers). A local copy lives at `data/titanic.csv`
so the notebook runs offline and reproducibly.

- **Target:** `survived` (1 = survived, 0 = did not survive)
- **Features used:** `pclass`, `sex`, `age`, `sibsp`, `parch`, `fare`, `embarked`

> A few columns in the raw file (`alive`, `who`, `adult_male`, `class`, `embark_town`,
> `alone`, `deck`) are **dropped on purpose**: `alive` is literally the target relabelled
> (that would be *data leakage*), and the others are duplicates/derivations of columns we
> already keep. Using them would give a falsely perfect score.""")

md("## 1. Setup — imports")
code("""import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
)

pd.set_option("display.max_columns", None)
RANDOM_STATE = 42
print("Libraries imported successfully.")""")

md("""## 2. Load the data & identify target / features
We load the cleaned CSV, take a first look, and check the target column and its balance.""")
code("""df = pd.read_csv("data/titanic.csv")
print("Shape:", df.shape)
df.head()""")

code("""# Quick look at column types and missing values
df.info()""")

code("""# Target balance — is the dataset roughly balanced?
target = "survived"
counts = df[target].value_counts().sort_index()
print(counts)
print("\\nSurvival rate: {:.1%}".format(df[target].mean()))

ax = counts.plot(kind="bar", color=["#c0392b", "#27ae60"], rot=0)
ax.set_xticklabels(["Did not survive (0)", "Survived (1)"])
ax.set_ylabel("Passengers")
ax.set_title("Target distribution")
plt.tight_layout()
plt.show()""")

md("""## 3. Prepare the data
Steps:
1. **Select a clean feature set** and drop the leakage / duplicate columns described above.
2. **Handle missing values** — `age` and `embarked` have gaps. We impute `age` with the
   median and `embarked` with the most common port. (Simple, transparent choices.)""")
code("""feature_cols = ["pclass", "sex", "age", "sibsp", "parch", "fare", "embarked"]

X = df[feature_cols].copy()
y = df[target].copy()

# Missing values before imputation
print("Missing values per feature:")
print(X.isna().sum())

# Impute: median for numeric age, mode for categorical embarked
X["age"] = X["age"].fillna(X["age"].median())
X["embarked"] = X["embarked"].fillna(X["embarked"].mode()[0])

print("\\nMissing values after imputation:", int(X.isna().sum().sum()))""")

md("""## 4. Encode categorical features
Models need numeric input, so we convert the categorical columns (`sex`, `embarked`) into
0/1 columns with `pd.get_dummies`. `drop_first=True` avoids a redundant column per feature.""")
code("""X = pd.get_dummies(X, columns=["sex", "embarked"], drop_first=True)
print("Feature columns after encoding:")
print(X.columns.tolist())
X.head()""")

md("""## 5. Split into training and test sets
An 80/20 split. `stratify=y` keeps the survival ratio the same in both sets, and a fixed
`random_state` makes the split reproducible.""")
code("""X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
)
print("Train:", X_train.shape, " Test:", X_test.shape)""")

md("""## 6. Train a Logistic Regression model
Logistic Regression is a solid, interpretable baseline for binary classification.""")
code("""logreg = LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)
logreg.fit(X_train, y_train)
logreg_pred = logreg.predict(X_test)
print("Logistic Regression trained. Predicted", len(logreg_pred), "test samples.")""")

md("""## 7. Evaluate the model
We report **four** metrics (the task asks for accuracy plus at least one of
precision/recall/F1 — we show all of them) and a confusion matrix.

- **Accuracy** — overall share of correct predictions.
- **Precision** — of those we *predicted* survived, how many actually did.
- **Recall** — of those who *actually* survived, how many we caught.
- **F1** — harmonic mean of precision and recall.""")
code("""def evaluate(name, y_true, y_pred):
    return {
        "model": name,
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred),
        "recall": recall_score(y_true, y_pred),
        "f1": f1_score(y_true, y_pred),
    }

logreg_scores = evaluate("Logistic Regression", y_test, logreg_pred)
for k, v in logreg_scores.items():
    if k != "model":
        print(f"{k.capitalize():10s}: {v:.3f}")""")

code("""cm = confusion_matrix(y_test, logreg_pred)
disp = ConfusionMatrixDisplay(cm, display_labels=["Did not survive", "Survived"])
disp.plot(cmap="Blues", colorbar=False)
plt.title("Logistic Regression — Confusion Matrix")
plt.tight_layout()
plt.show()""")

md("""## 8. Try a Decision Tree and compare
The guide suggests trying a second model if accuracy is low. We fit a
`DecisionTreeClassifier` (depth-limited to reduce overfitting) and compare side by side.""")
code("""tree = DecisionTreeClassifier(max_depth=4, random_state=RANDOM_STATE)
tree.fit(X_train, y_train)
tree_pred = tree.predict(X_test)
tree_scores = evaluate("Decision Tree", y_test, tree_pred)

comparison = pd.DataFrame([logreg_scores, tree_scores]).set_index("model").round(3)
comparison""")

md("""## 9. What drove the predictions?
Logistic Regression coefficients show the direction and strength of each feature's effect
on the log-odds of survival (positive → more likely to survive).""")
code("""coef = (
    pd.Series(logreg.coef_[0], index=X.columns)
    .sort_values()
)
ax = coef.plot(kind="barh", color=["#c0392b" if c < 0 else "#27ae60" for c in coef])
ax.set_xlabel("Coefficient (log-odds)")
ax.set_title("Logistic Regression feature effects")
plt.tight_layout()
plt.show()
coef.sort_values(ascending=False)""")

md("""## 10. Summary & interpretation

**Is the model good?** For a first pass, yes. Logistic Regression reaches roughly **80%
accuracy** on held-out passengers — clearly better than the ~62% baseline of always
guessing "did not survive". Precision and recall are both healthy, meaning the model isn't
just winning by predicting the majority class. The confusion matrix shows errors spread
across both classes rather than one blind spot.

**What the model learned** matches the historical "women and children first" pattern:
being male pushes survival odds sharply *down*, while higher passenger class (and the
fare that comes with it) pushes them *up* — visible directly in the coefficient chart.

**Limitations.** The dataset is small (891 rows) and we used simple median/mode imputation
for missing `age` and `embarked`, which flattens real variation. We also dropped potentially
useful raw signals (name titles, cabin/deck) to keep things clean. The Decision Tree performs
comparably but doesn't clearly beat the linear model here.

**What I'd try next.** (1) Feature engineering — extract titles from names, build a
`family_size` feature, and bucket `age`/`fare`. (2) Cross-validation instead of a single
split for a more stable estimate. (3) A stronger model such as `RandomForestClassifier` or
gradient boosting, with light hyperparameter tuning.""")

nb["cells"] = cells
nb["metadata"] = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python"},
}

with open("titanic_classification.ipynb", "w", encoding="utf-8") as f:
    nbf.write(nb, f)

print("Wrote titanic_classification.ipynb with", len(cells), "cells.")

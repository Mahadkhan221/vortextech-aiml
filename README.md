# Vortex Tech — AI & ML Internship (Week 1, Beginner)

## Data Cleaning and Exploratory Analysis

This repository contains my Week 1 submission for the **Vortex Tech AI & ML Internship**.
The goal of the task is to take a raw, slightly messy dataset and prepare it for analysis
using **Python + Pandas**, then produce basic summary statistics and visualizations.

## What I built

A Jupyter notebook ([`week1_data_cleaning.ipynb`](week1_data_cleaning.ipynb)) that:

1. **Loads** a messy student-performance dataset (232 rows).
2. **Identifies** problems — missing values, duplicate rows, and incorrect data types.
3. **Cleans** the data:
   - Converts `study_hours` from text like `"6.5 hrs"` to a numeric float.
   - Converts `enrollment_date` from text to a real `datetime`.
   - Standardises inconsistent `gender` labels (`M / male / Female / f` → `Male` / `Female`).
   - Handles missing values (mean/median fill for numeric columns, drop for categorical),
     with a written justification for each column.
   - Removes duplicate rows.
4. Produces **summary statistics** — `describe()`, explicit mean/median, `value_counts()`,
   and a group-by.
5. Produces **visualizations** — a histogram of exam scores and two bar charts, each with
   titles and axis labels.

Markdown cells throughout explain what each step does and what was observed.

## Files

| File | Description |
|---|---|
| `week1_data_cleaning.ipynb` | The main notebook (with outputs and charts already rendered). |
| `students_messy.csv` | The raw, messy dataset used in the notebook. |
| `generate_dataset.py` | Script that generated the messy dataset (standard library only). |
| `requirements.txt` | Python dependencies. |

## Dataset

`students_messy.csv` is a **synthetic** student-performance dataset created with
`generate_dataset.py`. Deliberate "messiness" was injected so there is something realistic
to clean: missing values, fully-duplicated rows, a text date column, a numeric column stored
as text with stray units, and inconsistent categorical spellings.

## How to run

1. Install Python 3 from [python.org](https://www.python.org/) if you don't have it.
2. Install the dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. (Optional) regenerate the dataset:
   ```bash
   python generate_dataset.py
   ```
4. Launch Jupyter and open the notebook:
   ```bash
   jupyter notebook week1_data_cleaning.ipynb
   ```
5. Run all cells (**Kernel → Restart & Run All**).

## Tech stack

- Python 3
- pandas
- matplotlib
- seaborn
- Jupyter Notebook

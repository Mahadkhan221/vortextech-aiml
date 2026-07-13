"""
generate_dataset.py
-------------------
Creates a deliberately *messy* student-performance dataset so that the
data-cleaning notebook has something realistic to clean.

The messiness we inject on purpose:
  * Missing values in several columns (age, gender, attendance_pct, exam_score)
  * Fully duplicated rows
  * A date column stored as free-form text ("enrollment_date")
  * A numeric column stored as text with stray units/whitespace ("study_hours")
  * Inconsistent categorical spellings for "gender" (M / male / Female / f ...)

Only the Python standard library is used, so this runs anywhere.
Run:  python generate_dataset.py
Output: students_messy.csv
"""

import csv
import random

random.seed(42)  # reproducible output

N = 220  # number of "clean" base rows before we add duplicates

first_names = [
    "Ali", "Sara", "John", "Ayesha", "Bilal", "Emma", "Omar", "Liam", "Noor",
    "Zara", "Hassan", "Olivia", "Ahmed", "Sophia", "Usman", "Mia", "Fatima",
    "Ethan", "Hiba", "Daniel", "Maryam", "Lucas", "Amna", "Adam", "Sana",
]
last_names = [
    "Khan", "Ahmed", "Smith", "Malik", "Butt", "Jones", "Raza", "Brown",
    "Iqbal", "Ali", "Chaudhry", "Wilson", "Sheikh", "Taylor", "Farooq",
]
genders = ["Male", "M", "male", "Female", "F", "female", "f", "m"]
grades = ["A", "B", "C", "D", "F"]
months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
          "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def make_row(i):
    name = f"{random.choice(first_names)} {random.choice(last_names)}"

    # age: mostly present, occasionally missing (blank string)
    age = random.randint(17, 25)
    age_val = "" if random.random() < 0.06 else age

    # gender: inconsistent spellings, sometimes missing
    gender_val = "" if random.random() < 0.05 else random.choice(genders)

    # study_hours: stored as TEXT with stray units -> forces type fixing
    hours = round(random.uniform(0, 8), 1)
    study_hours_val = f"{hours} hrs" if random.random() < 0.5 else str(hours)

    # attendance percentage: numeric, some missing
    attendance = random.randint(40, 100)
    attendance_val = "" if random.random() < 0.08 else attendance

    # exam_score: numeric, correlated loosely with study + attendance, some missing
    base = 30 + hours * 5 + attendance * 0.3 + random.uniform(-10, 10)
    score = max(0, min(100, round(base)))
    exam_score_val = "" if random.random() < 0.07 else score

    # grade: categorical letter grade
    grade_val = random.choice(grades)

    # enrollment_date: free-form TEXT date -> needs pd.to_datetime
    day = random.randint(1, 28)
    mon = random.choice(months)
    year = random.choice([2023, 2024])
    enrollment_date = f"{day}-{mon}-{year}"

    return [i, name, gender_val, age_val, study_hours_val,
            attendance_val, exam_score_val, grade_val, enrollment_date]


header = ["student_id", "name", "gender", "age", "study_hours",
          "attendance_pct", "exam_score", "grade", "enrollment_date"]

rows = [make_row(i) for i in range(1, N + 1)]

# Inject fully-duplicated rows (copy 12 existing rows verbatim)
for r in random.sample(rows, 12):
    rows.append(list(r))

with open("students_messy.csv", "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(header)
    writer.writerows(rows)

print(f"Wrote students_messy.csv with {len(rows)} rows "
      f"({N} base + {len(rows) - N} duplicates).")

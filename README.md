# ⚗️ Data Science

Applied Data Science — Models, Theory, and Practice

This repository contains a collection of data science notebooks focused on
machine learning models and their theoretical foundations.

The projects emphasize understanding *why* a model works,
not just how to run it.

---

## 🎯 Scope of this repository

This repository is centered around:
- Python notebooks
- machine learning models
- statistical and mathematical foundations
- clear theoretical explanations with formulas

The goal is to connect:
- theory
- implementation
- interpretation

rather than treating ML as a black box.

---

## 🧪 Primary Use Case — Credit Scoring

The main dataset used in this repository is related to **credit scoring**.

The objective is to model and assess credit risk by:
- predicting default probability
- understanding the drivers of risk
- evaluating model performance and stability

This use case is well-suited for:
- binary classification
- probability estimation
- model interpretability
- real-world constraints

---

## 📈 Modeling Approach

Typical topics covered include:
- logistic regression
- feature selection
- probability theory and statistics
- model evaluation metrics (AUC, KS, confusion matrix, etc.)
- bias, variance, and regularization
- interpretation of coefficients and decision boundaries

Formulas and theoretical concepts are explicitly detailed to ensure
a solid understanding of the models.

---

## 📊 From theory to implementation

Each notebook generally follows this structure:
1. problem formulation
2. theoretical background
3. data exploration
4. model implementation
5. evaluation and interpretation
6. discussion of limitations

---

## 🧰 Tools & Stack

- Python
- NumPy
- Pandas
- Scikit-learn
- Statsmodels
- Statistics & probability
- Jupyter notebooks

---

## 📓 Notebooks

| # | Topic |
|---|---|
| 1 | Data preparation and exploration |
| 2 | Supervised discretisation of continuous variables |
| 3 | Logistic regression: selection, score grid, thresholds |
| 4 | Ridge-penalised logistic regression |
| 5 | Lasso, adaptive lasso, group lasso, elastic net |
| 6 | PLS logistic regression |
| 7 | CART decision tree |
| 8 | Random forest and Extra-Trees |
| 9 | Bagging |

`logit_app.py` is a small Streamlit demo of the logistic model from notebook 3.
The model is trained when the app starts. Its calculations are in `scoring_utils.py`.

---

## ▶️ Run it

Python 3.12 is recommended.

```bash
# Notebooks
pip install -r requirements-notebooks.txt
jupyter notebook

# Demo app
pip install -r requirements.txt
streamlit run logit_app.py

# Demo app with Docker, then open http://localhost:8501
docker build -t credit-scoring-app .
docker run --rm -p 8501:8501 credit-scoring-app

# Tests
pip install -r requirements.txt pytest
pytest
```

---

## ⚠️ Known limitations

- **Optimistic test scores.** In notebooks 3, 4 and 5, the test sample is also used
  to choose variables or penalties. The AUC values shown there are not
  independent estimates of performance.
- **A single split.** Results rely on one 70/30 split (300 test rows). For the
  logistic model of notebook 3, the test AUC is 0.806 on this split, but 0.776 on
  average over 200 random splits. Small gaps between models are not meaningful.
- **Not real default rates.** The sample contains 30% bad credits, which were
  heavily oversampled. Predicted probabilities only apply to this sample.
- **Old and imperfect data.** The credits date from 1973 to 1975, and the original
  coding table contains errors (see below).

This is a learning project. It must not be used for real credit decisions.

---

## 📚 Sources

- **Method.** The notebooks follow the case study of Stéphane Tufféry,
  *Modélisation prédictive et apprentissage statistique avec R*, Éditions Technip.
  They adapt its R approach to Python. "The book" and "the author" in the
  notebooks refer to this work.
- **Data.** [Statlog (German Credit Data)](https://archive.ics.uci.edu/dataset/144/statlog+german+credit+data),
  Hans Hofmann, UCI Machine Learning Repository. `german.data` is the original
  file, `credit.csv` adds column names, and `credit2.csv` is the recoded version.
- **Coding errors.** Ulrike Grömping, *South German Credit Data: Correcting a
  Widely Used Data Set*, Report 4/2019, Beuth University of Applied Sciences Berlin.
  Corrected data: [South German Credit](https://archive.ics.uci.edu/dataset/573/south+german+credit+update).

---

## 🧭 Positioning

This repository complements **analytics engineering** by focusing on:
- modeling and inference
- statistical reasoning
- machine learning foundations

It is intentionally notebook-centric and theory-oriented.

---

## 📜 Philosophy

A model without understanding is just noise.

Data science starts with theory and ends with interpretation.

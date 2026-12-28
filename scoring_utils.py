"""Shared functions: data loading, train/test split, model and threshold metrics."""
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score

DATA_PATH = Path(__file__).resolve().parent / 'credit2.csv'

FORMULA = (
    'presence_unpaid ~ accounts + history_credit + duration_credit + age '
    '+ savings + guarantees + other_credits'
)

# The other variables are already recoded in credit2.csv
HISTORY_CREDIT_MAPPING = {
    'A30': 'Credits in arrears',
    'A31': 'Credits in arrears',
    'A32': 'No credits or ongoing without delay',
    'A33': 'No credits or ongoing without delay',
    'A34': 'Past credits without delay'
}

# Cost matrix of the Statlog documentation (german.doc)
COST_FALSE_NEGATIVE = 5  # a bad customer is accepted
COST_FALSE_POSITIVE = 1  # a good customer is refused

# Refusing is cheaper as soon as p * 5 >= (1 - p) * 1
COST_THRESHOLD = COST_FALSE_POSITIVE / (COST_FALSE_POSITIVE + COST_FALSE_NEGATIVE)


def load_data(path=DATA_PATH):
    """Load credit2.csv and group the credit history categories."""
    credit2 = pd.read_csv(path)
    credit2['history_credit'] = credit2['history_credit'].replace(HISTORY_CREDIT_MAPPING)
    return credit2


def split_data(credit2, test_size=0.3, random_state=42):
    """Shuffle, then split. Same split as in the notebooks."""
    shuffled_data = credit2.sample(frac=1, random_state=random_state)
    split_point = int(len(shuffled_data) * (1 - test_size))
    train = shuffled_data.iloc[:split_point].reset_index(drop=True)
    test = shuffled_data.iloc[split_point:].reset_index(drop=True)
    return train, test


def fit_logit(train):
    """Fit the logistic model kept in notebook 3."""
    return smf.glm(
        formula=FORMULA,
        data=train,
        family=sm.families.Binomial(link=sm.genmod.families.links.Logit())
    ).fit()


def discretize_duration_credit(value):
    """Same classes as in notebook 1: 36 months belongs to the last one."""
    if value < 15:
        return "[0.0, 15.0)"
    if value < 36:
        return "[15.0, 36.0)"
    return "[36.0, inf)"


def discretize_age(value):
    """Same classes as in notebook 1: 25 belongs to the second one."""
    if value < 25:
        return "[0.0, 25.0)"
    return "[25.0, inf)"


def threshold_metrics(y_true, scores, threshold):
    """Metrics when every score greater than or equal to the threshold is refused."""
    y_pred = (np.asarray(scores) >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    return {
        'confusion_matrix': cm,
        'precision': precision_score(y_true, y_pred, zero_division=0),
        'recall': recall_score(y_true, y_pred, zero_division=0),
        'f1': f1_score(y_true, y_pred, zero_division=0),
        'cost': int(COST_FALSE_NEGATIVE * cm[1, 0] + COST_FALSE_POSITIVE * cm[0, 1]),
    }


def perfect_lift(rpp, prop_positive):
    """Lift of a model that ranks every bad file first."""
    return 1 / np.maximum(rpp, prop_positive)

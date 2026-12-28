"""Tests of the demo app and of its calculations."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import precision_score, recall_score, roc_auc_score
from streamlit.testing.v1 import AppTest

import scoring_utils as su

ROOT = Path(__file__).resolve().parent.parent
APP = str(ROOT / 'logit_app.py')


@pytest.fixture(scope='module')
def scored():
    train, test = su.split_data(su.load_data())
    model = su.fit_logit(train)
    return model, test['presence_unpaid'], model.predict(test)


# --- Classes: the form must follow the training data ---

@pytest.mark.parametrize('column, function', [
    ('duration_credit', su.discretize_duration_credit),
    ('age', su.discretize_age),
])
def test_classes_match_training_data(column, function):
    raw = pd.read_csv(ROOT / 'credit.csv')
    recoded = pd.read_csv(ROOT / 'credit2.csv')
    assert (raw[column].map(function) == recoded[column]).all()


@pytest.mark.parametrize('value, expected', [
    (14, '[0.0, 15.0)'), (15, '[15.0, 36.0)'), (35, '[15.0, 36.0)'), (36, '[36.0, inf)'),
])
def test_duration_bounds(value, expected):
    assert su.discretize_duration_credit(value) == expected


@pytest.mark.parametrize('value, expected', [(24, '[0.0, 25.0)'), (25, '[25.0, inf)')])
def test_age_bounds(value, expected):
    assert su.discretize_age(value) == expected


# --- Metrics ---

def test_model_is_the_one_of_notebook_3(scored):
    model, y_true, scores = scored
    assert model.params['Intercept'] == pytest.approx(-0.127794, abs=1e-5)
    assert model.params['accounts[T.No account]'] == pytest.approx(-1.858242, abs=1e-5)
    assert roc_auc_score(y_true, scores) == pytest.approx(0.806, abs=1e-3)


@pytest.mark.parametrize('threshold', [su.COST_THRESHOLD, 0.45, 0.5, 0.54])
def test_metrics_use_the_exact_threshold(scored, threshold):
    _, y_true, scores = scored
    metrics = su.threshold_metrics(y_true, scores, threshold)
    refused = scores >= threshold
    assert metrics['precision'] == pytest.approx(precision_score(y_true, refused))
    assert metrics['recall'] == pytest.approx(recall_score(y_true, refused))


def test_cost_on_a_small_example():
    # one bad customer accepted (5), two good customers refused (1 each)
    metrics = su.threshold_metrics([1, 0, 0, 0], [0.2, 0.7, 0.8, 0.1], 0.5)
    assert metrics['cost'] == 7


def test_metrics_when_nobody_is_refused():
    metrics = su.threshold_metrics([1, 0], [0.2, 0.1], 0.5)
    assert (metrics['precision'], metrics['recall'], metrics['cost']) == (0, 0, 5)


def test_perfect_lift():
    # with 30% of bad files: 1 / 0.3 until they are all found, then 1 / rpp
    lift = su.perfect_lift(np.array([0.1, 0.3, 0.5, 1.0]), 0.3)
    assert lift == pytest.approx([1 / 0.3, 1 / 0.3, 2, 1])


# --- App ---

def open_app():
    app = AppTest.from_file(APP, default_timeout=60).run()
    assert not app.exception
    return app


def click(app, label):
    next(b for b in app.button if b.label == label).click()
    app.run()
    assert not app.exception
    return app


def fill_form(app, duration):
    for box, value in zip(app.selectbox, [
        'CC < 0 euros', 'Credits in arrears', '< 500 euros',
        'Without guarantor', 'No external credit',
    ]):
        box.select(value)
    app.slider[0].set_value(duration)
    app.number_input[0].set_value(40)
    return app


def test_home_opens_and_asks_for_missing_fields():
    app = click(open_app(), 'Predict')
    assert 'fill in all the options' in app.error[0].value


@pytest.mark.parametrize('duration, expected', [(35, '67.20%'), (36, '79.18%')])
def test_prediction_around_36_months(duration, expected):
    app = click(fill_form(open_app(), duration), 'Predict')
    assert any(expected in m.value for m in app.markdown)


def test_cost_threshold_changes_the_decision():
    # this profile is between 1/6 and 0.5
    app = fill_form(open_app(), 20)
    app.selectbox[0].select('No account')
    app = click(app, 'Predict')
    assert app.success and not app.error
    app.radio[0].set_value(app.radio[0].options[1])
    app = click(app, 'Predict')
    assert app.error and not app.success


def test_other_pages_open():
    app = click(open_app(), 'Model Explanation')
    assert len(app.header) == 10
    assert any('72.73%' in m.value for m in app.markdown)  # precision at 0.5
    click(app, 'Contact')

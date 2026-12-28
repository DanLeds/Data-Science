import streamlit as st
import pandas as pd
from sklearn.metrics import roc_auc_score, precision_recall_curve, roc_curve
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import plotly.express as px
import plotly.graph_objs as go
import plotly.figure_factory as ff

from scoring_utils import (
    COST_THRESHOLD,
    discretize_age,
    discretize_duration_credit,
    fit_logit,
    load_data,
    perfect_lift,
    split_data,
    threshold_metrics,
)

# Configuration de la page : doit rester la première commande Streamlit
st.set_page_config(
    page_title="Scoring Credit App",
    page_icon="$",
    layout="centered",
    initial_sidebar_state="auto",
)


@st.cache_data
def get_train_test():
    """Charge et split les données avec cache."""
    return split_data(load_data())


@st.cache_resource
def get_model():
    """Entraîne le modèle avec cache."""
    train_data, _ = get_train_test()
    return fit_logit(train_data)


train, test = get_train_test()
logit_model = get_model()

if 'selected' not in st.session_state:
    st.session_state.selected = "Home"

with st.sidebar:
    st.header("Main Menu")
    if st.button("Home"):
        st.session_state.selected = "Home"
    if st.button("Model Explanation"):
        st.session_state.selected = "Model Explanation"
    if st.button("Contact"):
        st.session_state.selected = "Contact"

selected = st.session_state.selected


# Page Home
if selected == "Home":
    st.title("Credit Risk Prediction")
    st.write("This app predicts the probability of a customer's non-payment based on several factors")

    accounts = st.selectbox(
        "accounts",
        ["", "No account", "CC < 0 euros", "CC [0-200 euros]", "CC > 200 euros"],
        index=0
    )
    history_credit = st.selectbox(
        "history_credit",
        ["", "No credits or ongoing without delay", "Credits in arrears", "Past credits without delay"],
        index=0
    )
    duration_credit_value = st.slider("Duration Credit (months)", min_value=6, max_value=72, step=1)
    age_value = st.number_input("Age", min_value=18, max_value=75, step=1)
    savings = st.selectbox(
        "savings",
        ["", "No savings", "> 500 euros", "< 500 euros"],
        index=0
    )
    guarantees = st.selectbox("guarantees", ["", "With guarantor", "Without guarantor"], index=0)
    other_credits = st.selectbox("other_credits", ["", "No external credit", "External credits"], index=0)

    duration_credit = discretize_duration_credit(duration_credit_value)
    age = discretize_age(age_value)

    input_data = pd.DataFrame({
        'accounts': [accounts],
        'history_credit': [history_credit],
        'duration_credit': [duration_credit],
        'age': [age],
        'savings': [savings],
        'guarantees': [guarantees],
        'other_credits': [other_credits]
    })

    default_threshold = "0.50 - both errors cost the same"
    cost_threshold = f"{COST_THRESHOLD:.2f} - accepting a bad customer costs 5 times more"
    threshold_choice = st.radio("Decision threshold", [default_threshold, cost_threshold])
    threshold = 0.5 if threshold_choice == default_threshold else COST_THRESHOLD

    if st.button("Predict"):
        if "" in [accounts, history_credit, savings, guarantees, other_credits]:
            st.error("Please fill in all the options before predicting.")
        else:
            prediction = logit_model.predict(input_data)
            st.write(f"The probability of non-payment is {prediction[0]:.2%}")

            if prediction[0] >= threshold:
                st.error("Warning: Customers are at high risk of non-payment.")
            else:
                st.success("Good: The customer is at low risk of non-payment.")

            st.caption(
                "This probability only applies to this sample, where 30% of credits are bad. "
                "It is not a real default rate."
            )


# Page Model Explanation
if selected == "Model Explanation":
    st.header("How the Logit model is explained")
    st.subheader("Logit Model Summary")

    st.text(logit_model.summary())

    null_deviance = -2 * logit_model.llnull
    residual_deviance = -2 * logit_model.llf

    st.write(f"Null Deviance: {null_deviance:.4f}")
    st.write(f"Residual Deviance: {residual_deviance:.4f}")
    st.write(f"AIC: {logit_model.aic:.4f}")
    st.write(f"Number of Fisher Scoring iterations: {logit_model.fit_history['iteration']}")

    predicted_probabilities = logit_model.predict(test)
    predicted_classes = (predicted_probabilities > 0.5).astype(int)
    y_test = test['presence_unpaid']

    auc = roc_auc_score(y_test, predicted_probabilities)
    st.write(f"Area Under The Curve ROC: {auc:.4f}")

    # Score Distribution Function
    st.header("How bad and good files are distributed")

    def ecdf(data):
        n = len(data)
        x = np.sort(data)
        y = np.arange(1, n + 1) / n
        return x, y

    x_0, y_0 = ecdf(predicted_probabilities[test['presence_unpaid'] == 0])
    x_1, y_1 = ecdf(predicted_probabilities[test['presence_unpaid'] == 1])

    common_x = np.unique(np.concatenate((x_0, x_1)))
    y_0_interp = np.interp(common_x, x_0, y_0)
    y_1_interp = np.interp(common_x, x_1, y_1)

    ks_stat = np.max(np.abs(y_0_interp - y_1_interp))
    ks_x = common_x[np.argmax(np.abs(y_0_interp - y_1_interp))]

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=x_0, y=y_0, mode='markers', name='Score=0',
        marker=dict(symbol='circle', color='blue')
    ))
    fig.add_trace(go.Scatter(
        x=x_1, y=y_1, mode='markers', name='Score=1',
        marker=dict(symbol='triangle-up', color='red')
    ))
    fig.add_trace(go.Scatter(
        x=[ks_x, ks_x],
        y=[y_0_interp[np.argmax(np.abs(y_0_interp - y_1_interp))],
           y_1_interp[np.argmax(np.abs(y_0_interp - y_1_interp))]],
        mode='lines', name='KS Statistic', line=dict(color='grey', dash='dot')
    ))
    fig.update_layout(
        title='Score Distribution Function',
        xaxis_title='x - Score (logit)',
        yaxis_title='Fn(x)',
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
    )
    st.plotly_chart(fig)

    # Score Density Plot
    fpr, tpr, thresholds = roc_curve(y_test, predicted_probabilities)
    ks = tpr - fpr
    max_ks_index = np.argmax(ks)
    optimal_threshold = thresholds[max_ks_index]

    st.header("What is the density for bad and good files")

    scores_good = predicted_probabilities[y_test == 0]
    scores_bad = predicted_probabilities[y_test == 1]

    fig = go.Figure()
    fig.add_trace(go.Histogram(
        x=scores_good, nbinsx=50, name='Good files (presence_unpaid=0)',
        opacity=0.7, histnorm='probability density', marker=dict(color='blue')
    ))
    fig.add_trace(go.Histogram(
        x=scores_bad, nbinsx=50, name='Bad files (presence_unpaid=1)',
        opacity=0.7, histnorm='probability density', marker=dict(color='red')
    ))
    fig.add_shape(
        type="line",
        x0=optimal_threshold, y0=0, x1=optimal_threshold, y1=1,
        line=dict(color="Green", width=3, dash="dash")
    )
    fig.add_annotation(
        x=optimal_threshold, y=0.5,
        text=f'Optimum threshold: {optimal_threshold:.2f}',
        showarrow=True, arrowhead=1
    )
    fig.update_layout(
        title="Score Density Functions with Optimal Threshold",
        xaxis_title="Score (predicted probability)",
        yaxis_title="Density",
        barmode='overlay'
    )
    st.plotly_chart(fig)

    # Boxplots
    st.header("How the good and bad files are well discriminated")

    test_with_scores = test.copy()
    test_with_scores['predicted_score'] = predicted_probabilities

    fig = px.box(
        test_with_scores,
        x='presence_unpaid',
        y='predicted_score',
        title='The score in each of the classes to be discriminated',
        labels={
            'presence_unpaid': 'Presence Unpaid',
            'predicted_score': 'Logit (Predicted Score)'
        },
        points="all",
        color='presence_unpaid'
    )
    st.plotly_chart(fig)

    # Score Grid
    st.header("How to put a weight on each modality's variable to measure its importance")
    st.subheader("Final Score Grid")

    coefficients = logit_model.params
    multiplier = 10

    scores = {k: v * multiplier for k, v in coefficients.items() if k != 'Intercept'}
    max_score = sum([abs(s) for s in scores.values()])
    normalized_scores = {k: (v / max_score) * 100 for k, v in scores.items()}

    data = {
        'VARIABLE': [],
        'MODALITY': [],
        'COEFF': []
    }

    for var in coefficients.index:
        if 'T.' in var:
            var_name, modality = var.split('T.')
        else:
            var_name = var
            modality = 'N/A'

        var_name = var_name.strip('[]').strip()
        modality = modality.strip('[]').strip()

        data['VARIABLE'].append(var_name)
        data['MODALITY'].append(modality)
        data['COEFF'].append(coefficients[var])

    param = pd.DataFrame(data)

    min_coeffs = pd.DataFrame(
        coefficients.groupby(coefficients.index.str.split('[').str[0]).min(),
        columns=['Min_Coefficient']
    )
    max_coeffs = pd.DataFrame(
        coefficients.groupby(coefficients.index.str.split('[').str[0]).max(),
        columns=['Max_Coefficient']
    )

    total = min_coeffs.join(max_coeffs)
    total.reset_index(inplace=True)
    total.rename(columns={'index': 'VARIABLE'}, inplace=True)
    total['Diff'] = total['Max_Coefficient'] - total['Min_Coefficient']
    total_weight = sum(total['Diff'])

    grid = pd.merge(param, min_coeffs, left_on='VARIABLE', right_index=True)
    grid['Modality_Weight'] = grid['COEFF'] - grid['Min_Coefficient']
    grid['WEIGHT'] = ((grid['Modality_Weight'] * 100) / total_weight)
    grid['WEIGHT'] = grid['WEIGHT'].round().astype(int)

    grid = grid[grid['VARIABLE'] != 'Intercept']
    grid.sort_values(by=['VARIABLE', 'MODALITY'], inplace=True)
    grid = grid[['VARIABLE', 'MODALITY', 'WEIGHT']]

    st.table(grid)

    # ROC Curve
    st.header("How the logit model is efficient 1")

    from sklearn.metrics import auc as calculate_auc

    y_true = test['presence_unpaid']
    scores_pred = predicted_probabilities
    fpr, tpr, _ = roc_curve(y_true, scores_pred)
    roc_auc_value = calculate_auc(fpr, tpr)

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=fpr, y=tpr, mode='lines',
        name=f'ROC curve (area = {roc_auc_value:.2f})',
        line=dict(color='blue', width=2)
    ))
    fig.add_trace(go.Scatter(
        x=[0, 1], y=[0, 1], mode='lines',
        name='Random', line=dict(color='grey', dash='dash')
    ))
    fig.update_layout(
        title='ROC curve for the logistic model',
        xaxis_title='False Positive Rate',
        yaxis_title='True Positive Rate',
        xaxis=dict(range=[0.0, 1.0]),
        yaxis=dict(range=[0.0, 1.05]),
        showlegend=True
    )
    st.plotly_chart(fig)

    # Lift Curve 1
    st.header("How the logit model is efficient 2")

    y_true_numeric = y_true.astype('int')
    prop_positive = y_true_numeric.mean()

    fpr, tpr, _ = roc_curve(y_true, scores_pred)
    rpp = fpr * (1 - prop_positive) + tpr * prop_positive

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=rpp, y=tpr, mode='lines',
        name='Lift curve', line=dict(color='blue', width=2)
    ))
    fig.add_trace(go.Scatter(
        x=[0, prop_positive, 1], y=[0, 1, 1], mode='lines',
        name='Perfect model', line=dict(color='grey', dash='dash')
    ))
    fig.update_layout(
        title='Lift curve for the logistic model',
        xaxis_title='Rate of Positive Predictions (RPP)',
        yaxis_title='True Positive Rate (TPR)',
        showlegend=True
    )
    st.plotly_chart(fig)

    # Lift Curve 2
    st.header("How the logit model is efficient 3")

    # Le lift n'est pas défini quand aucun dossier n'est retenu (rpp = 0)
    rpp_lift = rpp[rpp > 0]
    lift = tpr[rpp > 0] / rpp_lift

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=rpp_lift, y=lift, mode='lines',
        name='Lift curve', line=dict(color='blue', width=2)
    ))
    fig.add_trace(go.Scatter(
        x=rpp_lift, y=perfect_lift(rpp_lift, prop_positive), mode='lines',
        name='Perfect model', line=dict(color='grey', dash='dash')
    ))
    fig.update_layout(
        title='Lift curve for the logistic model',
        xaxis_title='Rate of Positive Predictions (RPP)',
        yaxis_title='Lift value',
        showlegend=True
    )
    st.plotly_chart(fig)

    # Precision/Recall Plot
    st.header("How to choose a threshold to maximise the performance of the model")

    precisions, recalls, pr_thresholds = precision_recall_curve(y_true, scores_pred)

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=pr_thresholds, y=precisions[:-1], mode='lines',
        name='Precision', line=dict(color='blue')
    ))
    fig.add_trace(go.Scatter(
        x=pr_thresholds, y=recalls[:-1], mode='lines',
        name='Recall', line=dict(color='green')
    ))
    fig.update_layout(
        title='Precision and Recall vs Decision Threshold',
        xaxis_title='Decision Threshold',
        yaxis_title='Score',
        legend=dict(x=0, y=1),
        margin=dict(l=0, r=0, t=40, b=20),
        template='plotly_white'
    )
    st.plotly_chart(fig)

    # Confusion Matrix
    chosen_threshold = st.slider(
        "Select Threshold",
        min_value=float(np.min(pr_thresholds)),
        max_value=float(np.max(pr_thresholds)),
        value=0.5, step=0.01
    )

    metrics = threshold_metrics(y_true, scores_pred, chosen_threshold)
    cm = metrics['confusion_matrix']

    fig = ff.create_annotated_heatmap(
        z=cm,
        x=['Predicted Negative', 'Predicted Positive'],
        y=['Actual Negative', 'Actual Positive'],
        annotation_text=[
            ['TN: {}'.format(cm[0, 0]), 'FP: {}'.format(cm[0, 1])],
            ['FN: {}'.format(cm[1, 0]), 'TP: {}'.format(cm[1, 1])]
        ],
        colorscale='Blues'
    )
    fig.update_layout(
        title=f'Confusion Matrix (Threshold = {chosen_threshold:.2f})',
        xaxis_title='Prediction',
        yaxis_title='Actual',
        margin=dict(l=50, r=50, t=50, b=50)
    )
    st.plotly_chart(fig)

    # Metrics
    st.write(f"**Precision:** {metrics['precision'] * 100:.2f}%")
    st.write(f"**Recall:** {metrics['recall'] * 100:.2f}%")
    st.write(f"**F1 Score:** {metrics['f1'] * 100:.2f}%")

    # Cost
    st.subheader("Cost of the decision")
    st.write(
        "The dataset documentation gives a cost of 5 for accepting a bad customer "
        "and 1 for refusing a good one. "
        f"The matching threshold is 1/6 ({COST_THRESHOLD:.2f}), not 0.5."
    )
    st.table(pd.DataFrame({
        'Threshold': [f"{t:.2f}" for t in (0.5, COST_THRESHOLD, chosen_threshold)],
        'Choice': ['Default', 'Cost-based', 'Selected above'],
        'Total cost on the test sample': [
            threshold_metrics(y_true, scores_pred, t)['cost']
            for t in (0.5, COST_THRESHOLD, chosen_threshold)
        ],
    }))


# Page Contact
if selected == "Contact":
    st.header("Contact")
    st.write("For any questions or feedback, please contact us.")

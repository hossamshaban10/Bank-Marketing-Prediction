"""Bank Marketing dashboard - Streamlit version (local option).
Run:  streamlit run app_streamlit.py
All numbers are read from data.json, exported by the executed notebook.
"""
import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

try:
    BASE = Path(__file__).resolve().parent
except NameError:
    BASE = Path.cwd()

st.set_page_config(page_title="Bank Marketing Dashboard", layout="wide")

DATA_FILE = BASE / "data.json"
if not DATA_FILE.exists():
    st.error(f"data.json not found in {BASE}. Keep it in the same folder as this app.")
    st.stop()

DATA = json.loads(DATA_FILE.read_text(encoding="utf-8"))
ASSETS = BASE / "assets"
if not ASSETS.is_dir():
    # Images may sit flat next to this file (repo upload) instead of inside assets/.
    ASSETS = BASE

MODEL_CANDIDATES = ["bank_marketing_model.pkl", "bank_marketing_best_model.joblib",
                    "bank_marketing_best_model.pkl"]
MODEL_PATH = next((BASE / n for n in MODEL_CANDIDATES if (BASE / n).exists()), None)
if MODEL_PATH is None:
    st.error("**Model file not found.** Expected one of these files next to this app:\n\n"
             + "\n".join(f"- `{n}`" for n in MODEL_CANDIDATES)
             + "\n\nDownload it from the notebook with "
             "`joblib.dump(model, 'bank_marketing_model.pkl')`, put it in this folder, then reload.")
    st.stop()

try:
    THRESHOLD = json.loads((BASE / "threshold.json").read_text(encoding="utf-8"))["threshold"]
except FileNotFoundError:
    THRESHOLD = DATA["selected_threshold"]

MODEL = joblib.load(MODEL_PATH)

DS, SPLIT, EDA = DATA["dataset"], DATA["split"], DATA["eda"]
BEST, AP = DATA["best_model"], DATA["average_precision"]
CM = DATA["confusion_matrix_at_threshold"]
TN, FP = CM[0]
FN, TP = CM[1]
N_POS = TP + FN
HIT_RATE = TP / (TP + FP) * 100 if (TP + FP) else 0.0
LIFT = HIT_RATE / DS["target_pct"]["yes"]

st.title("Bank Marketing — Term Deposit Prediction")
st.caption(f"Interactive dashboard · UCI Bank Marketing ({DS['rows']:,} customers) · "
           f"selected model **{BEST}** · threshold **{THRESHOLD:.2f}**")

tab_overview, tab_eda, tab_perf, tab_predict = st.tabs(
    ["Overview", "EDA", "Model Performance", "Customer Prediction"])

# ---------------------------------------------------------------- Overview
with tab_overview:
    st.subheader("Dataset")
    st.markdown(f"**{DATA['source']['name']}** · {DATA['source']['citation']}")
    st.write(f"{DATA['source']['period']} · file `{DATA['source']['file']}` "
             f"(separator `{DATA['source']['separator']}`)")
    st.markdown(f"Source: {DATA['source']['url']}")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Customers", f"{DS['rows']:,}")
    c2.metric("Features", f"{DS['n_features']}")
    c3.metric("Subscribed (yes)", f"{DS['target_pct']['yes']}%", f"{DS['target_counts']['yes']:,} customers")
    c4.metric("Imbalance ratio", f"1 : {DATA['imbalance_ratio']}")

    c5, c6, c7, c8 = st.columns(4)
    c5.metric("Missing values", DS["missing_values"])
    c6.metric("Duplicate rows", DS["duplicates_removed"])
    c7.metric("Train / Test", f"{SPLIT['train']:,} / {SPLIT['test']:,}")
    c8.metric("Features after encoding", SPLIT["features_after_ohe"])

    st.markdown("### Goal")
    st.write("Predict whether a customer will subscribe to a term deposit, so the campaign team can "
             "rank the call list by estimated probability instead of calling everyone.")
    st.info(f"A model that always answers \"no\" would score {DS['target_pct']['no']}% accuracy and find "
            f"zero subscribers, so the project is judged on Precision, Recall, F1-score and ROC-AUC.")
    st.image(str(ASSETS / "target_distribution.png"), caption="Target distribution in the full dataset", width=620)

# ---------------------------------------------------------------- EDA
with tab_eda:
    st.subheader("Exploratory data analysis")
    charts = {
        "Target distribution": "target_distribution.png",
        "Subscription rate by previous campaign outcome (poutcome)": "rate_poutcome.png",
        "Subscription rate by month": "rate_month.png",
        "Subscription rate by job": "rate_job.png",
        "Subscription rate by contact type": "rate_contact.png",
        "Subscription rate by housing loan": "rate_housing.png",
        "Subscription rate by education": "rate_education.png",
        "Subscription rate by marital status": "rate_marital.png",
        "Subscription rate by personal loan": "rate_loan.png",
        "Subscription rate by credit default": "rate_default.png",
        "Correlation heatmap (numerical features)": "correlation_heatmap.png",
    }
    choice = st.selectbox("Choose a chart", list(charts.keys()), index=1)
    left, right = st.columns([3, 4])
    with left:
        st.image(str(ASSETS / charts[choice]), width="stretch")

    def rate(feat, cat):
        for h in EDA["rate_highlights"]:
            if h["feature"] == feat and h["category"] == cat:
                return h["rate"]
        return "n/a"

    unk = EDA["unknown_pct"]
    ol = {o["feature"]: o["pct"] for o in EDA["outliers"]}
    with right:
        st.markdown(f"""
**1. Target.** {DS['target_counts']['no']:,} customers ({DS['target_pct']['no']}%) did not subscribe,
{DS['target_counts']['yes']:,} ({DS['target_pct']['yes']}%) did. Ratio 1 : {DATA['imbalance_ratio']}.

**2. Missing / unknown.** No missing values, no duplicates. `unknown` appears in
poutcome ({unk.get('poutcome')}%), contact ({unk.get('contact')}%), education ({unk.get('education')}%),
job ({unk.get('job')}%) and is kept as its own category.

**3. Strongest signals.** poutcome = success **{rate('poutcome','success')}%** vs unknown {rate('poutcome','unknown')}% ·
month Mar {rate('month','mar')}% vs May {rate('month','may')}% ·
job student {rate('job','student')}%, retired {rate('job','retired')}% vs blue-collar {rate('job','blue-collar')}% ·
contact cellular {rate('contact','cellular')}% vs unknown {rate('contact','unknown')}% ·
housing no {rate('housing','no')}% vs yes {rate('housing','yes')}%.

**4. `duration` is excluded.** It separates the classes very well
({EDA['duration_mean_yes']}s vs {EDA['duration_mean_no']}s) but is only known after the call — target leakage.

**5. Outliers (IQR).** balance {ol.get('balance')}%, duration {ol.get('duration')}%,
campaign {ol.get('campaign')}%, age {ol.get('age')}%. Kept: they are genuine values.
`pdays = -1` in {EDA['pdays_minus1_pct']}% of rows means "never contacted before".
""")
    st.markdown("### Subscription rate by category (from the dataset)")
    st.dataframe(pd.DataFrame(EDA["rate_highlights"]).rename(columns={
        "feature": "Feature", "category": "Category", "rate": "Subscription rate (%)"}),
        width="stretch", hide_index=True)

# ---------------------------------------------------------------- Performance
with tab_perf:
    st.subheader("Model performance (untouched test set)")
    st.write(f"Test set: **{SPLIT['test']:,} customers**, never used for training or tuning.")
    models_df = pd.DataFrame(DATA["models"])[["Model", "Accuracy", "Precision", "Recall", "F1-score", "ROC-AUC"]].round(3)
    st.dataframe(models_df, width="stretch", hide_index=True)
    b = [m for m in DATA["models"] if m["Model"] == BEST][0]
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("F1-score", f"{b['F1-score']:.3f}")
    c2.metric("ROC-AUC", f"{b['ROC-AUC']:.3f}")
    c3.metric("Precision", f"{b['Precision']:.3f}")
    c4.metric("Recall", f"{b['Recall']:.3f}")
    c5.metric("Avg Precision", f"{AP:.3f}")
    st.caption(f"Selected model: {BEST} · cross-validated F1 {DATA['rf_cv_f1']:.3f} · "
               f"threshold {THRESHOLD:.2f} · hit rate {HIT_RATE:.1f}% vs {DS['target_pct']['yes']}% random "
               f"({LIFT:.1f}x) · {FN:,} of {N_POS:,} subscribers missed.")

    c1, c2 = st.columns(2)
    c1.image(str(ASSETS / "model_comparison.png"), caption="All models on the test set", width="stretch")
    c2.image(str(ASSETS / "roc_curves.png"), caption="ROC curves", width="stretch")
    c1, c2 = st.columns(2)
    c1.image(str(ASSETS / "precision_recall.png"), caption=f"Precision-Recall (AP = {AP:.3f})", width="stretch")
    c2.image(str(ASSETS / "threshold_curve.png"), caption=f"F1 vs threshold ({THRESHOLD:.2f})", width="stretch")
    c1, c2 = st.columns(2)
    c1.image(str(ASSETS / "feature_importance.png"), caption="Top 15 feature importances", width="stretch")
    c2.image(str(ASSETS / "confusion_matrices.png"), caption="Confusion matrices (base models)", width="stretch")

    st.markdown("### Metrics at the two thresholds")
    st.dataframe(pd.DataFrame(DATA["threshold_metrics"]).round(3), width="stretch", hide_index=True)
    st.markdown("### Handling the class imbalance")
    st.dataframe(pd.DataFrame(DATA["imbalance"])[["Model", "Precision", "Recall", "F1-score", "ROC-AUC"]].round(3),
                 width="stretch", hide_index=True)

# ---------------------------------------------------------------- Prediction
with tab_predict:
    st.subheader("Customer prediction")
    st.write(f"The saved pipeline is applied as-is (no manual preprocessing); the decision uses "
             f"threshold **{THRESHOLD:.2f}**.")

    with st.form("customer"):
        c1, c2, c3 = st.columns(3)
        with c1:
            age = st.number_input("Age", 18, 95, 40)
            job = st.selectbox("Job", ["admin.", "blue-collar", "entrepreneur", "housemaid", "management",
                                       "retired", "self-employed", "services", "student", "technician",
                                       "unemployed", "unknown"])
            marital = st.selectbox("Marital status", ["divorced", "married", "single"])
            education = st.selectbox("Education", ["primary", "secondary", "tertiary", "unknown"])
            default = st.selectbox("Credit in default", ["no", "yes"])
        with c2:
            balance = st.number_input("Average yearly balance (EUR)", -8019, 102127, 1500)
            housing = st.selectbox("Housing loan", ["no", "yes"])
            loan = st.selectbox("Personal loan", ["no", "yes"])
            contact = st.selectbox("Contact type", ["cellular", "telephone", "unknown"])
            day = st.number_input("Last contact day of month", 1, 31, 15)
        with c3:
            month = st.selectbox("Last contact month",
                                 ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"])
            campaign = st.number_input("Contacts during this campaign", 1, 63, 1)
            pdays = st.number_input("Days since previous contact (-1 = never)", -1, 871, -1)
            previous = st.number_input("Contacts before this campaign", 0, 275, 0)
            poutcome = st.selectbox("Previous campaign outcome", ["unknown", "failure", "other", "success"], index=3)
        submitted = st.form_submit_button("Predict", type="primary")

    if submitted:
        row = pd.DataFrame([{
            "age": age, "job": job, "marital": marital, "education": education, "default": default,
            "balance": balance, "housing": housing, "loan": loan, "contact": contact, "day": day,
            "month": month, "campaign": campaign, "pdays": pdays, "previous": previous,
            "poutcome": poutcome,
        }])
        probability = float(MODEL.predict_proba(row)[0, 1])
        c1, c2 = st.columns(2)
        c1.metric("Probability of subscription", f"{probability * 100:.1f}%")
        if probability >= THRESHOLD:
            c2.success(f"PREDICTION: YES — high-potential customer, call first (≥ {THRESHOLD:.2f})")
        else:
            c2.info(f"PREDICTION: NO — low-potential customer (< {THRESHOLD:.2f})")
        st.progress(min(max(probability, 0.0), 1.0))
        st.caption(f"Raw probability {probability:.4f} · decision threshold {THRESHOLD:.2f} · "
                   f"model {MODEL_PATH.name}")
    else:
        st.caption("Fill the form and press Predict. Try switching 'Previous campaign outcome' to success "
                   "versus unknown — it is the strongest signal in the data.")

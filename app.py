from pathlib import Path

import joblib
import pandas as pd
import streamlit as st


st.set_page_config(
    page_title="Titanic | Passenger Survival Lab",
    page_icon="⚓",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Playfair+Display:wght@600;700&display=swap');
    :root { --ink:#132c3a; --muted:#607480; --sea:#087e83; --gold:#d7a85b; --paper:#f5f4ef; }
    .stApp,
    [data-testid="stAppViewContainer"],
    [data-testid="stMain"],
    [data-testid="stHeader"] {
        background:var(--paper) !important;
        color:var(--ink) !important;
        border:0 !important;
        outline:0 !important;
        box-shadow:none !important;
    }
    [data-testid="stMainBlockContainer"] { border:0 !important; outline:0 !important; }
    .stApp::before, .stApp::after { border:0 !important; box-shadow:none !important; }
    .block-container { max-width:1120px; padding-top:2rem; padding-bottom:2rem; }
    h1,h2,h3,p,div,label,button { font-family:'DM Sans',sans-serif; }
    .hero { background:linear-gradient(112deg,#102b39 0%,#164956 64%,#087e83 100%); border-radius:22px; padding:30px 38px 27px; color:#fff; position:relative; overflow:hidden; margin:0 0 19px; box-shadow:0 14px 34px #183b4924; }
    .hero:after { content:'1912'; position:absolute; right:34px; bottom:-23px; font:700 94px 'Playfair Display',serif; color:#ffffff0c; letter-spacing:4px; }
    .eyebrow { color:#efc982; text-transform:uppercase; letter-spacing:2.6px; font-size:11px; font-weight:700; margin-bottom:7px; }
    .hero h1 { color:#fff; font:700 37px 'Playfair Display',serif; margin:0 0 5px; letter-spacing:-.4px; }
    .hero p { color:#d3e1e2; font-size:14px; margin:0; }
    .section-title { font-size:18px; font-weight:700; color:var(--ink); margin:0 0 4px; }
    .section-sub { font-size:12px; color:var(--muted); margin:0 0 12px; }
    div[data-testid="stForm"] { border:0 !important; outline:0 !important; background:#fff; padding:16px 20px 15px; border-radius:17px; box-shadow:0 8px 22px #183b490c; }
    div[data-testid="stForm"] label { color:#35515d; font-size:12px; font-weight:600; }
    div[data-testid="stForm"] [data-baseweb="select"] > div, div[data-testid="stForm"] input { border-radius:9px; }
    div[data-testid="stForm"] [data-testid="stNumberInput"] button { color:var(--sea); }
    div[data-testid="stForm"] button[kind="primaryFormSubmit"] { background:var(--sea); border:0; color:white; border-radius:10px; font-weight:700; min-height:43px; }
    div[data-testid="stForm"] button[kind="primaryFormSubmit"]:hover { background:#06686d; border:0; }
    .stCaption { color:#71828a; }
    div[data-testid="stAlert"] { border-radius:12px; }
    div[data-testid="stMetric"] { background:#fff; padding:13px 17px; border:1px solid #e0e6e1; border-radius:13px; }
    div[data-testid="stMetricLabel"] { color:var(--muted); }
    div[data-testid="stMetricValue"] { color:var(--sea); }
    .result-note { color:var(--muted); font-size:12px; margin-top:5px; }
    footer { visibility:hidden; }
    @media(max-width:700px) { .block-container {padding:1rem;} .hero {padding:24px;} .hero h1 {font-size:30px;} .hero:after {font-size:65px; right:16px;} }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_model():
    return joblib.load(Path(__file__).resolve().parent / "model.joblib")


st.markdown(
    """
    <section class="hero">
      <div class="eyebrow">Passenger Survival Lab &nbsp; / &nbsp; An-Najah National University</div>
      <h1>A story of survival, explored with data.</h1>
      <p>Enter a passenger profile to see what the Logistic Regression model predicts.</p>
    </section>
    """,
    unsafe_allow_html=True,
)

st.markdown('<div class="section-title">Passenger profile</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="section-sub">Fill in the details below, then run the model.</div>',
    unsafe_allow_html=True,
)

with st.form("passenger", border=False):
    left, right = st.columns(2, gap="large")
    with left:
        pclass = st.selectbox("Ticket class", [1, 2, 3], index=2, format_func=lambda x: f"Class {x}")
        sex = st.selectbox("Sex", ["female", "male"], format_func=lambda x: x.title())
        age = st.number_input("Age", min_value=0.0, max_value=100.0, value=25.0, step=1.0)
        embarked = st.selectbox(
            "Port of embarkation",
            ["S", "C", "Q"],
            format_func=lambda x: {"S": "Southampton", "C": "Cherbourg", "Q": "Queenstown"}[x],
        )
    with right:
        fare = st.number_input("Ticket fare (£)", min_value=0.0, max_value=1000.0, value=10.0, step=1.0)
        sibsp = st.number_input("Siblings or spouse aboard", min_value=0, max_value=10, value=0, step=1)
        parch = st.number_input("Parents or children aboard", min_value=0, max_value=10, value=0, step=1)
        st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)
        submitted = st.form_submit_button("Estimate survival  →", type="primary", use_container_width=True)

if submitted:
    row = pd.DataFrame(
        [
            {
                "pclass": pclass,
                "sex": sex,
                "age": age,
                "sibsp": sibsp,
                "parch": parch,
                "fare": fare,
                "embarked": embarked,
            }
        ]
    )
    model = load_model()
    prediction = int(model.predict(row)[0])
    probability = float(model.predict_proba(row)[0, 1])
    st.markdown("<br>", unsafe_allow_html=True)
    result_col, probability_col = st.columns([1.25, 1])
    with result_col:
        if prediction:
            st.success("Model prediction: Survived")
        else:
            st.warning("Model prediction: Did not survive")
    with probability_col:
        st.metric("Estimated survival probability", f"{probability:.1%}")
    st.markdown(
        '<div class="result-note">This is a classroom model based on historical passenger data, not a statement about individual outcomes.</div>',
        unsafe_allow_html=True,
    )
else:
    st.caption("Seven passenger details · one saved model · an instant prediction")

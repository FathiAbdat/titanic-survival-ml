from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title='Titanic Survival Prediction', page_icon='🚢')
st.title('Titanic Survival Prediction')
st.write('Enter passenger details to estimate survival using Logistic Regression.')
st.caption('An educational model of historical Titanic data.')
@st.cache_resource
def load_model():
    return joblib.load(Path(__file__).resolve().parent / 'model.joblib')
with st.form('passenger'):
    pclass = st.selectbox('Passenger class', [1,2,3], index=2)
    sex = st.selectbox('Sex', ['female','male'])
    age = st.number_input('Age (years)', 0.0, 100.0, 25.0)
    sibsp = st.number_input('Siblings / spouses aboard', 0, 10, 0)
    parch = st.number_input('Parents / children aboard', 0, 10, 0)
    fare = st.number_input('Fare (historical pounds)', 0.0, 1000.0, 10.0)
    embarked = st.selectbox('Embarkation port', ['S','C','Q'], format_func=lambda x: {'S':'Southampton','C':'Cherbourg','Q':'Queenstown'}[x])
    submitted = st.form_submit_button('Predict', type='primary')
if submitted:
    row = pd.DataFrame([dict(pclass=pclass, sex=sex, age=age, sibsp=sibsp, parch=parch, fare=fare, embarked=embarked)])
    model = load_model()
    prediction = int(model.predict(row)[0])
    probability = float(model.predict_proba(row)[0,1])
    st.success('Predicted class: Survived' if prediction else 'Predicted class: Did not survive')
    st.metric('Estimated survival probability', f'{probability:.1%}')

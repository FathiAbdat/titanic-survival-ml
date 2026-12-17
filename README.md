# Titanic Survival Prediction

## Run on Windows
Open a terminal in this folder:
```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python train.py
streamlit run app.py
```
The saved model is included. Training is only required to reproduce the results.

## Dataset
891 passengers. Target: survived (0 = no, 1 = yes). Seven inputs: class, sex, age, siblings/spouses, parents/children, fare and embarkation port. Source: https://github.com/mwaskom/seaborn-data/blob/master/titanic.csv (Titanic public dataset).

Columns such as alive are excluded because they reveal the target. The split is stratified 70/30 with seed 42. Missing numeric values use training medians; categorical values use training modes. Numeric values are standardized and categorical values one-hot encoded. All transformations are fitted only on training data inside one saved pipeline. The test set is evaluated once; no parameter tuning is performed.

Results are in results/metrics.json. Confusion matrix rows are actual labels and columns are predicted labels, ordered 0 then 1. Precision and recall use survived=1 as the positive class. A probability threshold of 0.5 produces the displayed class. Results describe this historical dataset, not causal effects.

## Discussion (10 minutes)
Problem and goal 1 min; data and preprocessing 2 min; model and evaluation 2 min; code 1 min; live prediction 2 min; questions 2 min. Explain why leakage columns were excluded, why stratification is used, and why preprocessing is fitted only on training data.

Before submitting, add team names to the presentation and capture the running form and a prediction for its screenshot slides.

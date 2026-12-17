# Deliverables checklist

- Model source: `train.py`
- Website source: `app.py`
- Fitted model and preprocessing: `model.joblib`
- Installable dependencies: `requirements.txt`
- PowerPoint: `presentation.pptx`
- Reproducible dataset: `data/titanic.csv`
- Evaluation metrics, charts and summary: `results/`

Run from this directory:

```text
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

Slides 14 and 15 are reserved for screenshots from the live website: the form and a submitted prediction. The Streamlit app was executed through both initial form render and a prediction submission with no app exceptions. Capture the two screenshots on the presentation computer and insert them into those slides before presenting.

# Planned team responsibilities

This is a task allocation, not a claim about completed individual contributions.

## Fathi — approximately 70%
- Dataset selection, source documentation and feature selection.
- Data exploration, missing-value analysis and target distribution.
- Stratified 70/30 split with random_state=42.
- Training-only imputation, encoding and numeric scaling.
- Logistic Regression training and saved preprocessing/model pipeline.
- Accuracy, precision, recall, confusion matrix and results interpretation.
- Explain the ML implementation during the discussion.

Files: train.py, data/, results/, model.joblib, requirements files.
Branch: fathi/ml-pipeline.

## Teammate — approximately 30%
- Streamlit form, input validation and prediction display.
- Load and integrate the saved pipeline with the website.
- Capture the form and prediction screenshots.
- Assemble the PowerPoint and prepare the live demonstration.
- Verify installation and end-to-end website execution.

Suggested branch: teammate/web-presentation.

## Integration contract
Input columns: pclass, sex, age, sibsp, parch, fare, embarked.
Call pipeline.predict(DataFrame) for class and predict_proba for probability.
Load model.joblib without retraining during website startup.

from pathlib import Path
import json
import pandas as pd
import joblib
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix, ConfusionMatrixDisplay

ROOT = Path(__file__).resolve().parent
FEATURES = ['pclass', 'sex', 'age', 'sibsp', 'parch', 'fare', 'embarked']

def main():
    df = pd.read_csv(ROOT / 'data/titanic.csv')
    out = ROOT / 'results'
    out.mkdir(exist_ok=True)
    numeric = ['pclass', 'age', 'sibsp', 'parch', 'fare']
    categorical = ['sex', 'embarked']
    X_train, X_test, y_train, y_test = train_test_split(df[FEATURES], df.survived, test_size=.3, random_state=42, stratify=df.survived)
    preprocessing = ColumnTransformer([
        ('numeric', Pipeline([('impute', SimpleImputer(strategy='median')), ('scale', StandardScaler())]), numeric),
        ('category', Pipeline([('impute', SimpleImputer(strategy='most_frequent')), ('encode', OneHotEncoder(handle_unknown='ignore'))]), categorical)
    ])
    model = Pipeline([('preprocess', preprocessing), ('model', LogisticRegression(max_iter=1000, random_state=42))])
    model.fit(X_train, y_train)
    predicted = model.predict(X_test)
    metrics = dict(accuracy=accuracy_score(y_test, predicted), precision=precision_score(y_test, predicted), recall=recall_score(y_test, predicted), confusion_matrix=confusion_matrix(y_test, predicted).tolist(), train_rows=len(X_train), test_rows=len(X_test))
    (out / 'metrics.json').write_text(json.dumps(metrics, indent=2))
    joblib.dump(model, ROOT / 'model.joblib')
    df[FEATURES + ['survived']].describe(include='all').to_csv(out / 'data_summary.csv')
    df[FEATURES].isna().sum().to_csv(out / 'missing_values.csv')
    df.survived.value_counts().sort_index().plot.bar(color=['#334155','#14b8a6'])
    plt.xticks([0,1], ['Did not survive', 'Survived'], rotation=0)
    plt.ylabel('Passengers'); plt.title('Titanic target distribution'); plt.tight_layout(); plt.savefig(out / 'class_balance.png'); plt.close()
    ConfusionMatrixDisplay.from_predictions(y_test, predicted, display_labels=['Did not survive', 'Survived'], cmap='Blues')
    plt.tight_layout(); plt.savefig(out / 'confusion_matrix.png'); plt.close()
    print(json.dumps(metrics, indent=2))

if __name__ == '__main__':
    main()

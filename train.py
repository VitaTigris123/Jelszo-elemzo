"""Adatbetöltés + mindkét modell tanítása.

Használat:  python train.py data.csv
A data.csv várt oszlopai: password, strength (0=gyenge, 1=közepes, 2=erős)
(pl. a Kaggle "Password Strength Classifier Dataset").
"""
import sys
import joblib
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from pathlib import Path

from features import extract_vector
from markov import CharMarkov

MAX_ROWS = 100_000


def load(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, on_bad_lines="skip")
    df = df[["password", "strength"]].dropna()
    df["password"] = df["password"].astype(str)
    df["strength"] = df["strength"].astype(int)
    if len(df) > MAX_ROWS:
        df = df.sample(MAX_ROWS, random_state=42)
    return df


def main(path: str):
    df = load(path)
    print("Minták:", len(df), "\nOsztályeloszlás:\n", df["strength"].value_counts())

    train, test = train_test_split(
        df, test_size=0.2, stratify=df["strength"], random_state=42
    )

    # 1. modell: csak a tanító részen tanul (adatszivárgás elkerülése)
    markov = CharMarkov(n=3).fit(train["password"])

    def build(frame):
        return [extract_vector(p) + [markov.bits_per_char(p)] for p in frame["password"]]

    X_train, X_test = build(train), build(test)

    # 2. modell: erősségi osztályozó (megkapja az 1. modell kimenetét is)
    clf = HistGradientBoostingClassifier(random_state=42)
    clf.fit(X_train, train["strength"])

    pred = clf.predict(X_test)
    print(classification_report(test["strength"], pred, digits=3))
    print("Confusion matrix:\n", confusion_matrix(test["strength"], pred))

    Path("models").mkdir(exist_ok=True)
    joblib.dump(markov, "models/markov.joblib")
    joblib.dump(clf, "models/clf.joblib")
    print("Modellek mentve a models/ mappába.")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "data.csv")

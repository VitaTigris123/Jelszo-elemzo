"""Adatbetöltés + mindkét modell tanítása, független (zxcvbn) címkékkel.

Használat:  python train.py data.csv

A data.csv-ből csak a jelszavakat használjuk (password oszlop). Az eredeti
"strength" címkék szabályalapúak, ezért a modell tökéletesen megtanulná őket
(100% pontosság és 100% magabiztosság). Helyette a zxcvbn jelszóerősség-becslő
pontszámából (0-4) képzünk három osztályt:

    0 = gyenge, 1 = közepes, 2 = erős

A zxcvbn szótárakat, billentyűzetmintákat, dátumokat és leet-átírást is figyelembe
vesz, ezért a címke nem olvasható le pusztán a 12 jellemzőből.

A címkézés lassú, ezért az eredményt a labels_zxcvbn.csv fájlba mentjük, és a
következő futásnál onnan olvassuk be.
"""
import sys
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from zxcvbn import zxcvbn

from features import extract_vector
from markov import CharMarkov

MAX_ROWS = 100_000
LABEL_CACHE = "labels_zxcvbn.csv"
MAX_LEN = 72  # a zxcvbn hosszú bemeneteken lassú, ez a javasolt felső határ

# zxcvbn pontszám (0-4) -> osztály. Ha az eloszlás nagyon torz, itt lehet állítani.
SCORE_TO_CLASS = {0: 0, 1: 0, 2: 1, 3: 2, 4: 2}


def label_one(pw: str) -> int:
    score = zxcvbn(pw[:MAX_LEN])["score"]
    return SCORE_TO_CLASS[score]


def load_passwords(path: str) -> pd.Series:
    df = pd.read_csv(path, on_bad_lines="skip")
    pw = df["password"].dropna().astype(str)
    pw = pw[pw.str.len() > 0].drop_duplicates()
    if len(pw) > MAX_ROWS:
        pw = pw.sample(MAX_ROWS, random_state=42)
    return pw.reset_index(drop=True)


def label_passwords(passwords: pd.Series) -> pd.DataFrame:
    cache = Path(LABEL_CACHE)
    if cache.exists():
        cached = pd.read_csv(cache, keep_default_na=False)
        cached["password"] = cached["password"].astype(str)
        if set(passwords) <= set(cached["password"]):
            print(f"Címkék betöltve a gyorsítótárból: {LABEL_CACHE}")
            return cached[cached["password"].isin(set(passwords))].reset_index(drop=True)

    print(f"zxcvbn címkézés ({len(passwords)} jelszó), ez több percig is tarthat...")
    labels = []
    for i, pw in enumerate(passwords, 1):
        labels.append(label_one(pw))
        if i % 10_000 == 0:
            print(f"  {i}/{len(passwords)}")
    out = pd.DataFrame({"password": passwords, "strength": labels})
    out.to_csv(cache, index=False)
    return out


def main(path: str):
    df = label_passwords(load_passwords(path))
    print("Minták:", len(df), "\nOsztályeloszlás (0=gyenge, 1=közepes, 2=erős):\n",
          df["strength"].value_counts().sort_index())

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

    conf = clf.predict_proba(X_test).max(axis=1)
    print(f"Átlagos megbízhatóság a teszthalmazon: {conf.mean():.1%}")
    print(f"A minták {(conf >= 0.999).mean():.1%}-án volt a megbízhatóság legalább 99,9%.")

    Path("models").mkdir(exist_ok=True)
    joblib.dump(markov, "models/markov.joblib")
    joblib.dump(clf, "models/clf.joblib")
    print("Modellek mentve a models/ mappába.")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "data.csv")
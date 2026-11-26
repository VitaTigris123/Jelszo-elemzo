"""A teljes feldolgozási lánc: Markov -> osztályozó -> (szabályok) -> LLM."""
import joblib

from features import extract_vector, weaknesses, entropy
from llm import explain

_markov = None
_clf = None


def _load():
    global _markov, _clf
    if _markov is None:
        _markov = joblib.load("models/markov.joblib")
        _clf = joblib.load("models/clf.joblib")


def analyze(pw: str) -> dict:
    _load()
    bits = _markov.bits_per_char(pw)                      # 1. modell
    x = [extract_vector(pw) + [bits]]
    proba = _clf.predict_proba(x)[0]                       # 2. modell
    strength = int(_clf.classes_[proba.argmax()])
    report = {
        "length": len(pw),
        "entropy": entropy(pw),
        "bits": bits,
        "strength": strength,
        "confidence": float(proba.max()),
        "proba": dict(zip(map(int, _clf.classes_), map(float, proba))),
        "weaknesses": weaknesses(pw),
    }
    report["text"] = explain(report)                       # 3. modell
    return report

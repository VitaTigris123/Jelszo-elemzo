"""A teljes feldolgozási lánc: Markov -> osztályozó -> (szabályok) -> LLM."""
import joblib

from features import extract_vector, weaknesses, entropy
from llm import explain
from override import severe_weakness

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
    confidence = float(proba.max())
    weak = weaknesses(pw)

    # Szabályalapú védőháló: az egyértelműen gyenge jelszót a modell sem minősítheti erősebbnek
    override = None
    reason = severe_weakness(pw)
    if reason and strength > 0:
        override = reason
        weak = [f"kritikus: {reason}"] + weak
        strength = 0

    # 12 karakternél rövidebb jelszónál a százalékos érték ne érhesse el a 100%-ot
    if len(pw) < 12:
        confidence = min(confidence, 0.94)

    report = {
        "length": len(pw),
        "entropy": entropy(pw),
        "bits": bits,
        "strength": strength,
        "confidence": confidence,
        "proba": dict(zip(map(int, _clf.classes_), map(float, proba))),
        "weaknesses": weak,
        "override": override,
    }
    report["text"] = explain(report)                       # 3. modell
    return report
"""Tesztek a Markov-modellre, az LLM-promptra és a teljes láncra.

Az LLM-et (Ollama) nem hívjuk meg, így a tesztek bárhol lefutnak.
A pipeline-teszthez kis, mesterséges adatkészleten tanítunk modelleket.
Futtatás:  pytest
"""
import random
import string

import pytest
from sklearn.ensemble import HistGradientBoostingClassifier

import llm
import pipeline
from features import extract_vector
from markov import CharMarkov


# ---------- segédek ----------

def _mintaadat():
    """Gyenge / közepes / erős jelszavak mesterségesen (fix seed)."""
    rnd = random.Random(42)
    gyenge = ["123456", "password", "qwerty", "abc123", "111111", "iloveyou",
              "admin", "letmein", "12345678", "dragon", "alma", "szia123"] * 5
    kozepes = []
    for _ in range(40):
        szo = rnd.choice(["Summer", "Football", "Kutya", "Macska", "Budapest"])
        kozepes.append(f"{szo}{rnd.randint(10, 99)}")
    eros = []
    for _ in range(40):
        eros.append("".join(rnd.choice(string.ascii_letters + string.digits + "!@#$%&*")
                            for _ in range(rnd.randint(12, 16))))
    pw = gyenge + kozepes + eros
    y = [0] * len(gyenge) + [1] * len(kozepes) + [2] * len(eros)
    return pw, y


@pytest.fixture(scope="module")
def tanitott_lanc():
    pw, y = _mintaadat()
    markov = CharMarkov(n=3).fit(pw)
    X = [extract_vector(p) + [markov.bits_per_char(p)] for p in pw]
    clf = HistGradientBoostingClassifier(random_state=42).fit(X, y)
    return markov, clf


@pytest.fixture
def lanc(tanitott_lanc, monkeypatch):
    """A pipeline modul globális modelljeit a tesztmodellekre cseréli, LLM nélkül."""
    markov, clf = tanitott_lanc
    monkeypatch.setattr(pipeline, "_markov", markov)
    monkeypatch.setattr(pipeline, "_clf", clf)
    monkeypatch.setattr(pipeline, "explain", lambda report: "TESZT-ERTEKELES")
    return pipeline


# ---------- Markov-modell ----------

def test_markov_gyakori_jelszo_jobban_josolhato():
    m = CharMarkov(n=3).fit(["password", "password1", "passw0rd", "pass123"] * 20)
    assert m.bits_per_char("password") < m.bits_per_char("x7#Qv!9Lz")


def test_markov_pozitiv_es_veges_erteket_ad():
    m = CharMarkov(n=3).fit(["alma", "korte"])
    for pw in ["alma", "ismeretlen!!", "", "ö"]:
        b = m.bits_per_char(pw)
        assert 0 < b < 50


# ---------- LLM prompt és tartalék szöveg ----------

JELENTES = {
    "length": 9,
    "strength": 0,
    "confidence": 0.93,
    "bits": 1.6,
    "weaknesses": ["évszámot tartalmaz", "gyakori szót tartalmaz"],
}


def test_prompt_tartalmazza_az_elemzest():
    p = llm.build_prompt(JELENTES)
    assert "gyenge" in p
    assert "évszámot tartalmaz" in p
    assert "9 karakter" in p


def test_prompt_nem_tartalmazza_a_jelszot(lanc, monkeypatch):
    """Adatvédelem: a jelszó nem kerülhet az LLM-nek küldött promptba."""
    pw = "ZoldAlma2024!"
    promptok = []
    monkeypatch.setattr(pipeline, "explain",
                        lambda report: promptok.append(llm.build_prompt(report)) or "ok")
    pipeline.analyze(pw)
    assert promptok and pw not in promptok[0]


def test_llm_tartalek_szoveg_ha_nem_elerheto(monkeypatch):
    def hiba(*a, **k):
        raise ConnectionError("nem fut az Ollama")
    monkeypatch.setattr(llm.requests, "post", hiba)
    szoveg = llm.explain(JELENTES)
    assert "nem érhető el" in szoveg
    assert "gyenge" in szoveg


# ---------- teljes lánc ----------

def test_analyze_jelentes_szerkezete(lanc):
    r = lanc.analyze("Nyar2024!")
    for kulcs in ["length", "entropy", "bits", "strength", "confidence",
                  "proba", "weaknesses", "text"]:
        assert kulcs in r
    assert r["length"] == 9
    assert r["strength"] in (0, 1, 2)
    assert 0.0 <= r["confidence"] <= 1.0
    assert abs(sum(r["proba"].values()) - 1.0) < 1e-6
    assert r["text"] == "TESZT-ERTEKELES"


def test_analyze_gyenge_es_eros_kulonbseg(lanc):
    gyenge = lanc.analyze("123456")
    eros = lanc.analyze("k7#Pq9!zLm2@Xv")
    assert gyenge["strength"] < eros["strength"]


def test_analyze_kulonleges_bemenetek_nem_omlanak_ossze(lanc):
    for pw in ["a", "ő" * 30, " ", "💥💥💥💥", "a" * 200]:
        r = lanc.analyze(pw)
        assert r["strength"] in (0, 1, 2)
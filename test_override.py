"""Tesztek a szabályalapú védőhálóhoz (override.py).  Futtatás:  pytest

A tesztek az osztályozót szándékosan hibásra cserélik (mindenre "erős"-t mond),
így pontosan az "aaaaaaaaaaaaaaa" -> "erős (80%)" hibát reprodukálják.
"""
import numpy as np
import pytest

import llm
import pipeline
from override import severe_weakness


class _MindenreEros:
    classes_ = np.array([0, 1, 2])

    def predict_proba(self, x):
        return np.array([[0.05, 0.15, 0.80]] * len(x))


class _Markov:
    def bits_per_char(self, pw):
        return 3.1


@pytest.fixture
def hibas_modell(monkeypatch):
    monkeypatch.setattr(pipeline, "_markov", _Markov())
    monkeypatch.setattr(pipeline, "_clf", _MindenreEros())
    monkeypatch.setattr(pipeline, "explain", lambda report: "TESZT")


# ---------- severe_weakness ----------

@pytest.mark.parametrize("pw", [
    "aaaaaaaaaaaaaaa", "1111111111", "abababababab",   # ismétlődés
    "qwertyuiop", "abcdefgh", "12345678", "87654321",  # sorozat
    "password", "Password123", "P@ssw0rd!", "alma1234", "admin2024",  # gyakori szó
])
def test_nyilvanvalo_gyenge_jelszavak(pw):
    assert severe_weakness(pw) is not None


@pytest.mark.parametrize("pw", [
    "x7#Qv!9LzP2m", "k7#Pq9!zLm2@Xv", "Nyar2024!Zorba", "tel839204718264",
    "correcthorsebatterystaple", "",
])
def test_eros_vagy_normalis_jelszavakat_nem_jelol(pw):
    assert severe_weakness(pw) is None


# ---------- a lánc ----------

def test_ismetlodo_jelszo_nem_lehet_eros(hibas_modell):
    r = pipeline.analyze("aaaaaaaaaaaaaaa")
    assert r["strength"] == 0
    assert r["override"]
    assert r["weaknesses"][0].startswith("kritikus:")


def test_eros_jelszot_nem_bir_felul(hibas_modell):
    r = pipeline.analyze("k7#Pq9!zLm2@Xv")
    assert r["strength"] == 2
    assert r["override"] is None


def test_prompt_jelzi_a_felulbiralast_es_nem_tartalmazza_a_jelszot(hibas_modell, monkeypatch):
    promptok = []
    monkeypatch.setattr(pipeline, "explain",
                        lambda report: promptok.append(llm.build_prompt(report)) or "ok")
    pw = "aaaaaaaaaaaaaaa"
    pipeline.analyze(pw)
    assert "szabályalapú ellenőrzés" in promptok[0]
    assert pw not in promptok[0]
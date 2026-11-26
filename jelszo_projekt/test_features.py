"""Egységtesztek a features.py-hoz.  Futtatás:  pytest"""
import math

from features import (
    FEATURE_NAMES,
    charset_size,
    entropy,
    extract,
    extract_vector,
    has_sequence,
    unleet,
    weaknesses,
)


# ---------- entropy, charset ----------

def test_entropy_ures_jelszo():
    assert entropy("") == 0.0


def test_entropy_egyforma_karakterek():
    assert entropy("aaaa") == 0.0


def test_entropy_ketfele_karakter_egyenlo_aranyban():
    assert math.isclose(entropy("abab"), 1.0)


def test_charset_size():
    assert charset_size("abc") == 26
    assert charset_size("abcABC") == 52
    assert charset_size("abc123") == 36
    assert charset_size("Abc1!") == 26 + 26 + 10 + 32
    assert charset_size("") == 0


# ---------- minták ----------

def test_has_sequence_szamsor():
    assert has_sequence("xx1234yy")


def test_has_sequence_billentyuzet():
    assert has_sequence("qwerty")
    assert has_sequence("QWERTZ")  # kis/nagybetűre érzéketlen


def test_has_sequence_visszafele():
    assert has_sequence("4321")


def test_has_sequence_nincs():
    assert not has_sequence("k7#Pq")


def test_unleet():
    assert unleet("P@$$w0rd") == "password"
    assert unleet("4dm1n") == "admin"


# ---------- jellemzővektor ----------

def test_extract_kulcsok_es_vektor_hossza():
    assert len(extract_vector("Teszt123!")) == len(FEATURE_NAMES) == 12


def test_extract_szamlalok():
    f = extract("Ab1!")
    assert f["length"] == 4
    assert f["n_lower"] == 1
    assert f["n_upper"] == 1
    assert f["n_digit"] == 1
    assert f["n_special"] == 1
    assert f["unique_ratio"] == 1.0


def test_extract_ures_jelszo_nem_omlik_ossze():
    f = extract("")
    assert f["length"] == 0
    assert f["unique_ratio"] == 0.0
    assert f["log2_space"] == 0.0


def test_extract_leet_gyakori_szo():
    assert extract("P@ssw0rd")["has_common_word"] == 1
    assert extract("k7#Pq9!zLm2")["has_common_word"] == 0


def test_extract_evszam_es_ismetles():
    assert extract("abc2024")["has_year"] == 1
    assert extract("abcddd")["has_repeat"] == 1
    assert extract("abcdef")["has_repeat"] == 0


# ---------- weaknesses ----------

def _van(pw, szoresz):
    return any(szoresz in w for w in weaknesses(pw))


def test_weaknesses_rovid():
    assert _van("abc", "rövid")


def test_weaknesses_csak_szam_es_csak_betu():
    assert _van("48271950", "csak számokból")
    assert _van("kutyamacska", "csak betűkből")


def test_weaknesses_evszam():
    assert _van("Nyar2024!", "évszám")


def test_weaknesses_sorozat_es_ismetlodes():
    assert _van("zz1234zz", "sorozat")
    assert _van("hhhhXq7!", "ismétlődő")


def test_weaknesses_leet():
    assert _van("P@ssw0rd!!XY", "leet")


def test_weaknesses_vegere_illesztett_jel():
    assert _van("Kedvenc!", "végére")


def test_weaknesses_eros_jelszo_nincs_gyengeseg():
    assert weaknesses("x7#Qv!9LzP2m") == []
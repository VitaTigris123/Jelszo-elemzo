"""Jellemzőkinyerés és szabályalapú gyenge elem felismerés."""
import math
import re
from collections import Counter

LEET = {"@": "a", "4": "a", "3": "e", "1": "i", "0": "o", "$": "s", "5": "s", "7": "t"}
SEQ_ROWS = [
    "qwertyuiop", "qwertzuiop", "asdfghjkl", "zxcvbnm", "yxcvbnm",
    "1234567890", "abcdefghijklmnopqrstuvwxyz",
]
COMMON_WORDS = [
    "password", "jelszo", "admin", "qwerty", "alma", "szia", "szeretlek",
    "budapest", "foci", "login", "welcome", "letmein", "football", "dragon",
    "nyar", "tel", "tavasz", "osz", "macska", "kutya",
]


def entropy(pw: str) -> float:
    if not pw:
        return 0.0
    c = Counter(pw)
    n = len(pw)
    return max(0.0, -sum(v / n * math.log2(v / n) for v in c.values()))


def charset_size(pw: str) -> int:
    size = 0
    if re.search(r"[a-z]", pw): size += 26
    if re.search(r"[A-Z]", pw): size += 26
    if re.search(r"\d", pw): size += 10
    if re.search(r"[^A-Za-z0-9]", pw): size += 32
    return size


def has_sequence(pw: str, min_len: int = 4) -> bool:
    low = pw.lower()
    for row in SEQ_ROWS:
        for seq in (row, row[::-1]):
            for i in range(len(seq) - min_len + 1):
                if seq[i:i + min_len] in low:
                    return True
    return False


def unleet(pw: str) -> str:
    return "".join(LEET.get(ch, ch) for ch in pw.lower())


def extract(pw: str) -> dict:
    """Numerikus jellemzők az osztályozónak."""
    n = len(pw)
    return {
        "length": n,
        "n_lower": sum(c.islower() for c in pw),
        "n_upper": sum(c.isupper() for c in pw),
        "n_digit": sum(c.isdigit() for c in pw),
        "n_special": sum(not c.isalnum() for c in pw),
        "unique_ratio": len(set(pw)) / n if n else 0.0,
        "entropy": entropy(pw),
        "log2_space": n * math.log2(charset_size(pw)) if charset_size(pw) else 0.0,
        "has_sequence": int(has_sequence(pw)),
        "has_repeat": int(bool(re.search(r"(.)\1{2,}", pw))),
        "has_year": int(bool(re.search(r"(19|20)\d{2}", pw))),
        "has_common_word": int(any(w in unleet(pw) for w in COMMON_WORDS)),
    }


FEATURE_NAMES = list(extract("a").keys())


def extract_vector(pw: str) -> list:
    f = extract(pw)
    return [f[k] for k in FEATURE_NAMES]


def weaknesses(pw: str) -> list:
    """Felismert gyenge elemek (az LLM ezeket kapja meg, nem a jelszót)."""
    out = []
    if len(pw) < 8:
        out.append("rövid (8 karakternél kevesebb)")
    elif len(pw) < 12:
        out.append("közepes hosszúságú (12 karakternél rövidebb)")
    if pw.isalpha():
        out.append("csak betűkből áll")
    if pw.isdigit():
        out.append("csak számokból áll")
    if not re.search(r"[^A-Za-z0-9]", pw):
        out.append("nem tartalmaz speciális karaktert")
    if re.search(r"[a-z]", pw) and not re.search(r"[A-Z]", pw):
        out.append("nem tartalmaz nagybetűt")
    if re.search(r"(19|20)\d{2}", pw):
        out.append("évszámot tartalmaz")
    if has_sequence(pw):
        out.append("billentyűzet- vagy ábécé-/számsorozatot tartalmaz")
    if re.search(r"(.)\1{2,}", pw):
        out.append("ismétlődő karakterek (3 vagy több egymás után)")
    plain = pw.lower()
    leet = unleet(pw)
    for w in COMMON_WORDS:
        if w in plain:
            out.append("gyakori szót tartalmaz")
            break
        if w in leet:
            out.append("gyakori szó egyszerű karaktercserével (leet)")
            break
    if re.search(r"[A-Za-z]+[0-9!@#$%^&*]{1,3}$", pw):
        out.append("a végére illesztett szám/jel (kiszámítható minta)")
    return out

"""Jellemzőkinyerés és szabályalapú gyenge elem felismerés."""
import math
import re
import unicodedata
from collections import Counter

LEET = {
    "@": "a", "4": "a",
    "8": "b",
    "(": "c",
    "3": "e",
    "6": "g", "9": "g",
    "1": "i", "!": "i", "|": "i",
    "0": "o",
    "$": "s", "5": "s",
    "7": "t", "+": "t",
    "2": "z",
}

SEQ_ROWS = [
    "qwertyuiop",
    "qwertzuiop",
    "asdfghjkl",
    "zxcvbnm",
    "yxcvbnm",
    "01234567890",
    "abcdefghijklmnopqrstuvwxyz",
]

COMMON_WORDS = [
    "password", "jelszo", "admin", "qwerty", "qwertz", "alma", "szia",
    "szeretlek", "budapest", "foci", "login", "welcome", "letmein",
    "football", "dragon", "nyar", "tel", "tavasz", "osz", "macska",
    "kutya", "mester", "titok", "felhasznalo", "belépés", "belepes",
]


def strip_accents(text: str) -> str:
    """Ékezetek eltávolítása (pl. jelszó -> jelszo)."""
    nfd = unicodedata.normalize("NFD", text)
    return "".join(ch for ch in nfd if unicodedata.category(ch) != "Mn")


def collapse_repeats(text: str) -> str:
    """Egymás utáni azonos karakterek összevonása (pl. paaaasss -> pas)."""
    return re.sub(r"(.)\1+", r"\1", text, flags=re.IGNORECASE)


def unleet(pw: str) -> str:
    """Leet-karakterek és ékezetek visszaalakítása alapbetűkre."""
    base = strip_accents(pw.lower())
    return "".join(LEET.get(ch, ch) for ch in base)


def entropy(pw: str) -> float:
    if not pw:
        return 0.0
    c = Counter(pw)
    n = len(pw)
    ent = -sum(v / n * math.log2(v / n) for v in c.values())
    return 0.0 if ent <= 0 else ent


def charset_size(pw: str) -> int:
    size = 0
    if re.search(r"[a-z]", pw):
        size += 26
    if re.search(r"[A-Z]", pw):
        size += 26
    if re.search(r"\d", pw):
        size += 10
    if re.search(r"[^A-Za-z0-9]", pw):
        size += 32
    return size


def has_char_repeat(pw: str, min_len: int = 3) -> bool:
    """3 vagy több egymás utáni azonos karakter (kis-/nagybetű függetlenül)."""
    return bool(re.search(rf"(.)\1{{{min_len - 1},}}", pw, re.IGNORECASE))


def has_block_repeat(pw: str, min_block: int = 2) -> bool:
    """Ismétlődő karaktersorozat (pl. abab, 123123, alma1alma1)."""
    return bool(re.search(rf"(.{{{min_block},}})\1+", pw, re.IGNORECASE))


def effective_length(pw: str) -> int:
    """Ismétlődések kiszűrésével számolt valódi, effektív jelszóhossz."""
    if not pw:
        return 0
    # 1. Egymás melletti duplikátumok összevonása (aaaa -> a)
    reduced = re.sub(r"(.)\1+", r"\1", pw, flags=re.IGNORECASE)
    # 2. Ismétlődő blokkok összevonása (abcabc -> abc)
    reduced = re.sub(r"(.{2,})\1+", r"\1", reduced, flags=re.IGNORECASE)
    return len(reduced)


def has_sequence(pw: str, min_len: int = 4) -> bool:
    """Billentyűzet-, ábécé- vagy számsorozat keresése (normál és leet alakban is)."""
    candidates = {strip_accents(pw.lower()), unleet(pw)}
    for cand in candidates:
        for row in SEQ_ROWS:
            for seq in (row, row[::-1]):
                for i in range(len(seq) - min_len + 1):
                    if seq[i:i + min_len] in cand:
                        return True
    return False


def has_short_digit_seq(pw: str) -> bool:
    """Rövid, 3 jegyű számsorozatok (pl. 123, 321, 789) felismerése."""
    digits_row = "01234567890"
    for seq in (digits_row, digits_row[::-1]):
        for i in range(len(seq) - 2):
            if seq[i:i + 3] in pw:
                return True
    return False


def has_common_word(pw: str) -> tuple[bool, str]:
    """Szótári szó, leet-variáns vagy fordított szó keresése."""
    plain = strip_accents(pw.lower())
    leet = unleet(pw)
    leet_collapsed = collapse_repeats(leet)
    reversed_plain = plain[::-1]

    for w in COMMON_WORDS:
        w_norm = strip_accents(w.lower())
        w_collapsed = collapse_repeats(w_norm)
        if w_norm in plain:
            return True, "gyakori szót tartalmaz"
        if w_norm in leet or w_collapsed in leet_collapsed:
            return True, "gyakori szó egyszerű karaktercserével vagy ismétléssel (leet)"
        if len(w_norm) >= 4 and (w_norm in reversed_plain or w_norm in leet[::-1]):
            return True, "visszafelé írt gyakori szót tartalmaz"
    return False, ""


def extract(pw: str) -> dict:
    """Numerikus jellemzők az osztályozónak."""
    n = len(pw)
    eff_n = effective_length(pw)
    c_size = charset_size(pw)
    common_found, _ = has_common_word(pw)

    return {
        "length": n,
        "effective_length": eff_n,
        "n_lower": sum(c.islower() for c in pw),
        "n_upper": sum(c.isupper() for c in pw),
        "n_digit": sum(c.isdigit() for c in pw),
        "n_special": sum(not c.isalnum() for c in pw),
        "unique_ratio": len(set(pw.lower())) / n if n else 0.0,
        "entropy": entropy(pw),
        "log2_space": eff_n * math.log2(c_size) if c_size else 0.0,
        "has_sequence": int(has_sequence(pw)),
        "has_repeat": int(has_char_repeat(pw)),
        "has_block_repeat": int(has_block_repeat(pw)),
        "has_year": int(bool(re.search(r"(19|20)\d{2}", pw))),
        "has_common_word": int(common_found),
    }


FEATURE_NAMES = list(extract("a").keys())


def extract_vector(pw: str) -> list:
    f = extract(pw)
    return [f[k] for k in FEATURE_NAMES]


def weaknesses(pw: str) -> list:
    """Felismert gyenge elemek (az LLM ezeket kapja meg, nem a jelszót)."""
    out = []
    eff_n = effective_length(pw)

    if len(pw) < 8:
        out.append("rövid (8 karakternél kevesebb)")
    elif len(pw) < 12:
        out.append("közepes hosszúságú (12 karakternél rövidebb)")
    elif eff_n < 8:
        out.append("a tényleges egyedi tartalom rövid az ismétlődések miatt")

    if pw.isalpha():
        out.append("csak betűkből áll")
    elif pw.isdigit():
        out.append("csak számokból áll")
    else:
        if not re.search(r"[^A-Za-z0-9]", pw):
            out.append("nem tartalmaz speciális karaktert")
        if not re.search(r"[A-Z]", pw):
            out.append("nem tartalmaz nagybetűt")
        if not re.search(r"[a-z]", pw):
            out.append("nem tartalmaz kisbetűt")
        if not re.search(r"\d", pw):
            out.append("nem tartalmaz számot")

    if re.search(r"(19|20)\d{2}", pw):
        out.append("évszámot tartalmaz")

    if has_sequence(pw):
        out.append("billentyűzet- vagy ábécé-/számsorozatot tartalmaz")
    elif has_short_digit_seq(pw):
        out.append("rövid számsorozatot tartalmaz (pl. 123, 321)")

    if has_char_repeat(pw):
        out.append("ismétlődő karakterek egymás után (3 vagy több azonos)")
    if has_block_repeat(pw):
        out.append("ismétlődő karaktersorozat/minta (pl. abab, 123123)")
    if len(pw) >= 6 and (len(set(pw.lower())) / len(pw)) < 0.5:
        out.append("túl kevés különböző karakter (alacsony változatosság)")

    common_found, common_msg = has_common_word(pw)
    if common_found:
        out.append(common_msg)

    if re.search(r"^[A-ZÁÉÍÓÖŐÚÜŰ][a-záéíóöőúüű]+[\d!@#$%^&*._-]{1,5}$", pw):
        out.append("kiszámítható felépítés (nagy kezdőbetű, majd számok/jelek a végén)")

    return out
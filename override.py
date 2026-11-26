"""Szabályalapú védőháló: nyilvánvalóan gyenge jelszavak felismerése.

Az osztályozó a tanítóadatból tanul, ezért a ritka mintákon (pl. "aaaaaaaaaaaaaaa")
tévedhet. Ezekben az egyértelmű esetekben a szabály felülbírálja a modellt.
"""
import re

from features import COMMON_WORDS, SEQ_ROWS, unleet


def severe_weakness(pw: str):
    """Visszaadja a kritikus gyengeség leírását, vagy None-t, ha nincs ilyen."""
    if len(pw) < 4:
        return "rendkívül rövid" if pw else None

    if len(set(pw)) / len(pw) <= 0.3:
        return "szinte csak ugyanazokat a karaktereket ismétli"

    low = pw.lower()
    for row in SEQ_ROWS:
        if low in row or low in row[::-1]:
            return "egyetlen billentyűzet- vagy ábécé-/számsorozat"

    # gyakori szó, legfeljebb néhány számmal/jellel kiegészítve (leet-átírással is)
    for variant in (low, unleet(pw)):
        letters = re.sub(r"[^a-z]", "", variant)
        for word in COMMON_WORDS:
            if letters == word and len(pw) <= len(word) + 5:
                return "gyakori szó, legfeljebb néhány számmal vagy jellel kiegészítve"
    return None
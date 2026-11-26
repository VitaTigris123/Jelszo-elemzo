"""3. modell: helyben futó nyelvi modell (Ollama) magyar nyelvű értékeléshez.

A jelszó SOSEM kerül a promptba, csak az elemzés eredménye.
Telepítés: https://ollama.com  ->  ollama pull qwen2.5:3b
"""
import requests

OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL = "qwen2.5:3b"
LABELS = {0: "gyenge", 1: "közepes", 2: "erős"}


def build_prompt(report: dict) -> str:
    gyenge = "\n".join(f"- {w}" for w in report["weaknesses"]) or "- nem találtunk kiugró gyengeséget"
    if report.get("override"):
        erosseg = f"gyenge (a szabályalapú ellenőrzés döntött, mert a jelszó {report['override']})"
    else:
        erosseg = f"{LABELS[report['strength']]} ({report['confidence']:.0%} biztonsággal)"
    return f"""Te egy jelszóbiztonsági tanácsadó vagy. Írj röviden, magyarul, közérthetően értékelést.
Csak az alábbi elemzési adatokra támaszkodj, ne találj ki új gyengeséget, és ne kérd el a jelszót.

Hossz: {report['length']} karakter
Erősség: {erosseg}
Kitalálhatóság: {report['bits']:.2f} bit/karakter (kisebb = könnyebben kitalálható)
Felismert gyenge elemek:
{gyenge}

Feladat: 1-2 mondatos összegzés, majd legfeljebb 3 konkrét javítási tipp."""


def explain(report: dict) -> str:
    try:
        r = requests.post(
            OLLAMA_URL,
            json={"model": MODEL, "prompt": build_prompt(report), "stream": False},
            timeout=120,
        )
        r.raise_for_status()
        return r.json()["response"].strip()
    except Exception as e:  # Ollama nem fut / nincs letöltve a modell
        return (
            f"(Az LLM nem érhető el: {e})\n"
            f"Értékelés: {LABELS[report['strength']]} jelszó. "
            f"Gyengeségek: {', '.join(report['weaknesses']) or 'nincs'}."
        )
"""Streamlit felület.  Indítás:  streamlit run app.py"""
"""tesztelek"""
import streamlit as st

from pipeline import analyze
from llm import LABELS

st.set_page_config(page_title="Jelszóerősség-vizsgáló", page_icon="🔐")
st.title("🔐 Jelszóerősség-vizsgáló")
st.caption("Valódi, használatban lévő jelszavadat ne írd be! A feldolgozás helyben fut.")

pw = st.text_input("Jelszó", type="password")

if pw:
    with st.spinner("Elemzés..."):
        r = analyze(pw)

    color = {0: "red", 1: "orange", 2: "green"}[r["strength"]]
    if r.get("override"):
        st.markdown(f"### Erősség: :{color}[{LABELS[r['strength']]}] (szabály alapján)")
        st.warning(f"A szabályalapú ellenőrzés felülbírálta a modellt: a jelszó {r['override']}.")
    else:
        st.markdown(f"### Erősség: :{color}[{LABELS[r['strength']]}] ({r['confidence']:.0%})")

    c1, c2, c3 = st.columns(3)
    c1.metric("Hossz", r["length"])
    c2.metric("Entrópia", f"{r['entropy']:.2f}")
    c3.metric("Bit/karakter (Markov)", f"{r['bits']:.2f}")

    if not r.get("override"):
        st.progress(r["proba"].get(2, 0.0), text="Az 'erős' osztály valószínűsége")

    st.subheader("Felismert gyenge elemek")
    if r["weaknesses"]:
        for w in r["weaknesses"]:
            st.write(f"- {w}")
    else:
        st.write("Nem találtunk kiugró gyengeséget.")

    st.subheader("Szöveges értékelés (LLM)")
    st.write(r["text"])
import joblib
import pandas as pd
import streamlit as st


def nettoyer_html(textes):
    """Même fonction que dans le notebook (le Pipeline sauvegardé y fait référence)."""
    s = pd.Series(textes)
    s = s.str.replace(r"<[^>]+>", " ", regex=True)
    s = s.str.replace(r"\s+", " ", regex=True).str.strip()
    return s


@st.cache_resource
def charger():
    return joblib.load("model.joblib")


modele = charger()

st.title("Cette critique de film est-elle positive ?")
st.caption("Modèle appris sur 50 000 critiques IMDb en anglais.")

texte = st.text_area("Collez une critique de film en anglais", height=200)

if st.button("Analyser"):
    lettres = [c for c in texte if c.isalpha()]
    non_latin = [c for c in lettres if ord(c) > 591]
    if len(texte.split()) < 5:
        st.warning("Texte trop court : écrivez au moins 5 mots.")
    elif len(lettres) < 20 or len(non_latin) > 0.2 * len(lettres):
        st.warning("Le modèle ne comprend que des critiques écrites en anglais.")
    else:
        p = float(modele.predict_proba([texte])[0, 1])
        st.metric("Probabilité que la critique soit positive", f"{p:.0%}")
        if p >= 0.5:
            st.success("Critique plutôt positive")
        else:
            st.error("Critique plutôt négative")

st.info("Limites : anglais seulement ; l'ironie et les critiques nuancées sont "
        "souvent mal classées (environ 1 erreur sur 10 sur les données de test).")

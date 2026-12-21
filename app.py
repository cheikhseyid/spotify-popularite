# -*- coding: utf-8 -*-
"""Application web : prédire la popularité d'une chanson Spotify (projet MLF110).
Lancement : streamlit run app.py"""
import json
import os
import random

import joblib
import pandas as pd
import streamlit as st

DOSSIER = os.path.dirname(os.path.abspath(__file__))
MESSAGE_HONNETE = ("Le modèle se trompe en moyenne de 12 points (R² = 0,32). "
                   "Le genre compte le plus ; les caractéristiques audio comptent peu.")
NOTES = ["Do", "Do♯", "Ré", "Ré♯", "Mi", "Fa", "Fa♯", "Sol", "Sol♯", "La", "La♯", "Si"]

st.set_page_config(page_title="Popularité d'une chanson", page_icon="🎵", layout="centered")


# ---------- Chargement (une seule fois) ----------
@st.cache_resource
def charger_modele():
    return joblib.load(os.path.join(DOSSIER, "modele_popularite.joblib"))


@st.cache_data
def charger_json(nom):
    with open(os.path.join(DOSSIER, nom), encoding="utf-8") as f:
        return json.load(f)


try:
    modele = charger_modele()
    GENRES = charger_json("genres.json")
    LIMITES = charger_json("limites.json")
    EXEMPLES = charger_json("exemples.json")
except Exception as erreur:
    st.error(f"Impossible de charger le modèle ou ses fichiers : {erreur}")
    st.stop()

COLONNES = LIMITES["colonnes"]
CATEGORIES = LIMITES["categories"]

# Curseurs : (nom de la colonne, texte affiché, pas, aide en une phrase)
CURSEURS = [
    ("danceability", "Danse (danceability)", 0.001, "À quel point on peut danser dessus : 0 = pas du tout, 1 = très dansant."),
    ("energy", "Énergie (energy)", 0.001, "Intensité de la chanson : 0 = calme, 1 = rapide et forte."),
    ("loudness", "Volume moyen en dB (loudness)", 0.001, "Volume moyen de la chanson, en décibels (souvent entre −20 et 0)."),
    ("speechiness", "Parole (speechiness)", 0.001, "Part de parole : proche de 1 = surtout parlé (podcast, livre audio)."),
    ("acousticness", "Acoustique (acousticness)", 0.001, "Probabilité que la chanson soit acoustique (sans instruments électriques)."),
    ("instrumentalness", "Instrumental (instrumentalness)", 0.001, "Probabilité qu'il n'y ait pas de voix : proche de 1 = instrumental."),
    ("liveness", "Public (liveness)", 0.001, "Probabilité que la chanson soit enregistrée en concert, avec un public."),
    ("valence", "Humeur (valence)", 0.001, "Humeur de la chanson : 0 = triste ou sombre, 1 = joyeuse."),
    ("tempo", "Tempo en BPM (tempo)", 0.001, "Vitesse de la chanson, en battements par minute."),
]


# ---------- Valeurs de départ et bouton « Exemple » ----------
def valeurs_depart():
    d = {c: LIMITES[c]["mediane"] for c, *_ in CURSEURS}
    d.update({"duration_min": round(LIMITES["duration_min"]["mediane"], 2), "nb_artistes": 1,
              "track_genre": "pop" if "pop" in GENRES else GENRES[0],
              "key": "0", "mode": "1", "time_signature": "4", "explicit": False})
    return d


def remplir(valeurs):
    for cle, v in valeurs.items():
        st.session_state[cle] = v


def charger_exemple():
    ex = random.choice(EXEMPLES)
    v = dict(ex["valeurs"])
    v["nb_artistes"] = int(v["nb_artistes"])
    v["explicit"] = v["explicit"] == "True"
    v.pop("collaboration")                       # calculée automatiquement
    remplir(v)
    st.session_state["exemple"] = ex
    st.session_state.pop("prediction_brute", None)


if "initialise" not in st.session_state:
    remplir(valeurs_depart())
    st.session_state["initialise"] = True


# ---------- Préparation de l'entrée (mêmes colonnes et mêmes types que le notebook) ----------
def preparer_entree(v):
    """Transforme les valeurs saisies en une ligne de tableau, comme dans le notebook.
    La préparation (standardisation, one-hot) est faite par le pipeline sauvegardé."""
    nb = int(v["nb_artistes"])
    ligne = {c: float(v[c]) for c, *_ in CURSEURS}
    ligne.update({
        "duration_min": float(v["duration_min"]),
        "nb_artistes": nb,
        "collaboration": int(nb >= 2),           # comme dans le notebook : 1 si au moins 2 artistes
        "track_genre": str(v["track_genre"]),
        "key": str(v["key"]), "mode": str(v["mode"]), "time_signature": str(v["time_signature"]),
        "explicit": str(bool(v["explicit"])),    # "True" / "False", comme dans le notebook
    })
    return pd.DataFrame([ligne])[COLONNES]


NOMS = {c: texte for c, texte, *_ in CURSEURS}
NOMS.update({"duration_min": "Durée en minutes", "nb_artistes": "Nombre d'artistes"})


def verifier(v):
    """Retourne la liste des problèmes (valeur manquante ou hors limites)."""
    problemes = []
    for c in [c for c, *_ in CURSEURS] + ["duration_min", "nb_artistes"]:
        x = v.get(c)
        if x is None:
            problemes.append(f"La valeur « {NOMS[c]} » est manquante.")
        elif not (LIMITES[c]["min"] <= x <= LIMITES[c]["max"]):
            problemes.append(f"« {NOMS[c]} » doit être entre {LIMITES[c]['min']:g} et {LIMITES[c]['max']:g}.")
    if v.get("track_genre") not in GENRES:
        problemes.append("Choisissez un genre dans la liste.")
    for c in ["key", "mode", "time_signature"]:
        if v.get(c) not in CATEGORIES[c]:
            problemes.append(f"Choisissez une valeur pour « {c} ».")
    return problemes


# ---------- Interface ----------
st.title("🎵 Prédire la popularité d'une chanson")
st.write("Entrez les caractéristiques d'une chanson. Le modèle du projet MLF110 prédit sa popularité "
         "sur Spotify, de 0 à 100.")

st.button("🎲 Exemple (une vraie chanson)", on_click=charger_exemple,
          help="Remplit le formulaire avec une chanson réelle des données de développement.")
if "exemple" in st.session_state:
    ex = st.session_state["exemple"]
    st.caption(f"Exemple : **{ex['titre']}** – {ex['artistes'].replace(';', ', ')} "
               f"(popularité réelle : {ex['popularite_reelle']})")

with st.form("formulaire"):
    st.selectbox("Genre", GENRES, key="track_genre",
                 help="Genre musical de la chanson. Tapez quelques lettres pour chercher.")
    col1, col2 = st.columns(2)
    for i, (c, texte, pas, aide) in enumerate(CURSEURS):
        (col1 if i % 2 == 0 else col2).slider(texte, min_value=LIMITES[c]["min"], max_value=LIMITES[c]["max"],
                                              step=pas, key=c, help=aide, format="%.3f")
    with col2:
        st.number_input("Durée en minutes", value=None, step=0.1, key="duration_min",
                        help="Durée de la chanson, en minutes (par exemple 3,5).")
    col3, col4 = st.columns(2)
    col3.number_input("Nombre d'artistes", value=None, step=1, key="nb_artistes",
                      help="Nombre d'artistes de la chanson (2 ou plus = collaboration).")
    col4.selectbox("Tonalité (key)", CATEGORIES["key"], key="key",
                   format_func=lambda k: f"{NOTES[int(k)]} ({k})" if 0 <= int(k) < 12 else k,
                   help="Note principale de la chanson (0 = Do, 1 = Do♯, … 11 = Si).")
    col3.selectbox("Mode", CATEGORIES["mode"], key="mode",
                   format_func=lambda m: {"1": "Majeur (1)", "0": "Mineur (0)"}.get(m, m),
                   help="Majeur (souvent plus joyeux) ou mineur (souvent plus triste).")
    col4.selectbox("Mesure (time_signature)", CATEGORIES["time_signature"], key="time_signature",
                   format_func=lambda t: f"{t} temps", help="Nombre de temps par mesure (le plus souvent 4).")
    st.checkbox("Paroles explicites (explicit)", key="explicit",
                help="Cochez si la chanson contient des paroles grossières ou choquantes.")
    envoye = st.form_submit_button("Prédire la popularité", type="primary", use_container_width=True)

if envoye:
    valeurs = {c: st.session_state.get(c) for c in [c for c, *_ in CURSEURS] +
               ["duration_min", "nb_artistes", "track_genre", "key", "mode", "time_signature", "explicit"]}
    problemes = verifier(valeurs)
    st.session_state.pop("prediction_brute", None)   # on n'affiche jamais un ancien résultat
    if problemes:
        for p in problemes:
            st.error(p)
    else:
        try:
            st.session_state["prediction_brute"] = float(modele.predict(preparer_entree(valeurs))[0])
            st.session_state["nb_artistes_predit"] = int(valeurs["nb_artistes"])
        except Exception as erreur:
            st.error(f"La prédiction n'a pas marché : {erreur}")

if "prediction_brute" in st.session_state:
    score = int(round(min(100.0, max(0.0, st.session_state["prediction_brute"]))))
    nb = st.session_state.get("nb_artistes_predit", 1)
    st.metric("Popularité prédite", f"{score} / 100")
    st.progress(score / 100)
    st.caption(f"Collaboration (calculée automatiquement) : {'oui' if nb >= 2 else 'non'}")
    st.info(MESSAGE_HONNETE)

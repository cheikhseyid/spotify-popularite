# -*- coding: utf-8 -*-
"""Vérifie l'application sans navigateur (streamlit.testing) :
1. elle démarre sans erreur ;
2. pour 5 chansons du développement, saisies comme un utilisateur, sa prédiction est IDENTIQUE
   à celle du pipeline sur la ligne construite comme dans le notebook (à partir de dataset.csv) ;
3. une valeur manquante donne un message clair, sans plantage.
Lancement : python verifier_app.py"""
import json
import os
import sys

import joblib
import pandas as pd
from streamlit.testing.v1 import AppTest

DOSSIER = os.path.dirname(os.path.abspath(__file__))
os.chdir(DOSSIER)

# --- Lignes construites comme dans le notebook, directement à partir de dataset.csv ---
chemin = next(c for c in ["dataset.csv", os.path.join("..", "dataset.csv")] if os.path.exists(c))
df = pd.read_csv(chemin).drop(columns="Unnamed: 0")
df = df.loc[~df[["artists", "album_name", "track_name"]].isna().any(axis=1)].drop_duplicates("track_id", keep="first")
cat = ["track_genre", "key", "mode", "time_signature", "explicit"]
X = df[["duration_ms", "danceability", "energy", "loudness", "speechiness", "acousticness",
        "instrumentalness", "liveness", "valence", "tempo"] + cat].copy()
X[cat] = X[cat].astype(str)
X["duration_min"] = df["duration_ms"] / 60000
X["nb_artistes"] = df["artists"].str.count(";") + 1
X["collaboration"] = (X["nb_artistes"] >= 2).astype(int)
colonnes = json.load(open("limites.json", encoding="utf-8"))["colonnes"]
X = X[colonnes]
X.index = df["track_id"]
modele = joblib.load("modele_popularite.joblib")
exemples = json.load(open("exemples.json", encoding="utf-8"))[:5]

# --- 1. Démarrage ---
at = AppTest.from_file("app.py", default_timeout=60).run()
assert not at.exception, at.exception
print("1. L'application démarre sans erreur.")

# --- 2. Cinq chansons saisies comme un utilisateur ---
ok = True
for ex in exemples:
    v = ex["valeurs"]
    at = AppTest.from_file("app.py", default_timeout=60).run()
    for s in at.slider:
        s.set_value(v[s.key])
    at.number_input(key="duration_min").set_value(v["duration_min"])
    at.number_input(key="nb_artistes").set_value(int(v["nb_artistes"]))
    for c in ["track_genre", "key", "mode", "time_signature"]:
        at.selectbox(key=c).set_value(v[c])
    at.checkbox(key="explicit").set_value(v["explicit"] == "True")
    at.button[1].click().run()                       # bouton « Prédire la popularité » du formulaire
    assert not at.exception and not at.error, (at.exception, [e.value for e in at.error])
    pred_app = at.session_state["prediction_brute"]
    pred_pipeline = float(modele.predict(X.loc[[ex["track_id"]]])[0])
    identique = pred_app == pred_pipeline
    ok &= identique
    print(f"2. {ex['titre'][:30]:<30} application = {pred_app:.6f} | pipeline = {pred_pipeline:.6f} | "
          f"identiques : {identique} | affiché : {at.metric[0].value}")

# --- 3. Valeur manquante ---
at = AppTest.from_file("app.py", default_timeout=60).run()
at.number_input(key="duration_min").set_value(None)
at.button[1].click().run()
assert not at.exception and any("manquante" in e.value for e in at.error)
print("3. Valeur manquante : message clair, pas de plantage ->", at.error[0].value)
at = AppTest.from_file("app.py", default_timeout=60).run()
at.number_input(key="nb_artistes").set_value(500)
at.button[1].click().run()
assert not at.exception and at.error and "prediction_brute" not in at.session_state
print("3. Valeur hors limites : message clair, pas de plantage ->", at.error[0].value)

# --- Bouton « Exemple » ---
at = AppTest.from_file("app.py", default_timeout=60).run()
at.button[0].click().run()
at.button[1].click().run()
assert not at.exception and "prediction_brute" in at.session_state
print("4. Bouton Exemple puis Prédire : OK ->", at.metric[0].value)

sys.exit(0 if ok else "Des prédictions diffèrent !")

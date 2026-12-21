# -*- coding: utf-8 -*-
"""Entraîne le modèle final du notebook (HistGradientBoosting dans son pipeline) et le sauvegarde.

Le script refait les mêmes étapes que spotify_popularite.ipynb, avec les mêmes réglages et la même SEED :
chargement, nettoyage, choix des variables, nouvelles variables gardées, séparation par artiste,
pipeline de préparation, HistGradientBoosting (learning_rate = 0,05, max_leaf_nodes = 31, arrêt précoce).

Le modèle apprend sur TOUT le développement. Le test ne sert à rien choisir : on calcule sa MAE
une seule fois, à la fin, pour vérifier que l'on retrouve bien le chiffre du notebook (12,21).

Lancement :  python entrainer_modele.py  (dataset.csv dans ce dossier ou dans le dossier parent)
"""
import json
import os
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 42
MAE_NOTEBOOK = 12.212982943909775   # MAE de test du notebook (resume_resultats.json)
ECART_MAX = 0.05
DOSSIER = os.path.dirname(os.path.abspath(__file__))
np.random.seed(SEED)

# ---------- 1. Chargement ----------
chemins = [os.path.join(DOSSIER, "dataset.csv"), os.path.join(DOSSIER, "..", "dataset.csv")]
chemin_csv = next((c for c in chemins if os.path.exists(c)), None)
if chemin_csv is None:
    sys.exit("dataset.csv introuvable : mettez-le dans ce dossier ou dans le dossier parent.")
df = pd.read_csv(chemin_csv)
print("Fichier lu :", os.path.normpath(chemin_csv), df.shape)

# ---------- 2. Nettoyage (comme dans le notebook) ----------
if "Unnamed: 0" in df.columns:
    df = df.drop(columns="Unnamed: 0")
df = df.loc[~df[["artists", "album_name", "track_name"]].isna().any(axis=1)]
df = df.drop_duplicates(subset="track_id", keep="first")
print("Après nettoyage :", len(df), "chansons")

# ---------- 3. Variables (comme dans le notebook) ----------
colonnes_numeriques_depart = ["duration_ms", "danceability", "energy", "loudness", "speechiness",
                              "acousticness", "instrumentalness", "liveness", "valence", "tempo"]
colonnes_categorielles = ["track_genre", "key", "mode", "time_signature", "explicit"]
df["groupe"] = df["artists"].str.split(";").str[0].str.strip()

X = df[colonnes_numeriques_depart + colonnes_categorielles].copy()
X[colonnes_categorielles] = X[colonnes_categorielles].astype(str)   # catégories en texte
y = df["popularity"].astype(float)
groupes = df["groupe"]

# Nouvelles variables gardées par le notebook (section 8) : duration_min, nb_artistes, collaboration
nouvelles = pd.DataFrame(index=df.index)
nouvelles["duration_min"] = df["duration_ms"] / 60000
nouvelles["nb_artistes"] = df["artists"].str.count(";") + 1
nouvelles["collaboration"] = (nouvelles["nb_artistes"] >= 2).astype(int)

colonnes_numeriques = (["duration_min" if c == "duration_ms" else c for c in colonnes_numeriques_depart]
                       + ["nb_artistes", "collaboration"])
colonnes_variables = colonnes_numeriques + colonnes_categorielles
X = pd.concat([X, nouvelles], axis=1)[colonnes_variables]

# ---------- 4. Séparation par artiste (comme dans le notebook) ----------
idx_dev, idx_test = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
                         .split(X, y, groups=groupes))
X_dev, y_dev = X.iloc[idx_dev], y.iloc[idx_dev]
X_test, y_test = X.iloc[idx_test], y.iloc[idx_test]
assert len(set(groupes.iloc[idx_dev]) & set(groupes.iloc[idx_test])) == 0
print("Développement :", len(X_dev), "| test :", len(X_test))

# ---------- 5. Pipeline (comme dans le notebook) ----------
preparation = ColumnTransformer([
    ("num", Pipeline([("imputation", SimpleImputer(strategy="median")),
                      ("standardisation", StandardScaler())]), colonnes_numeriques),
    ("cat", Pipeline([("imputation", SimpleImputer(strategy="most_frequent")),
                      ("one_hot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]),
     colonnes_categorielles),
])
modele = HistGradientBoostingRegressor(early_stopping=True, max_iter=500, n_iter_no_change=20,
                                       validation_fraction=0.1, random_state=SEED,
                                       learning_rate=0.05, max_leaf_nodes=31)
pipeline = Pipeline([("preparation", preparation), ("modele", modele)])

# ---------- 6. Entraînement sur TOUT le développement ----------
pipeline.fit(X_dev, y_dev)
print("Entraînement terminé :", pipeline.named_steps["modele"].n_iter_, "itérations")

# ---------- 7. Vérification UNIQUE sur le test (rien n'est choisi ici) ----------
mae_test = mean_absolute_error(y_test, pipeline.predict(X_test))
ecart = abs(mae_test - MAE_NOTEBOOK)
print(f"MAE sur le test : {mae_test:.4f} (notebook : {MAE_NOTEBOOK:.4f}, écart : {ecart:.4f})")
if ecart >= ECART_MAX:
    sys.exit("ERREUR : le modèle ne redonne pas la MAE du notebook. Rien n'est sauvegardé.")

# ---------- 8. Sauvegardes ----------
joblib.dump(pipeline, os.path.join(DOSSIER, "modele_popularite.joblib"), compress=3)

with open(os.path.join(DOSSIER, "genres.json"), "w", encoding="utf-8") as f:
    json.dump(sorted(X_dev["track_genre"].unique()), f, ensure_ascii=False, indent=1)

# Minimum / maximum / médiane de chaque variable numérique (développement seulement), pour les curseurs
limites = {c: {"min": float(X_dev[c].min()), "max": float(X_dev[c].max()), "mediane": float(X_dev[c].median())}
           for c in colonnes_numeriques if c != "collaboration"}
limites["categories"] = {c: sorted(X_dev[c].unique(), key=lambda v: (len(v), v))
                         for c in ["key", "mode", "time_signature", "explicit"]}
limites["colonnes"] = colonnes_variables          # ordre exact des colonnes attendu par le pipeline
with open(os.path.join(DOSSIER, "limites.json"), "w", encoding="utf-8") as f:
    json.dump(limites, f, ensure_ascii=False, indent=1)

# Quelques chansons réelles du DÉVELOPPEMENT pour le bouton « Exemple »
choix = X_dev.sample(20, random_state=SEED).index
infos = df.loc[choix]
exemples = []
for i in choix:
    ligne = X.loc[i]
    exemples.append({
        "track_id": infos.loc[i, "track_id"], "titre": infos.loc[i, "track_name"], "artistes": infos.loc[i, "artists"],
        "popularite_reelle": int(y.loc[i]),
        "valeurs": {c: (ligne[c] if c in colonnes_categorielles else float(ligne[c])) for c in colonnes_variables},
    })
with open(os.path.join(DOSSIER, "exemples.json"), "w", encoding="utf-8") as f:
    json.dump(exemples, f, ensure_ascii=False, indent=1)

taille = os.path.getsize(os.path.join(DOSSIER, "modele_popularite.joblib")) / 1e6
print(f"Sauvegardé : modele_popularite.joblib ({taille:.2f} Mo), genres.json, limites.json, exemples.json")

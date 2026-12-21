# Prédire la popularité d'une chanson Spotify

Petite application web du projet **MLF110** (Master DEML, SupNum).
Vous entrez les caractéristiques d'une chanson : genre, danse, énergie, durée, etc.
L'application donne la **popularité prédite, de 0 à 100**.

Le modèle est le modèle final du notebook : un HistGradientBoosting dans son pipeline.
Il se trompe en moyenne de 12 points (R² = 0,32) sur des artistes jamais vus.
Le genre compte le plus ; les caractéristiques audio comptent peu.

**Application en ligne : https://spotify-popularite-mlf110.streamlit.app**

![Résultat de l'application](captures/capture_2_resultat.png)

## Les fichiers

| Fichier | Rôle |
|---|---|
| `app.py` | L'application Streamlit |
| `modele_popularite.joblib` | Le pipeline entraîné (préparation + modèle) |
| `genres.json` | La liste des genres |
| `limites.json` | Minimum, maximum et médiane de chaque variable (pour les curseurs) |
| `exemples.json` | 20 chansons réelles du développement (pour le bouton « Exemple ») |
| `requirements.txt` | Les bibliothèques, avec les mêmes versions que le notebook |
| `entrainer_modele.py` | Refait le modèle à partir de `dataset.csv` (pas utile pour lancer l'application) |
| `verifier_app.py` | Teste l'application (pas utile pour lancer l'application) |

## Lancer l'application sur son ordinateur

Il faut Python 3.13.

```
pip install -r requirements.txt
streamlit run app.py
```

L'application s'ouvre dans le navigateur, à l'adresse http://localhost:8501.

## Refaire le modèle (facultatif)

Mettez `dataset.csv` dans ce dossier ou dans le dossier parent, puis lancez :

```
python entrainer_modele.py
```

Le script refait les étapes du notebook. Il entraîne le modèle sur tout le développement.
Il calcule la MAE du test une seule fois, pour vérifier qu'elle est bien de 12,21 comme dans le notebook.

## Publier l'application (gratuit)

1. Créez un dépôt **public** sur GitHub et envoyez-y tous les fichiers de ce dossier.
2. Allez sur https://share.streamlit.io et connectez-vous avec votre compte GitHub.
3. Cliquez sur **Create app**, choisissez le dépôt, la branche `main` et le fichier `app.py`.
4. Dans **Advanced settings**, choisissez **Python 3.13**, puis cliquez sur **Deploy**.
5. Après quelques minutes, l'application a une adresse publique du type `https://….streamlit.app`.

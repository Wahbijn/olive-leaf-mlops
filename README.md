# Diagnostic des maladies de la feuille d'olivier

À partir d'une photo de feuille d'olivier, le projet prédit son état, donne un score de confiance et une
heatmap Grad-CAM qui montre les zones ayant guidé la décision. Si la confiance est sous le seuil
(0,8 par défaut), la réponse est « incertain ».

| Classe | Description |
| :--- | :--- |
| `healthy` | Feuille saine |
| `aculus` | Attaque de l'acarien *Aculus olearius* |
| `peacock_spot` | Œil de paon (*Spilocaea oleagina*) |

Le projet contient :

- l'entraînement et l'évaluation de deux classifieurs (ResNet50 et EfficientNet-B0) ;
- une API FastAPI (`/health`, `/predict`) ;
- un assistant agronomique RAG qui répond à partir de documents (`/ask`) ;
- une interface web React, en français et en arabe.

## Structure

```
api/            API FastAPI (main.py) et routes de l'assistant (rag_routes.py)
configs/        config.yaml (chemins, classes, modèle servi), rag.yaml (assistant)
params.yaml     hyperparamètres (découpage, entraînement, robustesse, sélection)
data/           raw/ (images), interim/ (manifeste), processed/ (images 224 px), rag/ (sources de l'assistant)
frontend/       interface web React + Vite
models/         modèles entraînés (*.pt, *.onnx), non versionnés
notebooks/      analysis.ipynb : analyse exploratoire d'origine
reports/        classification/ (métriques, courbes), data_validation/ (contrôles du découpage)
src/data/       découpage par groupe de feuilles, similarité, contrôles
src/features/   prétraitement des images (une seule définition, partagée par l'entraînement et l'API)
src/models/     architectures, entraînement, évaluation, validation croisée, prédiction
src/evaluation/ corruptions du test et règle de sélection du modèle
src/rag/        assistant RAG
tests/          tests pytest
```

## Installation

Python 3.10 ou plus récent, Node.js pour l'interface.

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # Linux / macOS

# avec un GPU NVIDIA : installer d'abord torch/torchvision depuis https://pytorch.org/get-started/locally/
pip install -r requirements.txt
```

`requirements-api.txt` liste le minimum pour servir `/health` et `/predict` (torch et torchvision à
installer avant) ; l'assistant a besoin en plus des paquets de la section RAG de `requirements.txt`.

## Données

Le jeu de données n'est pas inclus : *Olive Leaf Image Dataset* (Uğuz & Uysal, 2021), 3 400 images,
[disponible sur Kaggle](https://www.kaggle.com/datasets/habibulbasher01644/olive-leaf-image-dataset).
Le placer ainsi :

```
data/raw/uguz/dataset/{train,test}/{Healthy,aculus_olearius,olive_peacock_spot}/...
```

Les dossiers `train` et `test` d'origine ne servent pas de découpage : toutes les images sont
rassemblées puis redécoupées par le projet (voir ci-dessous).

## Entraînement

Les commandes se lancent depuis la racine du projet, dans cet ordre :

```bash
python -m src.data.make_split                               # 1. découpage  -> data/interim/manifest.csv
python -m src.features.feature_extraction                   # 2. préparation -> data/processed/images_224.npy
python -m src.models.train --modele resnet50_baseline       # 3. entraînement -> models/resnet50_baseline.pt
python -m src.models.train --modele efficientnet_b0_lr1e-4
python -m src.models.evaluate                               # 4. évaluation, sélection, export models/model_V1.pt
```

1. **Découpage.** Les fichiers identiques sont retirés, puis les photos d'une même feuille (copies,
   rotations, versions augmentées) sont regroupées par similarité. Le découpage train / val / test
   (70 / 20 / 10) se fait **par groupe** : une feuille n'est jamais dans deux splits. Ce manifeste est
   le seul découpage du projet.
2. **Préparation.** Chaque image est rendue carrée (fond complété) et réduite à 224 × 224.
3. **Entraînement.** Les modèles et leurs hyperparamètres sont définis dans `params.yaml > modeles`.
   Les courbes par époque sont écrites dans `reports/classification/historique_<modele>.csv`.
4. **Évaluation.** Chaque modèle est mesuré sur le test propre et sur des corruptions déterministes du
   test (luminosité, flou, bruit, compression JPEG, couleurs, rotation). Le modèle servi est choisi par
   la règle de `params.yaml > selection` : parmi ceux qui respectent la F1 minimale et le budget de temps
   CPU, celui qui a la meilleure F1 moyenne sur les corruptions. Il est exporté en `models/model_V1.pt`
   et `models/model_V1.onnx`. Les résultats sont dans `reports/classification/`
   (`comparaison_modeles.csv`, `robustesse.csv`, `seuils_confiance.csv`, `metriques.json`,
   `selection.json` et les figures).

Validation croisée par groupes (facultative, longue) :

```bash
python -m src.models.cross_validation      # -> reports/classification/cv.json
```

Pour un essai rapide, mettre `debug.epochs: 1` dans `params.yaml`, puis le remettre à `null`.

## API

L'API a besoin de `models/model_V1.pt` (produit par l'évaluation). Sans ce fichier elle démarre quand
même et `/health` renvoie le statut `degrade`.

```bash
uvicorn api.main:app --reload       # http://127.0.0.1:8000/docs
```

- `GET /health` : état du service et modèle chargé.
- `POST /predict` : envoie une photo (champ `fichier`, 10 Mo maximum) ; renvoie la classe, la confiance,
  les probabilités, l'image préparée et la heatmap Grad-CAM.
- `POST /ask` et `GET /rag/health` : assistant agronomique.

### Assistant RAG (facultatif)

```bash
copy .env.example .env                 # Windows (cp sous Linux / macOS), puis renseigner la clé du fournisseur
python -m src.rag.telecharger          # documents listés dans data/rag/sources.yaml
python -m src.rag.construire_index     # index dans data/rag/index/
```

Le fournisseur du modèle de langage et les réglages de recherche sont dans `configs/rag.yaml`.
Sans index ou sans clé, l'API fonctionne normalement et l'assistant reste indisponible.

## Interface

```bash
cd frontend
npm install
npm run dev          # http://localhost:5173
```

L'API doit tourner en parallèle. Son adresse se change avec `VITE_API_URL`
(voir [frontend/README.md](frontend/README.md)).

## Tests

```bash
ruff check .
pytest -q
```

Les tests qui ont besoin des données ou de `models/model_V1.pt` sont ignorés si ces fichiers sont absents.

## Avertissement

Cet outil est un prototype pédagogique d'aide au diagnostic. Il a été entraîné sur des photos prises en
conditions contrôlées et ne remplace pas l'avis d'un ingénieur agronome.

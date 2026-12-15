"""API de diagnostic des maladies de l'olivier : préparation -> classifieur -> Grad-CAM.

Lancement (depuis la racine du projet) :
    uvicorn api.main:app --reload
Documentation interactive : http://127.0.0.1:8000/docs

Modèle : models/model_V1.pt (écrit par src/models/evaluate.py). Routes : /health, /predict et l'assistant RAG.
"""
import io
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel

from api.rag_routes import charger_rag  # RAG (1/3)
from api.rag_routes import router as rag_router
from src.models.predict import Predicteur

TAILLE_MAX_OCTETS = 10 * 1024 * 1024        # 10 Mo
journal_api = logging.getLogger("olive.api")
etat: dict = {"predicteur": None, "erreur": None}


def construire_predicteur() -> tuple[Predicteur | None, str | None]:
    """Charge le classifieur. Renvoie (predicteur, erreur) sans rien modifier dans l'état."""
    try:
        nouveau = Predicteur()
        return nouveau, "; ".join(nouveau.erreurs) or None
    except Exception as e:
        journal_api.exception("chargement du modèle impossible")
        return None, f"Modèle indisponible : {e}"


@asynccontextmanager
async def cycle_de_vie(app: FastAPI):
    etat["predicteur"], etat["erreur"] = construire_predicteur()    # échec : service dégradé, pas d'arrêt
    charger_rag()           # RAG (2/3) : assistant optionnel, n'empêche jamais l'API de démarrer
    yield


app = FastAPI(
    title="API Olivier",
    description="Diagnostic de maladies de l'olivier (healthy, aculus, peacock_spot) : "
                "classification d'une photo de feuille et heatmap Grad-CAM.",
    version="2.0.0",
    lifespan=cycle_de_vie,
)

# Autorise l'interface web (React) à appeler l'API
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
app.include_router(rag_router)                                    # RAG (3/3)


# ---------- Schémas (contrat des réponses, identique à frontend/src/types.ts) ----------
class ModeleSante(BaseModel):
    role: str                           # "classifieur"
    nom: str
    version: str | None = None
    alias: str | None = None
    source: str                         # "local" (fichier models/model_V1.pt)
    architecture: str | None = None
    classes: list[str] = []
    seuil_confiance: float | None = None


class Sante(BaseModel):
    statut: str
    modele_charge: bool
    architecture: str | None = None
    classes: list[str] = []
    seuil_confiance: float | None = None
    erreur: str | None = None
    modeles: list[ModeleSante] = []


class VersionModele(BaseModel):
    nom: str
    version: str | None = None
    alias: str | None = None
    source: str


class Classification(BaseModel):
    classe: str                         # classe finale, ou "incertain" si confiance < seuil
    classe_predite: str                 # classe la plus probable, même si incertain
    confiance: float
    incertain: bool
    probabilites: dict[str, float]
    seuil: float


class Timings(BaseModel):
    classification_ms: float
    total_ms: float


class Analyse(BaseModel):
    image: str                          # PNG base64 de l'image préparée (224x224), celle vue par le classifieur
    classification: Classification
    heatmap: str | None = None          # PNG base64 Grad-CAM sur l'image préparée
    versions: dict[str, VersionModele]  # clé : classifieur
    timings: Timings


# ---------- Routes ----------
def _modeles_sante(p: Predicteur) -> list[ModeleSante]:
    return [
        ModeleSante(role="classifieur", **p.versions["classifieur"], architecture=p.architecture,
                    classes=p.classes, seuil_confiance=p.seuil),
    ]


@app.get("/health", response_model=Sante)
def health():
    p = etat["predicteur"]
    if p is None:
        return Sante(statut="degrade", modele_charge=False, erreur=etat["erreur"])
    return Sante(statut="ok", modele_charge=True, architecture=p.architecture, classes=p.classes,
                 seuil_confiance=p.seuil, erreur=etat["erreur"], modeles=_modeles_sante(p))


@app.post("/predict", response_model=Analyse)
async def predict(fichier: UploadFile = File(...), heatmap: bool = True):  # noqa: B008 (idiome FastAPI)
    p = etat["predicteur"]
    if p is None:
        raise HTTPException(status_code=503, detail=etat["erreur"] or "Modèle non chargé.")

    contenu = await fichier.read()
    if len(contenu) > TAILLE_MAX_OCTETS:
        raise HTTPException(status_code=413, detail="Image trop lourde (10 Mo maximum).")
    try:
        img = Image.open(io.BytesIO(contenu))
        img.load()
    except (UnidentifiedImageError, OSError):
        raise HTTPException(status_code=400, detail="Le fichier envoyé n'est pas une image valide.") from None

    # Calcul lourd : exécuté hors de la boucle principale pour ne pas bloquer l'API
    try:
        return await run_in_threadpool(p.predire, img, heatmap)
    except Exception:
        journal_api.exception("erreur pendant la prédiction")
        raise HTTPException(status_code=500, detail="Erreur pendant la prédiction.") from None

"""Tests de l'API : schéma de réponse, codes d'erreur, latence.

- Les tests « schéma » et « erreurs » utilisent un faux predicteur : ils tournent sans modèle.
- Les tests « intégration » chargent le vrai modèle (models/model_V1.pt) s'il existe.
- Le test de latence est désactivé par défaut : RUN_PERF=1 pytest -m perf (budget : PERF_P95_MS, 1500 par défaut).
"""
import base64
import io
import os
import time

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

import api.main as principal
from api.main import app

CLASSES = ["healthy", "aculus", "peacock_spot"]


def photo_test(largeur=800, hauteur=600) -> bytes:
    """Photo de test : une ellipse verte sur fond gris clair, au format JPEG."""
    img = Image.new("RGB", (largeur, hauteur), (210, 210, 205))
    ImageDraw.Draw(img).ellipse((150, 250, 650, 350), fill=(70, 110, 60))
    tampon = io.BytesIO()
    img.save(tampon, format="JPEG")
    return tampon.getvalue()


def png_base64(taille=(32, 32)) -> str:
    tampon = io.BytesIO()
    Image.new("RGB", taille, (90, 120, 70)).save(tampon, format="PNG")
    return base64.b64encode(tampon.getvalue()).decode("ascii")


class FauxPredicteur:
    """Même interface que src.models.predict.Predicteur, réponses fixes."""
    architecture = "resnet50"
    classes = CLASSES
    seuil = 0.8
    erreurs: list = []
    versions = {"classifieur": {"nom": "model_V1.pt", "version": None, "alias": None, "source": "local"}}

    def predire(self, img, avec_heatmap=True):
        return {
            "image": png_base64(),
            "classification": {"classe": "aculus", "classe_predite": "aculus", "confiance": 0.87,
                               "incertain": False,
                               "probabilites": {"healthy": 0.05, "aculus": 0.87, "peacock_spot": 0.08},
                               "seuil": 0.8},
            "heatmap": png_base64() if avec_heatmap else None,
            "versions": self.versions,
            "timings": {"classification_ms": 35.0, "total_ms": 37.0},
        }


@pytest.fixture
def faux(monkeypatch):
    """Client avec un faux predicteur, sans chargement de modèle ni de RAG."""
    monkeypatch.setitem(principal.etat, "predicteur", FauxPredicteur())
    monkeypatch.setitem(principal.etat, "erreur", None)
    return TestClient(app)


# ---------------------------------------------------------------- schéma
def test_health_decrit_le_classifieur(faux):
    d = faux.get("/health").json()
    assert d["statut"] == "ok" and d["modele_charge"] is True
    roles = {m["role"]: m for m in d["modeles"]}
    assert set(roles) == {"classifieur"}
    assert roles["classifieur"]["nom"] == "model_V1.pt"
    assert roles["classifieur"]["source"] == "local"
    assert roles["classifieur"]["architecture"] == "resnet50"
    assert d["classes"] == CLASSES and d["seuil_confiance"] == 0.8


def test_predict_renvoie_la_chaine_complete(faux):
    r = faux.post("/predict", files={"fichier": ("feuille.jpg", photo_test(), "image/jpeg")})
    assert r.status_code == 200
    d = r.json()
    assert set(d) == {"image", "classification", "heatmap", "versions", "timings"}
    assert set(d["classification"]) == {"classe", "classe_predite", "confiance", "incertain", "probabilites", "seuil"}
    assert set(d["versions"]) == {"classifieur"}
    assert set(d["timings"]) == {"classification_ms", "total_ms"}
    assert base64.b64decode(d["image"])[:8] == b"\x89PNG\r\n\x1a\n"


def test_predict_sans_heatmap(faux):
    r = faux.post("/predict", params={"heatmap": False},
                  files={"fichier": ("feuille.jpg", photo_test(), "image/jpeg")})
    assert r.status_code == 200 and r.json()["heatmap"] is None


# ---------------------------------------------------------------- erreurs et validation
def test_fichier_absent_donne_422(faux):
    assert faux.post("/predict").status_code == 422


def test_fichier_non_image_donne_400(faux):
    r = faux.post("/predict", files={"fichier": ("texte.txt", b"ceci n'est pas une image", "text/plain")})
    assert r.status_code == 400


def test_fichier_trop_lourd_donne_413(faux):
    r = faux.post("/predict", files={"fichier": ("gros.jpg", b"0" * (10 * 1024 * 1024 + 1), "image/jpeg")})
    assert r.status_code == 413


def test_sans_modele_donne_503(monkeypatch):
    monkeypatch.setitem(principal.etat, "predicteur", None)
    monkeypatch.setitem(principal.etat, "erreur", "Modèle indisponible : test")
    client = TestClient(app)
    r = client.post("/predict", files={"fichier": ("f.jpg", photo_test(), "image/jpeg")})
    assert r.status_code == 503 and "Modèle indisponible" in r.json()["detail"]
    assert client.get("/health").json()["statut"] == "degrade"


def test_routes_retirees(faux):
    assert faux.get("/metrics").status_code == 404
    assert faux.post("/admin/reload").status_code == 404


# ---------------------------------------------------------------- intégration (vrai modèle)
def _modeles_disponibles() -> bool:
    from pathlib import Path
    return (Path(__file__).resolve().parents[1] / "models" / "model_V1.pt").exists()


besoin_modeles = pytest.mark.skipif(not _modeles_disponibles(), reason="models/model_V1.pt absent")


@pytest.fixture(scope="module")
def reel():
    with TestClient(app) as c:          # "with" : chargement réel du modèle au démarrage
        yield c


@besoin_modeles
def test_integration_health_et_predict(reel):
    d = reel.get("/health").json()
    if not d["modele_charge"]:
        pytest.skip(f"modèle non chargé : {d['erreur']}")
    assert {m["role"] for m in d["modeles"]} == {"classifieur"}
    r = reel.post("/predict", files={"fichier": ("feuille.jpg", photo_test(), "image/jpeg")})
    assert r.status_code == 200
    c = r.json()
    assert c["classification"]["classe"] in CLASSES + ["incertain"]
    assert abs(sum(c["classification"]["probabilites"].values()) - 1.0) < 1e-2
    assert Image.open(io.BytesIO(base64.b64decode(c["image"]))).size == (224, 224)
    assert Image.open(io.BytesIO(base64.b64decode(c["heatmap"]))).size == (224, 224)


@pytest.mark.perf
@besoin_modeles
def test_latence_p95_sous_le_budget(reel):
    if os.getenv("RUN_PERF") != "1":
        pytest.skip("test de performance : lancer avec RUN_PERF=1")
    budget = float(os.getenv("PERF_P95_MS", "1500"))
    photo = photo_test()
    reel.post("/predict", files={"fichier": ("f.jpg", photo, "image/jpeg")})      # préchauffage
    mesures = []
    for _ in range(20):
        debut = time.perf_counter()
        assert reel.post("/predict", files={"fichier": ("f.jpg", photo, "image/jpeg")}).status_code == 200
        mesures.append((time.perf_counter() - debut) * 1000)
    p95 = float(np.percentile(mesures, 95))
    assert p95 <= budget, f"p95 {p95:.0f} ms > budget {budget:.0f} ms"

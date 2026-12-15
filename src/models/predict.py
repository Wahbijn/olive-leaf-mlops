"""Chaîne d'analyse d'une photo : préparation -> classifieur -> Grad-CAM.

Chaîne identique à l'entraînement (parité train / service) :
    photo -> preparer_image() (224x224) -> classifieur
          -> classe / confiance / seuil d'incertitude (+ heatmap Grad-CAM sur l'image préparée)

Le modèle est lu dans models/model_V1.pt (écrit par src/models/evaluate.py) et chargé UNE fois.
"""
import base64
import io
import threading
import time

import matplotlib
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from src.features.feature_extraction import ECART, MOYENNE, preparer_image
from src.models.architectures import couche_gradcam, creer_modele, sortie_en_bchw
from src.utils import RACINE, charger_config

def image_en_base64(tableau: np.ndarray) -> str:
    """Tableau d'image (H, W, 3) -> texte PNG encodé en base64."""
    tampon = io.BytesIO()
    Image.fromarray(tableau).save(tampon, format="PNG")
    return base64.b64encode(tampon.getvalue()).decode("ascii")


def _version(nom: str, version: str | None, source: str, alias: str | None = None) -> dict:
    return {"nom": nom, "version": None if version is None else str(version), "alias": alias, "source": source}


class Predicteur:
    """Charge le classifieur une seule fois, puis analyse les photos une à une."""

    def __init__(self, config: dict | None = None):
        self.config = config or charger_config()
        self.versions: dict[str, dict] = {}
        self.erreurs: list[str] = []
        self.classifieur = None
        self._charger_classifieur()
        self._verrou = threading.Lock()                      # une prédiction à la fois (les hooks gardent un état)

    # ------------------------------------------------------------------ chargement
    def _charger_classifieur(self):
        infos = self.config["modele_deploye"]
        chemin = RACINE / infos["pytorch"]
        ckpt = torch.load(chemin, map_location="cpu", weights_only=False)
        modele = creer_modele(ckpt["architecture"], len(ckpt["classes"]), pretrained=False)
        modele.load_state_dict(ckpt["state_dict"])
        seuil = float(infos["seuil_confiance"]) if "seuil_confiance" in infos else float(ckpt["seuil_confiance"])
        self._installer_classifieur(modele, architecture=ckpt["architecture"], classes=ckpt["classes"],
                                    taille=ckpt["taille_entree"], seuil=seuil)
        self.versions["classifieur"] = _version(chemin.name, None, "local")

    def _installer_classifieur(self, modele, architecture, classes, taille, seuil):
        self.architecture, self.classes, self.taille, self.seuil = architecture, list(classes), int(taille), seuil
        self.moyenne = torch.tensor(MOYENNE).view(3, 1, 1)
        self.ecart = torch.tensor(ECART).view(3, 1, 1)
        modele.eval()
        for p in modele.parameters():                        # pas besoin de gradients sur les poids
            p.requires_grad_(False)
        self.classifieur = modele
        # Grad-CAM : activations et gradients de la dernière couche convolutive (ou des jetons, pour Swin)
        self._activations, self._gradients = None, None
        couche_gradcam(modele, architecture).register_forward_hook(self._garder)

    def _garder(self, module, entree, sortie):
        self._activations = sortie.detach()
        if sortie.requires_grad:
            sortie.register_hook(lambda g: setattr(self, "_gradients", g.detach()))

    def _en_tenseur(self, tableau: np.ndarray) -> torch.Tensor:
        x = torch.from_numpy(tableau.copy()).permute(2, 0, 1).float() / 255.0
        return ((x - self.moyenne) / self.ecart).unsqueeze(0)

    # ------------------------------------------------------------------ prédiction
    def predire(self, img: Image.Image, avec_heatmap: bool = True) -> dict:
        """Chaîne complète. Renvoie le contrat ReponseChaine (frontend/src/types.ts)."""
        debut = time.perf_counter()
        tableau = preparer_image(img, self.taille)
        debut_classe = time.perf_counter()
        x = self._en_tenseur(tableau)

        with self._verrou:
            if avec_heatmap:
                x.requires_grad_(True)                       # nécessaire pour calculer Grad-CAM
                sortie = self.classifieur(x)
            else:
                with torch.no_grad():
                    sortie = self.classifieur(x)

            probas = torch.softmax(sortie.detach(), dim=1)[0]
            idx = int(probas.argmax())
            confiance = float(probas[idx])
            incertain = confiance < self.seuil
            classe_predite = self.classes[idx]

            heatmap = None
            if avec_heatmap:
                sortie[0, idx].backward()
                activations = sortie_en_bchw(self._activations, self.architecture)
                gradients = sortie_en_bchw(self._gradients, self.architecture)
                poids = gradients.mean(dim=(2, 3), keepdim=True)
                cam = F.relu((poids * activations).sum(dim=1)).squeeze()
                cam = cam / (cam.max() + 1e-8)
                cam = F.interpolate(cam[None, None], size=(self.taille, self.taille),
                                    mode="bilinear", align_corners=False).squeeze().numpy()
                couleurs = (matplotlib.colormaps["jet"](cam)[..., :3] * 255).astype(np.uint8)
                superpose = (0.55 * tableau + 0.45 * couleurs).astype(np.uint8)
                heatmap = image_en_base64(superpose)
        t_classe = time.perf_counter() - debut_classe

        return {
            "image": image_en_base64(tableau),               # image préparée, celle vue par le classifieur
            "classification": {
                "classe": "incertain" if incertain else classe_predite,
                "classe_predite": classe_predite,
                "confiance": round(confiance, 4),
                "incertain": incertain,
                "probabilites": {c: round(float(p), 4) for c, p in zip(self.classes, probas, strict=True)},
                "seuil": self.seuil,
            },
            "heatmap": heatmap,
            "versions": {"classifieur": self.versions["classifieur"]},
            "timings": {
                "classification_ms": round(t_classe * 1000, 1),
                "total_ms": round((time.perf_counter() - debut) * 1000, 1),
            },
        }

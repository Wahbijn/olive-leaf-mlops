"""Validation croisée par groupes, stratifiée : StratifiedGroupKFold sur train + val (test jamais utilisé).

Chaque pli garde les feuilles d'un même groupe ensemble (pas de copie d'une feuille dans deux plis) et
répartit les classes comme le jeu complet. Un modèle est entraîné par pli avec une durée réduite
(params.yaml > validation_croisee.epochs) : c'est une estimation de la variance, pas un entraînement final.

Lancement (long : k entraînements, à lancer à la main) :
    python -m src.models.cross_validation

Sortie : reports/classification/cv.json.
"""
import json
import time

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import DataLoader

from src.features.feature_extraction import transformations
from src.models.architectures import creer_modele
from src.models.train import OliveDataset, charger_donnees, predire
from src.utils import RACINE, charger_config, charger_params, fixer_graine

SORTIE = RACINE / "reports" / "classification" / "cv.json"


def plis(y: np.ndarray, groupes: np.ndarray, k: int, graine: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """Pure : indices (train, val) de chaque pli, groupes jamais coupés, classes équilibrées."""
    separateur = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=graine)
    return [(tr, va) for tr, va in separateur.split(np.zeros(len(y)), y, groupes)]


def resume(f1: list[float], exactitude: list[float]) -> dict:
    """Pure : moyenne et écart-type sur les plis (écart-type d'échantillon, ddof=1 si k > 1)."""
    ecart = float(np.std(f1, ddof=1)) if len(f1) > 1 else 0.0
    return {"f1_moyenne": float(np.mean(f1)), "f1_ecart": ecart,
            "exactitude_moyenne": float(np.mean(exactitude))}


def entrainer_pli(X, y, idx_train, idx_val, modele_nom: str, p: dict, ent: dict, taille: int, jitter, appareil):
    transfo_train, transfo_eval = transformations(taille, jitter)
    modele = creer_modele(p["architecture"], len(np.unique(y)), pretrained=True).to(appareil)
    optimiseur = torch.optim.AdamW(modele.parameters(), lr=p["lr"])
    critere = nn.CrossEntropyLoss()
    scaler = torch.amp.GradScaler("cuda", enabled=(appareil == "cuda"))
    lot = p.get("batch_size", ent["batch_size"])
    charge_train = DataLoader(OliveDataset(y, idx_train, transfo_train), batch_size=lot, shuffle=True,
                              num_workers=ent.get("num_workers", 0))
    charge_val = DataLoader(OliveDataset(y, idx_val, transfo_eval), batch_size=64,
                            num_workers=ent.get("num_workers", 0))
    for _ in range(p["_epochs_pli"]):
        modele.train()
        for images, etiquettes in charge_train:
            optimiseur.zero_grad()
            with torch.autocast(device_type="cuda", enabled=(appareil == "cuda")):
                perte = critere(modele(images.to(appareil)), etiquettes.to(appareil))
            if not torch.isfinite(perte):
                raise RuntimeError("perte non finie pendant la validation croisée : réduire batch_size")
            scaler.scale(perte).backward()
            scaler.step(optimiseur)
            scaler.update()
    vrais, pred, _ = predire(modele, charge_val, appareil)
    return f1_score(vrais, pred, average="macro", labels=list(range(3))), accuracy_score(vrais, pred)


def main():
    config, params = charger_config(), charger_params()
    cv = params["validation_croisee"]
    p = {**params["modeles"][cv["modele"]], "_epochs_pli": cv["epochs"]}
    ent, classes = params["entrainement"], config["classes"]
    taille = config["pretraitement"]["taille_image"]
    jitter = params["augmentation"][f"color_jitter_{p['color_jitter']}"]
    appareil = "cuda" if torch.cuda.is_available() else "cpu"
    fixer_graine(cv["seed"])

    X, y, idx, manifest = charger_donnees(classes)
    ids = np.concatenate([idx["train"], idx["val"]])            # le test n'est jamais utilisé ici
    groupes = manifest["groupe"].to_numpy()[ids]
    f1s, exactitudes, details = [], [], []

    for numero, (tr, va) in enumerate(plis(y[ids], groupes, cv["k"], cv["seed"]), start=1):
        debut = time.time()
        f1, acc = entrainer_pli(X, y, ids[tr], ids[va], cv["modele"], p, ent, taille, jitter, appareil)
        f1s.append(float(f1))
        exactitudes.append(float(acc))
        details.append({"pli": numero, "f1_macro": float(f1), "exactitude": float(acc),
                        "groupes_val": int(len(np.unique(groupes[va]))), "duree_s": round(time.time() - debut)})
        print(f"pli {numero}/{cv['k']} : F1 {f1:.4f} | exactitude {acc:.4f}")

    resultat = {"modele": cv["modele"], "k": cv["k"], "epochs_pli": cv["epochs"], "seed": cv["seed"],
                **resume(f1s, exactitudes), "plis": details}
    SORTIE.parent.mkdir(parents=True, exist_ok=True)
    SORTIE.write_text(json.dumps(resultat, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in resultat.items() if k != "plis"}, indent=2))


if __name__ == "__main__":
    main()

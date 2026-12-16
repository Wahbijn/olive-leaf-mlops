"""Entraînement d'un modèle défini dans params.yaml (notebook, section 6).

Lancement (depuis la racine du projet) :
    python -m src.models.train --modele resnet50_baseline
    python -m src.models.train --modele efficientnet_b0_augfort

Sorties :
    models/<modele>.pt                         poids + métadonnées (format lu par predict.py)
    reports/classification/historique_<modele>.csv          courbes par époque
    run MLflow nommé <modele> (src/tracking/mlflow_utils.py : Databricks ou repli local mlruns/)
"""
import argparse
import time

import mlflow
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader, Dataset

from src.features.feature_extraction import ECART, MOYENNE, chemin_images_preparees, transformations
from src.models.architectures import creer_modele
from src.tracking.mlflow_utils import run
from src.utils import RACINE, charger_config, charger_params, fixer_graine


class OliveDataset(Dataset):
    """Images préparées (224x224, uint8) + étiquettes, lues dans images_224.npy.

    Le fichier est ouvert en mmap dans chaque worker (sous Windows, passer le tableau
    lui-même aux workers le recopierait entièrement en mémoire)."""

    def __init__(self, y, indices, transfo):
        self.y, self.indices, self.transfo = y, np.asarray(indices), transfo
        self.X = None

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, k):
        if self.X is None:
            self.X = np.load(chemin_images_preparees(), mmap_mode="r")
        i = self.indices[k]
        return self.transfo(np.array(self.X[i])), int(self.y[i])


def charger_donnees(classes):
    """Images préparées (images_224.npy) + manifeste du découpage (même ordre).

    Un seul découpage, par groupe de feuilles (src/data/make_split.py) : train / val / test."""
    config = charger_config()
    manifest = pd.read_csv(RACINE / config["donnees"]["manifeste"])
    X = np.load(chemin_images_preparees(), mmap_mode="r")
    assert len(X) == len(manifest), "images_224.npy ne correspond pas au manifeste : relancer la préparation"
    index = {c: i for i, c in enumerate(classes)}
    y = manifest["classe"].map(index)
    assert not y.isna().any(), "classe absente de configs/config.yaml > classes"
    y = y.to_numpy().astype(int)
    idx = {s: manifest.index[manifest["split"] == s].to_numpy() for s in ["train", "val", "test"]}
    return X, y, idx, manifest


@torch.no_grad()
def predire(modele, loader, appareil):
    modele.eval()
    vrais, probas = [], []
    for images, etiquettes in loader:
        # validation en fp32 : l'AMP fp16 a donné un F1 val figé (0.154) sur ResNet50
        sorties = modele(images.to(appareil))
        probas.append(torch.softmax(sorties.float(), dim=1).cpu())
        vrais.append(etiquettes)
    probas = torch.cat(probas).numpy()
    return torch.cat(vrais).numpy(), probas.argmax(1), probas


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--modele", required=True, help="clé de params.yaml > modeles")
    ap.add_argument("--sans-preentrainement", action="store_true",
                    help="poids aléatoires (tests rapides uniquement)")
    args = ap.parse_args()

    config, params = charger_config(), charger_params()
    if args.modele not in params["modeles"]:
        raise SystemExit(f"Modèle inconnu. Choix : {list(params['modeles'])}")
    p = params["modeles"][args.modele]
    ent = params["entrainement"]
    classes = config["classes"]
    taille = config["pretraitement"]["taille_image"]
    fixer_graine(params["decoupage"]["seed"])

    appareil = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Appareil : {appareil}" + (f" ({torch.cuda.get_device_name(0)})" if appareil == "cuda" else ""))

    X, y, idx, _ = charger_donnees(classes)
    jitter = params["augmentation"][f"color_jitter_{p['color_jitter']}"]
    transfo_train, transfo_eval = transformations(taille, jitter)
    nw = ent.get("num_workers", 2)
    lot = p.get("batch_size", ent["batch_size"])
    loaders = {
        "train": DataLoader(OliveDataset(y, idx["train"], transfo_train), batch_size=lot,
                            shuffle=True, num_workers=nw, persistent_workers=nw > 0),
        "val": DataLoader(OliveDataset(y, idx["val"], transfo_eval), batch_size=64,
                          num_workers=nw, persistent_workers=nw > 0),
    }
    print({s: len(v) for s, v in idx.items()})

    modele = creer_modele(p["architecture"], len(classes), pretrained=not args.sans_preentrainement).to(appareil)
    optimiseur = torch.optim.AdamW(modele.parameters(), lr=p["lr"])
    critere = nn.CrossEntropyLoss()
    scaler = torch.amp.GradScaler("cuda", enabled=(appareil == "cuda"))

    dossier_modeles = RACINE / "models"
    dossier_modeles.mkdir(exist_ok=True)
    chemin_modele = dossier_modeles / f"{args.modele}.pt"
    dossier_res = RACINE / config["resultats"]
    dossier_res.mkdir(exist_ok=True)

    meilleur_f1, attente, historique = -1.0, 0, []
    epochs = params.get("debug", {}).get("epochs") or p["epochs_max"]   # debug.epochs : smoke tests
    with run(args.modele, tags={"modele": args.modele, "etape": "entrainement"}):
        mlflow.log_params({
            "modele": args.modele,
            "architecture": p["architecture"],
            "lr": p["lr"],
            "epochs": epochs,
            "epochs_max": p["epochs_max"],
            "patience": p["patience"],
            "batch_size": lot,
            "taille_image": taille,
            "seed": params["decoupage"]["seed"],
            "color_jitter": p["color_jitter"],
        })
        for epoch in range(1, epochs + 1):
            debut = time.time()
            modele.train()
            somme_perte, bons, total = 0.0, 0, 0
            for images, etiquettes in loaders["train"]:
                images, etiquettes = images.to(appareil), etiquettes.to(appareil)
                optimiseur.zero_grad(set_to_none=True)
                with torch.autocast(device_type="cuda", enabled=(appareil == "cuda")):
                    sorties = modele(images)
                    perte = critere(sorties, etiquettes)
                if not torch.isfinite(perte):          # arrêt explicite plutôt qu'un entraînement silencieusement NaN
                    raise RuntimeError(f"Perte non finie (époque {epoch}) : réduire batch_size dans params.yaml")
                scaler.scale(perte).backward()
                scaler.step(optimiseur)
                scaler.update()
                somme_perte += perte.item() * len(etiquettes)
                bons += (sorties.argmax(1) == etiquettes).sum().item()
                total += len(etiquettes)

            y_val, p_val, _ = predire(modele, loaders["val"], appareil)
            ligne = {
                "epoch": epoch,
                "perte_train": somme_perte / total,
                "acc_train": bons / total,
                "acc_val": accuracy_score(y_val, p_val),
                "f1_val": f1_score(y_val, p_val, average="macro"),
            }
            historique.append(ligne)
            mlflow.log_metrics({k: float(v) for k, v in ligne.items() if k != "epoch"}, step=epoch)
            print(f"Époque {epoch:2d} | perte {ligne['perte_train']:.3f} | acc train {ligne['acc_train']:.3f} "
                  f"| acc val {ligne['acc_val']:.3f} | F1 val {ligne['f1_val']:.3f} | {time.time() - debut:.0f}s")

            if ligne["f1_val"] > meilleur_f1:
                meilleur_f1, attente = ligne["f1_val"], 0
                torch.save({
                    "state_dict": modele.state_dict(),
                    "architecture": p["architecture"],
                    "classes": classes,
                    "taille_entree": taille,
                    "moyenne": MOYENNE,
                    "ecart": ECART,
                    "modele": args.modele,
                    "epoch": epoch,
                    "meilleur_f1_val": meilleur_f1,
                }, chemin_modele)
                print("   -> meilleur modèle sauvegardé")
            else:
                attente += 1
                if attente >= p["patience"]:
                    print(f"Arrêt anticipé (pas d'amélioration depuis {p['patience']} époques)")
                    break

        chemin_hist = dossier_res / f"historique_{args.modele}.csv"
        pd.DataFrame(historique).to_csv(chemin_hist, index=False)
        mlflow.log_metrics({"meilleur_f1_val": float(meilleur_f1), "epochs_effectuees": len(historique)})
        mlflow.log_artifact(str(chemin_hist))
    print(f"\nMeilleur F1 validation ({args.modele}) : {meilleur_f1:.4f} -> {chemin_modele.relative_to(RACINE)}")


if __name__ == "__main__":
    main()

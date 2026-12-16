"""Évaluation des modèles : test propre, robustesse aux corruptions, seuils, drift, sélection, export.

Lancement (après src/models/train.py) :
    python -m src.models.evaluate

Pour chaque modèle de params.yaml présent dans models/ :
    - test propre : exactitude, F1 macro, rapport par classe, matrice de confusion
    - robustesse : F1 macro sur chaque corruption (params.yaml > robustesse), 3 sévérités
      -> robustesse_f1 = moyenne des F1 sur toutes les corruptions ; chute relative vs propre
    - coût : paramètres, taille du fichier, temps CPU par image
Sélection (params.yaml > selection, src/evaluation/selection.py) -> reports/classification/selection.json
Pour le modèle choisi :
    - tableau des seuils de confiance (test propre + test corrompu)
    - drift : luminosité et confiance, test propre vs test corrompu (KS)
    - export models/model_V1.pt + models/model_V1.onnx (ONNX vérifié)

Sorties : reports/classification/{comparaison_modeles.csv, robustesse.csv, robustesse.png,
          seuils_confiance.csv, drift_ks.png, matrices_confusion_test.png, metriques.json, selection.json}
          + run MLflow « evaluation » (src/tracking/mlflow_utils.py : Databricks ou repli local mlruns/)
"""
import argparse
import copy
import json
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image
from scipy.stats import ks_2samp
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

from src.evaluation.corruptions import corrompre_lot, plan
from src.evaluation.selection import choisir
from src.features.feature_extraction import ECART, MOYENNE, preparer_image
from src.models.architectures import creer_modele
from src.utils import RACINE, charger_config, charger_params, empreinte_fichier

SEUILS = [0.0, 0.6, 0.7, 0.8, 0.9]
MODELE_EXPORT = "model_V1"


# ---------------------------------------------------------------- inférence
def charger_modele(chemin, appareil):
    ckpt = torch.load(chemin, map_location="cpu", weights_only=False)
    m = creer_modele(ckpt["architecture"], len(ckpt["classes"]), pretrained=False)
    m.load_state_dict(ckpt["state_dict"])
    return m.to(appareil).eval(), ckpt


@torch.no_grad()
def probabilites(modele, images_224: np.ndarray, appareil: str, lot: int = 64) -> np.ndarray:
    """images_224 : (N, 224, 224, 3) uint8, déjà prétraitées (preparer_image). Renvoie (N, classes)."""
    moyenne = torch.tensor(MOYENNE).view(1, 3, 1, 1).to(appareil)
    ecart = torch.tensor(ECART).view(1, 3, 1, 1).to(appareil)
    sorties = []
    for debut in range(0, len(images_224), lot):
        x = torch.from_numpy(np.ascontiguousarray(images_224[debut:debut + lot])).to(appareil)
        x = x.permute(0, 3, 1, 2).float() / 255.0
        x = (x - moyenne) / ecart
        # fp32 à l'inférence : l'AMP fp16 (cuDNN, GTX 1650) produit des NaN, qui faussent argmax et KS
        logits = modele(x)
        sorties.append(torch.softmax(logits.float(), dim=1).cpu())
    probas = torch.cat(sorties).numpy()
    if not np.isfinite(probas).all():
        raise RuntimeError(f"Probabilités non finies : {int((~np.isfinite(probas)).sum())} valeurs")
    return probas


def temps_cpu_ms(modele, repetitions=10):
    m = copy.deepcopy(modele).cpu().eval()
    x = torch.randn(1, 3, 224, 224)
    with torch.no_grad():
        for _ in range(3):
            m(x)
        debut = time.time()
        for _ in range(repetitions):
            m(x)
    return (time.time() - debut) / repetitions * 1000


def exporter_onnx(modele, chemin):
    m = copy.deepcopy(modele).cpu().eval()
    x = torch.randn(1, 3, 224, 224)
    torch.onnx.export(m, x, str(chemin), input_names=["image"], output_names=["logits"],
                      dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}}, dynamo=False)
    import onnxruntime as ort
    lot = np.random.rand(2, 3, 224, 224).astype(np.float32)
    with torch.no_grad():
        ref = m(torch.from_numpy(lot)).numpy()
    sortie = ort.InferenceSession(str(chemin)).run(None, {"image": lot})[0]
    ecart = float(np.abs(ref - sortie).max())
    relatif = ecart / float(np.abs(ref).max())   # tolérance relative : les logits peuvent valoir ~400
    if relatif > 1e-4:
        raise RuntimeError(f"Export ONNX incohérent (écart max {ecart:.2e}, relatif {relatif:.2e})")
    return ecart


# ---------------------------------------------------------------- suivi MLflow
RAPPORTS_MLFLOW = ["comparaison_modeles.csv", "robustesse.csv", "robustesse.png", "seuils_confiance.csv",
                   "drift_ks.png", "matrices_confusion_test.png", "metriques.json", "selection.json"]


def journaliser_mlflow(dossier_res, disponibles, seuil, sel, comparaison_df, decision, final):
    """Un run MLflow « evaluation » : règle de sélection, métriques par modèle et du modèle choisi, rapports."""
    import mlflow

    from src.tracking.mlflow_utils import run

    with run("evaluation", tags={"etape": "evaluation", "modele_choisi": decision["choisi"],
                                 "donnees_md5": decision["donnees_md5"]}):
        mlflow.log_params({
            "seuil_confiance": seuil,
            "f1_min": sel["f1_min"],
            "budget_cpu_ms": sel["budget_cpu_ms"],
            "metrique_selection": sel["metrique"],
            "modeles_evalues": ",".join(disponibles),
            "modele_choisi": decision["choisi"],
        })
        for ligne in comparaison_df.to_dict("records"):
            nom = ligne["modele"]
            mlflow.log_metrics({
                f"f1_macro_{nom}": float(ligne["F1 macro"]),
                f"exactitude_{nom}": float(ligne["exactitude"]),
                f"robustesse_f1_{nom}": float(ligne["robustesse_f1"]),
                f"temps_cpu_ms_{nom}": float(ligne["temps CPU (ms/img)"]),
            })
        mlflow.log_metrics({k: float(v) for k, v in final.items()
                            if isinstance(v, (int, float)) and not isinstance(v, bool)})
        for nom in RAPPORTS_MLFLOW:
            if (dossier_res / nom).exists():
                mlflow.log_artifact(str(dossier_res / nom), artifact_path="rapports")


# ---------------------------------------------------------------- métriques
def metriques_classe(y, p, classes):
    return {
        "exactitude": float(accuracy_score(y, p)),
        "f1_macro": float(f1_score(y, p, average="macro", labels=list(range(len(classes))))),
        "rapport": classification_report(y, p, labels=list(range(len(classes))), target_names=classes,
                                         output_dict=True, zero_division=0),
        "confusion": confusion_matrix(y, p, labels=list(range(len(classes)))),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seuil", type=float, default=None,
                    help="seuil de confiance du modèle déployé (défaut : configs/config.yaml)")
    args = ap.parse_args()

    config, params = charger_config(), charger_params()
    classes = config["classes"]
    taille = config["pretraitement"]["taille_image"]
    seuil = args.seuil if args.seuil is not None else config["modele_deploye"]["seuil_confiance"]
    appareil = "cuda" if torch.cuda.is_available() else "cpu"
    dossier_res = RACINE / config["resultats"]
    dossier_res.mkdir(parents=True, exist_ok=True)
    rob = params["robustesse"]
    sel = params["selection"]

    # --- données de test : images d'origine (corruption) et images préparées (test propre)
    manifest = pd.read_csv(RACINE / config["donnees"]["manifeste"])
    X = np.load(RACINE / config["donnees"]["images_preparees"], mmap_mode="r")
    assert len(X) == len(manifest), "images_224.npy ne correspond pas au manifeste : relancer la préparation"
    test = manifest.index[manifest["split"] == "test"].to_numpy()
    index_classe = {c: i for i, c in enumerate(classes)}
    y_test = manifest.loc[test, "classe"].map(index_classe).to_numpy().astype(int)
    arr_propre = np.asarray(X[test])
    images_test = [Image.open(RACINE / manifest.loc[i, "chemin"]).convert("RGB") for i in test]

    # --- modèles disponibles
    disponibles = [n for n in params["modeles"] if (RACINE / "models" / f"{n}.pt").exists()]
    if not disponibles:
        raise SystemExit("Aucun modèle dans models/ : lancer d'abord src/models/train.py")
    modeles = {}
    for nom in disponibles:
        modele, ckpt = charger_modele(RACINE / "models" / f"{nom}.pt", appareil)
        modeles[nom] = {"modele": modele, "ckpt": ckpt}
    print(f"Modèles évalués : {disponibles} | appareil : {appareil} | test : {len(test)} images")

    # --- test propre
    probas = {nom: {"propre": probabilites(m["modele"], arr_propre, appareil)} for nom, m in modeles.items()}
    stats_propre = {nom: metriques_classe(y_test, probas[nom]["propre"].argmax(1), classes) for nom in modeles}

    # --- robustesse : chaque corruption est générée UNE fois, puis évaluée par tous les modèles
    lignes_rob = []
    lum_propre = arr_propre.mean(axis=(1, 2, 3))
    lum_corrompu = None
    for type_idx, (type_, sev_idx, valeur) in enumerate(plan(rob["corruptions"]), start=1):
        images_c = corrompre_lot(images_test, type_, sev_idx, valeur, rob["seed"], type_idx)
        arr = np.stack([preparer_image(c, taille) for c in images_c])
        if type_ == "luminosite_basse" and sev_idx == 3:
            lum_corrompu = arr.mean(axis=(1, 2, 3))
        for nom, m in modeles.items():
            p = probabilites(m["modele"], arr, appareil)
            probas[nom][f"{type_}:{sev_idx}"] = p
            lignes_rob.append({"modele": nom, "corruption": type_, "severite": sev_idx, "valeur": valeur,
                               "f1_macro": f1_score(y_test, p.argmax(1), average="macro",
                                                    labels=list(range(len(classes)))),
                               "exactitude": accuracy_score(y_test, p.argmax(1))})
        print(f"  corruption {type_} sévérité {sev_idx} ({valeur}) évaluée")
    robustesse = pd.DataFrame(lignes_rob)
    robustesse.round(4).to_csv(dossier_res / "robustesse.csv", index=False)

    # --- synthèse par modèle + sélection
    comparaison, candidats = [], []
    for nom, m in modeles.items():
        f1_clean = stats_propre[nom]["f1_macro"]
        rob_f1 = float(robustesse.loc[robustesse["modele"] == nom, "f1_macro"].mean())
        cpu = temps_cpu_ms(m["modele"])
        ligne = {
            "modele": nom,
            "exactitude": stats_propre[nom]["exactitude"],
            "F1 macro": f1_clean,
            "robustesse_f1": rob_f1,
            "chute_relative_pct": 100 * (f1_clean - rob_f1) / max(f1_clean, 1e-9),
            "paramètres (M)": sum(p.numel() for p in m["modele"].parameters()) / 1e6,
            "taille fichier (Mo)": (RACINE / "models" / f"{nom}.pt").stat().st_size / 1e6,
            "temps CPU (ms/img)": cpu,
        }
        comparaison.append(ligne)
        candidats.append({"nom": nom, "f1_clean": f1_clean, "robustesse_f1": rob_f1,
                          "temps_cpu_ms": cpu})
    comparaison_df = pd.DataFrame(comparaison)
    comparaison_df.round(4).to_csv(dossier_res / "comparaison_modeles.csv", index=False)
    print(comparaison_df.round(3).to_string(index=False))

    decision = choisir(candidats, sel["f1_min"], sel["budget_cpu_ms"], sel["metrique"])
    decision["donnees_md5"] = empreinte_fichier(RACINE / config["donnees"]["manifeste"])[:12]
    (dossier_res / "selection.json").write_text(json.dumps(decision, indent=2, ensure_ascii=False), encoding="utf-8")
    choisi = decision["choisi"]
    print(f"\nModèle choisi : {choisi} — {decision['raison']}")

    # --- courbe de robustesse (F1 moyenne par sévérité)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for nom in modeles:
        sous = robustesse[robustesse["modele"] == nom].groupby("severite")["f1_macro"].mean()
        courbe = [stats_propre[nom]["f1_macro"]] + sous.tolist()
        ax.plot([0, 1, 2, 3], courbe, marker="o", label=nom)
    ax.set_xticks([0, 1, 2, 3])
    ax.set_xticklabels(["propre", "sévérité 1", "sévérité 2", "sévérité 3"])
    ax.set_ylabel("F1 macro (moyenne des corruptions)")
    ax.set_title("Robustesse aux corruptions — test")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(dossier_res / "robustesse.png", dpi=150)
    plt.close(fig)

    # --- matrices de confusion (test propre)
    fig, axes = plt.subplots(1, len(modeles), figsize=(4.5 * len(modeles), 4.2), squeeze=False)
    for ax, nom in zip(axes[0], modeles):
        cm = stats_propre[nom]["confusion"]
        ax.imshow(cm, cmap="Blues")
        ax.set_xticks(range(len(classes)), classes, rotation=45, fontsize=7)
        ax.set_yticks(range(len(classes)), classes, fontsize=7)
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=7)
        ax.set_title(nom, fontsize=9)
    fig.tight_layout()
    fig.savefig(dossier_res / "matrices_confusion_test.png", dpi=150)
    plt.close(fig)

    # --- seuils de confiance et drift : sur le modèle choisi, test propre + test corrompu
    p_propre = probas[choisi]["propre"]
    p_corr = np.concatenate([v for k, v in probas[choisi].items() if k != "propre"])
    y_corr = np.tile(y_test, len(probas[choisi]) - 1)
    conf_p, conf_c = p_propre.max(1), p_corr.max(1)
    lignes_seuils = []
    for s in SEUILS:
        gp, gc = conf_p >= s, conf_c >= s
        lignes_seuils.append({
            "seuil": s,
            "% test propre rejeté": 100 * (1 - gp.mean()),
            "exactitude propre (gardées)": accuracy_score(y_test[gp], p_propre.argmax(1)[gp]) if gp.any() else np.nan,
            "% test corrompu rejeté": 100 * (1 - gc.mean()),
            "exactitude corrompu (gardées)": accuracy_score(y_corr[gc], p_corr.argmax(1)[gc]) if gc.any() else np.nan,
        })
    pd.DataFrame(lignes_seuils).round(3).to_csv(dossier_res / "seuils_confiance.csv", index=False)

    ks_lum = ks_2samp(lum_propre, lum_corrompu) if lum_corrompu is not None else None
    ks_conf = ks_2samp(conf_p, conf_c)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    paires = [(axes[0], (lum_propre, lum_corrompu), "Luminosité moyenne"
               + (f" (KS D={ks_lum.statistic:.2f})" if ks_lum else "")),
              (axes[1], (conf_p, conf_c), f"Confiance {choisi} (KS D={ks_conf.statistic:.2f})")]
    for ax, (a, b), titre in paires:
        ax.hist(a, bins=30, alpha=0.6, density=True, label="test propre")
        ax.hist(b, bins=30, alpha=0.6, density=True, label="test corrompu (luminosité basse, sév. 3)"
                if ax is axes[0] else "test corrompu (toutes corruptions)")
        ax.set_title(titre)
        ax.legend(fontsize=8)
    plt.suptitle("Détection de drift : test propre vs test corrompu")
    plt.tight_layout()
    plt.savefig(dossier_res / "drift_ks.png", dpi=150)
    plt.close()

    # --- export du modèle choisi (format lu par predict.py)
    ckpt = modeles[choisi]["ckpt"]
    garde = conf_p >= seuil
    final = {
        "modele": choisi,
        "f1_macro_test_propre": round(stats_propre[choisi]["f1_macro"], 4),
        "exactitude_test_propre": round(stats_propre[choisi]["exactitude"], 4),
        "robustesse_f1": round(float(comparaison_df.set_index("modele").loc[choisi, "robustesse_f1"]), 4),
        "seuil_confiance": seuil,
        "rejet_test_propre_pct": round(100 * (1 - garde.mean()), 2),
        "ks_luminosite_D": round(float(ks_lum.statistic), 4) if ks_lum else None,
        "ks_confiance_D": round(float(ks_conf.statistic), 4),
        "selection": decision,
    }
    (dossier_res / "metriques.json").write_text(json.dumps(final, indent=2, ensure_ascii=False), encoding="utf-8")

    ckpt_prod = {k: ckpt[k] for k in ["state_dict", "architecture", "classes", "taille_entree", "moyenne", "ecart"]}
    ckpt_prod.update({
        "seuil_confiance": seuil,
        "metriques": {"f1_macro_test_propre": final["f1_macro_test_propre"],
                      "robustesse_f1": final["robustesse_f1"]},
        "source": choisi,
    })
    torch.save(ckpt_prod, RACINE / config["modele_deploye"]["pytorch"])
    ecart = exporter_onnx(modeles[choisi]["modele"], RACINE / config["modele_deploye"]["onnx"])

    print(f"\nOK {choisi} exporté -> models/model_V1.pt + model_V1.onnx (écart ONNX {ecart:.1e})")
    print(json.dumps(final, indent=2, ensure_ascii=False))

    journaliser_mlflow(dossier_res, disponibles, seuil, sel, comparaison_df, decision, final)


if __name__ == "__main__":
    main()

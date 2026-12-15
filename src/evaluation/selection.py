"""Règle de choix du modèle déployé (params.yaml > selection).

Règle : parmi les modèles qui respectent les contraintes
    F1 macro sur le test propre >= f1_min   ET   temps CPU par image <= budget_cpu_ms,
on prend celui qui maximise la robustesse (F1 macro moyenne sur les corruptions).
Si aucun modèle n'est éligible, repli sur la meilleure F1 propre, avec la raison écrite.
"""


def choisir(candidats: list[dict], f1_min: float, budget_cpu_ms: float,
            metrique: str = "robustesse_f1") -> dict:
    """candidats : dicts avec au moins nom, f1_clean, temps_cpu_ms et `metrique`.

    Renvoie un dict sérialisable (selection.json) : choisi, raison, eligibles, rejetes."""
    rejetes, eligibles = {}, []
    for c in candidats:
        raisons = []
        if c["f1_clean"] < f1_min:
            raisons.append(f"F1 propre {c['f1_clean']:.3f} < {f1_min}")
        if c["temps_cpu_ms"] > budget_cpu_ms:
            raisons.append(f"CPU {c['temps_cpu_ms']:.1f} ms > {budget_cpu_ms} ms")
        if raisons:
            rejetes[c["nom"]] = "; ".join(raisons)
        else:
            eligibles.append(c)

    if eligibles:
        meilleur = max(eligibles, key=lambda c: (c[metrique], c["f1_clean"]))
        raison = (f"maximise {metrique} ({meilleur[metrique]:.4f}) parmi les modèles avec "
                  f"F1 propre >= {f1_min} et CPU <= {budget_cpu_ms} ms")
    else:
        meilleur = max(candidats, key=lambda c: c["f1_clean"])
        raison = (f"aucun modèle ne respecte les contraintes (F1 >= {f1_min}, CPU <= {budget_cpu_ms} ms) : "
                  "repli sur la meilleure F1 propre")
    return {
        "choisi": meilleur["nom"],
        "metrique": metrique,
        "raison": raison,
        "contraintes": {"f1_min": f1_min, "budget_cpu_ms": budget_cpu_ms},
        "eligibles": [c["nom"] for c in eligibles],
        "rejetes": rejetes,
    }

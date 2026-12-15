"""Règle de sélection du modèle (src/evaluation/selection.py)."""
from src.evaluation.selection import choisir

CANDIDATS = [
    {"nom": "resnet50", "f1_clean": 0.97, "robustesse_f1": 0.80, "temps_cpu_ms": 80.0},
    {"nom": "effnet", "f1_clean": 0.96, "robustesse_f1": 0.90, "temps_cpu_ms": 30.0},
    {"nom": "swin", "f1_clean": 0.94, "robustesse_f1": 0.95, "temps_cpu_ms": 60.0},   # sous f1_min
    {"nom": "convnext", "f1_clean": 0.98, "robustesse_f1": 0.93, "temps_cpu_ms": 200.0},  # trop lent
]


def test_maximise_la_robustesse_parmi_les_eligibles():
    d = choisir(CANDIDATS, f1_min=0.95, budget_cpu_ms=150, metrique="robustesse_f1")
    assert d["choisi"] == "effnet"
    assert d["eligibles"] == ["resnet50", "effnet"]
    assert "swin" in d["rejetes"] and "F1 propre" in d["rejetes"]["swin"]
    assert "CPU" in d["rejetes"]["convnext"]


def test_repli_si_aucun_eligible():
    d = choisir(CANDIDATS, f1_min=0.999, budget_cpu_ms=150, metrique="robustesse_f1")
    assert d["choisi"] == "convnext"          # meilleure F1 propre
    assert d["eligibles"] == []
    assert "repli" in d["raison"]


def test_egalite_departagee_par_la_f1_propre():
    c = [{"nom": "a", "f1_clean": 0.96, "robustesse_f1": 0.9, "temps_cpu_ms": 10},
         {"nom": "b", "f1_clean": 0.97, "robustesse_f1": 0.9, "temps_cpu_ms": 10}]
    assert choisir(c, 0.95, 100)["choisi"] == "b"

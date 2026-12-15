"""Validation croisée : plis par groupes (pas de fuite entre plis) et résumé. Données synthétiques."""
import numpy as np
import pytest

from src.models.cross_validation import plis, resume


def donnees_synthetiques(n_groupes=30, taille=4, seed=0):
    rng = np.random.default_rng(seed)
    groupes = np.repeat(np.arange(n_groupes), taille)
    classe_par_groupe = rng.integers(0, 3, n_groupes)
    y = classe_par_groupe[groupes]
    return y, groupes


@pytest.mark.parametrize("k", [3, 5])
def test_chaque_index_une_seule_fois_en_validation(k):
    y, groupes = donnees_synthetiques()
    vus = np.concatenate([va for _, va in plis(y, groupes, k, graine=42)])
    assert sorted(vus.tolist()) == list(range(len(y)))


def test_aucun_groupe_coupe_entre_train_et_validation():
    y, groupes = donnees_synthetiques()
    for tr, va in plis(y, groupes, 5, graine=42):
        assert not set(groupes[tr]) & set(groupes[va])


def test_classes_representees_dans_chaque_pli():
    y, groupes = donnees_synthetiques()
    for _, va in plis(y, groupes, 5, graine=42):
        assert set(np.unique(y[va])) == {0, 1, 2}


def test_resume_moyenne_et_ecart():
    r = resume([0.90, 0.94, 0.98], [0.91, 0.95, 0.99])
    assert r["f1_moyenne"] == pytest.approx(0.94)
    assert r["f1_ecart"] == pytest.approx(0.04)
    assert r["exactitude_moyenne"] == pytest.approx(0.95)


def test_resume_un_seul_pli_sans_ecart():
    assert resume([0.9], [0.9])["f1_ecart"] == 0.0

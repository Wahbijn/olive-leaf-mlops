"""Corruptions de robustesse : déterminisme, forme, et effet croissant avec la sévérité."""
import numpy as np
import pytest
from PIL import Image

from src.evaluation.corruptions import appliquer, generateur_pour, plan
from src.utils import charger_params

TYPES = list(charger_params()["robustesse"]["corruptions"])


@pytest.fixture
def photo():
    rng = np.random.default_rng(0)
    return Image.fromarray(rng.integers(40, 220, (120, 160, 3), dtype=np.uint8))


@pytest.mark.parametrize("type_", TYPES)
def test_deterministe_a_graine_fixee(photo, type_):
    valeur = charger_params()["robustesse"]["corruptions"][type_][1]
    a = appliquer(photo, type_, valeur, generateur_pour(42, 1, 2, 7))
    b = appliquer(photo, type_, valeur, generateur_pour(42, 1, 2, 7))
    assert np.array_equal(np.asarray(a), np.asarray(b))


@pytest.mark.parametrize("type_", TYPES)
def test_forme_et_mode_conserves(photo, type_):
    valeur = charger_params()["robustesse"]["corruptions"][type_][0]
    sortie = appliquer(photo, type_, valeur, generateur_pour(42, 1, 1, 0))
    assert sortie.mode == "RGB" and sortie.size == photo.size


def test_luminosite_basse_assombrit_et_plus_severe_encore_plus(photo):
    base = np.asarray(photo).mean()
    faible = np.asarray(appliquer(photo, "luminosite_basse", 0.7, generateur_pour(0, 1, 1, 0))).mean()
    forte = np.asarray(appliquer(photo, "luminosite_basse", 0.3, generateur_pour(0, 1, 3, 0))).mean()
    assert forte < faible < base


def test_flou_reduit_le_contraste_local(photo):
    def arr(im):
        return np.abs(np.diff(np.asarray(im).astype(float), axis=1)).mean()

    assert arr(appliquer(photo, "flou_gaussien", 3.0, generateur_pour(0, 3, 3, 0))) < arr(photo)


def test_plan_donne_trois_severites_par_type():
    corruptions = {"luminosite_basse": [0.7, 0.5, 0.3], "flou_gaussien": [1.0, 2.0, 3.0]}
    p = plan(corruptions)
    assert [x[:2] for x in p] == [("luminosite_basse", 1), ("luminosite_basse", 2), ("luminosite_basse", 3),
                                  ("flou_gaussien", 1), ("flou_gaussien", 2), ("flou_gaussien", 3)]

"""Découpage unique : une feuille (groupe) n'apparaît jamais dans deux splits.

Les tests utilisent le manifeste produit par src/data/make_split.py ;
ils sont ignorés proprement si ce fichier n'existe pas encore."""

import pandas as pd
import pytest

from src.utils import RACINE, charger_config

MANIFESTE = RACINE / charger_config()["donnees"]["manifeste"]

needs_manifest = pytest.mark.skipif(not MANIFESTE.exists(), reason="manifeste absent (python -m src.data.make_split)")


@pytest.fixture(scope="module")
def manifeste():
    return pd.read_csv(MANIFESTE)


@needs_manifest
def test_un_seul_split_par_groupe(manifeste):
    """Toutes les images d'une même feuille (groupe) sont dans UN seul split."""
    par_groupe = manifeste.groupby("groupe")["split"].nunique()
    assert (par_groupe == 1).all()


@needs_manifest
def test_seulement_uguz_et_trois_splits(manifeste):
    assert set(manifeste["source"]) == {"dataset"}
    assert set(manifeste["split"]) == {"train", "val", "test"}
    assert set(manifeste["classe"]) <= set(charger_config()["classes"])


@needs_manifest
def test_zeytin_retire_du_projet():
    assert "zeytin" not in str(charger_config()).lower()


@needs_manifest
def test_images_preparees_alignees_sur_le_manifeste(manifeste):
    """images_224.npy suit l'ordre du manifeste : même nombre de lignes."""
    import numpy as np
    chemin = RACINE / charger_config()["donnees"]["images_preparees"]
    if not chemin.exists():
        pytest.skip("images préparées absentes (python -m src.features.feature_extraction)")
    assert len(np.load(chemin, mmap_mode="r")) == len(manifeste)

"""Tests du prétraitement et des architectures (lancement : pytest)."""
import numpy as np
import pytest
import torch
from PIL import Image

from src.features.feature_extraction import preparer_image, transformations
from src.models.architectures import ARCHITECTURES, couche_gradcam, creer_modele, sortie_en_bchw


def test_preparer_image_carre_et_taille():
    img = Image.new("RGB", (800, 600), (200, 200, 200))
    a = preparer_image(img, 224)
    assert a.shape == (224, 224, 3) and a.dtype == np.uint8
    # le padding reprend la couleur du fond (bandes haut/bas d'une image paysage)
    assert tuple(a[0, 112]) == (200, 200, 200)


def test_preparer_image_accepte_niveaux_de_gris_et_rgba():
    for mode in ("L", "RGBA"):
        assert preparer_image(Image.new(mode, (300, 500)), 224).shape == (224, 224, 3)


def test_transformations_sortie_normalisee():
    train, evaluation = transformations(224)
    x = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
    for t in (train, evaluation):
        y = t(x)
        assert tuple(y.shape) == (3, 224, 224)


@pytest.mark.parametrize("architecture", list(ARCHITECTURES))
def test_architectures_trois_sorties(architecture):
    m = creer_modele(architecture, 3, pretrained=False).eval()
    with torch.no_grad():
        assert tuple(m(torch.zeros(1, 3, 224, 224)).shape) == (1, 3)


@pytest.mark.parametrize("architecture", list(ARCHITECTURES))
def test_gradcam_couche_et_format_bchw(architecture):
    """Grad-CAM : la couche existe et son activation se ramène en (B, C, H, W)."""
    m = creer_modele(architecture, 3, pretrained=False).eval()
    capture = {}
    couche_gradcam(m, architecture).register_forward_hook(lambda mod, e, s: capture.setdefault("s", s))
    with torch.no_grad():
        m(torch.zeros(1, 3, 224, 224))
    bchw = sortie_en_bchw(capture["s"], architecture)
    assert bchw.dim() == 4 and bchw.shape[0] == 1 and bchw.shape[1] > 1   # channels en 2e position
    assert bchw.shape[2] == bchw.shape[3]                                   # carte spatiale carrée

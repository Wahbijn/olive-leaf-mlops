"""Corruptions déterministes des images de test (robustesse), remplace l'ancien test externe.

Chaque corruption prend une valeur de sévérité lue dans params.yaml > robustesse > corruptions
(trois valeurs par type, de la plus faible à la plus forte). L'aléa (rotation, couleur de fond,
signe du décalage de couleurs) est tiré dans un générateur seedé par
(graine, type, sévérité, image) : deux exécutions donnent exactement les mêmes images.
"""
import io

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter


def generateur_pour(graine: int, type_idx: int, sev_idx: int, image_idx: int) -> np.random.Generator:
    return np.random.default_rng([graine, type_idx, sev_idx, image_idx])


def appliquer(img: Image.Image, type_: str, valeur: float, rng: np.random.Generator) -> Image.Image:
    """Applique UNE corruption d'intensité `valeur` à une image PIL (renvoie une image RGB)."""
    img = img.convert("RGB")
    if type_ == "luminosite_basse" or type_ == "luminosite_haute":
        return ImageEnhance.Brightness(img).enhance(float(valeur))
    if type_ == "flou_gaussien":
        return img.filter(ImageFilter.GaussianBlur(radius=float(valeur)))
    if type_ == "bruit_gaussien":
        arr = np.asarray(img).astype(np.float32)
        arr = arr + rng.normal(0.0, float(valeur), size=arr.shape)
        return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    if type_ == "compression_jpeg":
        tampon = io.BytesIO()
        img.save(tampon, format="JPEG", quality=int(valeur))
        tampon.seek(0)
        return Image.open(tampon).convert("RGB")
    if type_ == "balance_couleurs":
        signes = rng.choice([-1.0, 1.0], size=3)
        facteurs = 1.0 + float(valeur) * signes                    # décalage par canal (balance des blancs)
        arr = np.asarray(img).astype(np.float32) * facteurs.astype(np.float32)
        return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    if type_ == "rotation_fond":
        angle = float(valeur) * rng.choice([-1.0, 1.0])
        fond = tuple(int(v) for v in rng.integers(0, 256, size=3))    # fond remplacé par une couleur aléatoire
        return img.rotate(angle, resample=Image.BILINEAR, fillcolor=fond)
    raise ValueError(f"Corruption inconnue : {type_}")


def plan(corruptions: dict) -> list[tuple[str, int, float]]:
    """Liste ordonnée (type, indice de sévérité 1..3, valeur) à partir de params.yaml > robustesse."""
    sorties = []
    for type_, valeurs in corruptions.items():
        for sev_idx, valeur in enumerate(valeurs, start=1):
            sorties.append((type_, sev_idx, float(valeur)))
    return sorties


def corrompre_lot(imgs: list[Image.Image], type_: str, sev_idx: int, valeur: float, graine: int,
                  type_idx: int) -> list[Image.Image]:
    """Corrompt toute une liste d'images de façon déterministe (indice d'image dans la graine)."""
    return [appliquer(img, type_, valeur, generateur_pour(graine, type_idx, sev_idx, i))
            for i, img in enumerate(imgs)]

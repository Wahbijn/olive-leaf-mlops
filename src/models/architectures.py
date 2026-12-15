"""Création des modèles (même tête de classification que dans le notebook,
pour rester compatible avec models/model_V1.pt déjà entraîné).

Architectures : resnet50, efficientnet_b0, convnext_tiny, swin_t (poids ImageNet torchvision)."""
import torch
import torch.nn as nn
from torchvision import models

ARCHITECTURES = ("resnet50", "efficientnet_b0", "convnext_tiny", "swin_t")


def creer_modele(architecture: str, nb_classes: int = 3, pretrained: bool = True) -> nn.Module:
    poids = pretrained
    if architecture == "resnet50":
        m = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2 if poids else None)
        m.fc = nn.Linear(m.fc.in_features, nb_classes)
    elif architecture == "efficientnet_b0":
        m = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1 if poids else None)
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, nb_classes)
    elif architecture == "convnext_tiny":
        m = models.convnext_tiny(weights=models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1 if poids else None)
        m.classifier[2] = nn.Linear(m.classifier[2].in_features, nb_classes)   # LayerNorm2d, Flatten, Linear
    elif architecture == "swin_t":
        m = models.swin_t(weights=models.Swin_T_Weights.IMAGENET1K_V1 if poids else None)
        m.head = nn.Linear(m.head.in_features, nb_classes)
    else:
        raise ValueError(f"Architecture inconnue : {architecture}")
    return m


def couche_gradcam(modele: nn.Module, architecture: str) -> nn.Module:
    """Dernière couche convolutive (ou bloc de jetons pour Swin), utilisée par Grad-CAM."""
    if architecture == "resnet50":
        return modele.layer4[-1]
    if architecture == "efficientnet_b0":
        return modele.features[-1]
    if architecture == "convnext_tiny":
        return modele.features[-1]
    if architecture == "swin_t":
        return modele.features[-1]
    raise ValueError(f"Architecture inconnue : {architecture}")


def sortie_en_bchw(tenseur: torch.Tensor, architecture: str) -> torch.Tensor:
    """Ramène une activation de Grad-CAM au format (B, C, H, W).

    Swin renvoie des jetons en (B, H, W, C) : on permute les axes. Les autres
    architectures sont déjà en (B, C, H, W)."""
    if architecture == "swin_t":
        return tenseur.permute(0, 3, 1, 2)
    return tenseur

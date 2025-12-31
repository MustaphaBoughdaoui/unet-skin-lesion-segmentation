"""
Fonctions utilitaires pour le projet
- Métriques (Dice, IoU)
- Visualisation
- Sauvegarde/chargement de modèles
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import os


# ==================== MÉTRIQUES ====================

def dice_coefficient(pred, target, smooth=1e-6):
    """
    Calcule le coefficient de Dice entre prédiction et vérité terrain
    
    Args:
        pred: Tensor de prédictions (B, 1, H, W) entre 0 et 1
        target: Tensor de masques réels (B, 1, H, W) binaires
        smooth: Terme de lissage pour éviter division par zéro
        
    Returns:
        dice: Score Dice moyen sur le batch
    """
    pred = (pred > 0.5).float()
    
    # Aplatir les tenseurs
    pred_flat = pred.view(-1)
    target_flat = target.view(-1)
    
    # Intersection et union
    intersection = (pred_flat * target_flat).sum()
    
    # Formule du Dice: 2 * |A ∩ B| / (|A| + |B|)
    dice = (2. * intersection + smooth) / (pred_flat.sum() + target_flat.sum() + smooth)
    
    return dice.item()


def iou_score(pred, target, smooth=1e-6):
    """
    Calcule l'IoU (Intersection over Union) / Jaccard Index
    
    Args:
        pred: Tensor de prédictions (B, 1, H, W) entre 0 et 1
        target: Tensor de masques réels (B, 1, H, W) binaires
        smooth: Terme de lissage
        
    Returns:
        iou: Score IoU moyen
    """
    pred = (pred > 0.5).float()
    
    # Aplatir
    pred_flat = pred.view(-1)
    target_flat = target.view(-1)
    
    # Intersection et union
    intersection = (pred_flat * target_flat).sum()
    union = pred_flat.sum() + target_flat.sum() - intersection
    
    # Formule IoU: |A ∩ B| / |A ∪ B|
    iou = (intersection + smooth) / (union + smooth)
    
    return iou.item()


# ==================== LOSS FUNCTIONS ====================

class DiceLoss(torch.nn.Module):
    """
    Dice Loss pour la segmentation
    Loss = 1 - Dice Coefficient
    """
    def __init__(self, smooth=1e-6):
        super(DiceLoss, self).__init__()
        self.smooth = smooth
        
    def forward(self, pred, target):
        """
        Args:
            pred: Prédictions (B, 1, H, W) après sigmoid
            target: Vérité terrain (B, 1, H, W) binaire
        """
        # Aplatir
        pred_flat = pred.view(-1)
        target_flat = target.view(-1)
        
        # Intersection
        intersection = (pred_flat * target_flat).sum()
        
        # Dice
        dice = (2. * intersection + self.smooth) / (
            pred_flat.sum() + target_flat.sum() + self.smooth
        )
        
        # Loss = 1 - Dice
        return 1 - dice


class DiceBCELoss(torch.nn.Module):
    """
    Combinaison de Dice Loss et Binary Cross Entropy
    Loss = Dice Loss + BCE Loss
    """
    def __init__(self, smooth=1e-6, dice_weight=0.5, bce_weight=0.5):
        super(DiceBCELoss, self).__init__()
        self.smooth = smooth
        self.dice_weight = dice_weight
        self.bce_weight = bce_weight
        self.bce = torch.nn.BCELoss()
        
    def forward(self, pred, target):
        # Dice Loss
        pred_flat = pred.view(-1)
        target_flat = target.view(-1)
        intersection = (pred_flat * target_flat).sum()
        dice_loss = 1 - (2. * intersection + self.smooth) / (
            pred_flat.sum() + target_flat.sum() + self.smooth
        )
        
        # BCE Loss
        bce_loss = self.bce(pred, target)
        
        # Combinaison
        return self.dice_weight * dice_loss + self.bce_weight * bce_loss


# ==================== VISUALISATION ====================

def visualize_predictions(images, masks, predictions, num_samples=4, save_path=None):
    """
    Affiche les 4 meilleures prédictions (Dice score le plus élevé)
    
    Args:
        images: Batch d'images (B, 3, H, W) normalisées
        masks: Batch de masques réels (B, 1, H, W)
        predictions: Batch de prédictions (B, 1, H, W) APRÈS sigmoid
        num_samples: Nombre d'exemples à afficher (fixé à 4)
        save_path: Chemin pour sauvegarder l'image (optionnel)
    """
    # Binariser les prédictions pour calculer le Dice
    pred_binary = (predictions > 0.5).float()
    
    # Calculer le Dice score pour chaque exemple
    batch_size = images.size(0)
    dice_scores = []
    
    for i in range(batch_size):
        pred = pred_binary[i]
        mask = masks[i]
        dice = dice_coefficient(pred.unsqueeze(0), mask.unsqueeze(0))
        dice_scores.append((i, dice))
    
    # Trier par Dice décroissant et prendre les 4 meilleurs
    dice_scores.sort(key=lambda x: x[1], reverse=True)
    best_indices = [idx for idx, _ in dice_scores[:4]]
    
    # Dénormaliser les images (MEAN et STD de config.py)
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    
    # Créer figure avec espacement amélioré
    fig, axes = plt.subplots(4, 3, figsize=(15, 18))
    fig.subplots_adjust(hspace=0.4, wspace=0.3)
    
    for row, idx in enumerate(best_indices):
        # Dénormaliser l'image
        img = images[idx].cpu() * std + mean
        img = img.permute(1, 2, 0).numpy()
        img = np.clip(img, 0, 1)
        
        # Masque réel
        mask = masks[idx, 0].cpu().numpy()
        
        # Prédiction binarisée (celle utilisée pour le Dice)
        pred = pred_binary[idx, 0].cpu().numpy()
        
        # Dice pour cet exemple
        dice = dice_scores[row][1]
        
        # Affichage avec titres plus petits et espacés
        axes[row, 0].imshow(img)
        axes[row, 0].set_title("Image Originale", fontsize=14, pad=12)
        axes[row, 0].axis('off')
        
        axes[row, 1].imshow(mask, cmap='gray', vmin=0, vmax=1)
        axes[row, 1].set_title("Masque Réel", fontsize=14, pad=12)
        axes[row, 1].axis('off')
        
        axes[row, 2].imshow(pred, cmap='gray', vmin=0, vmax=1)
        axes[row, 2].set_title(f"Masque Prédit\nDice: {dice:.4f}", fontsize=14, pad=12)
        axes[row, 2].axis('off')
    
    # Titre général neutre
    fig.suptitle('Exemples de Prédictions du Modèle U-Net', fontsize=18, y=0.995, weight='bold')
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Visualisation sauvegardée: {save_path}")
    
    plt.show()


def plot_training_history(train_losses, val_losses, val_dices, save_path=None):
    """
    Affiche les courbes d'entraînement
    
    Args:
        train_losses: Liste des pertes d'entraînement par époque
        val_losses: Liste des pertes de validation par époque
        val_dices: Liste des scores Dice de validation par époque
        save_path: Chemin pour sauvegarder l'image
    """
    epochs = range(1, len(train_losses) + 1)
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    # Graphique des pertes
    ax1.plot(epochs, train_losses, 'b-', label='Train Loss', linewidth=2)
    ax1.plot(epochs, val_losses, 'r-', label='Val Loss', linewidth=2)
    ax1.set_xlabel('Époque', fontsize=12)
    ax1.set_ylabel('Loss', fontsize=12)
    ax1.set_title('Courbes de Loss', fontsize=14, fontweight='bold')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Graphique du Dice
    ax2.plot(epochs, val_dices, 'g-', label='Val Dice', linewidth=2)
    ax2.set_xlabel('Époque', fontsize=12)
    ax2.set_ylabel('Dice Coefficient', fontsize=12)
    ax2.set_title('Score Dice sur Validation', fontsize=14, fontweight='bold')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Courbes sauvegardées: {save_path}")
    
    plt.show()


# ==================== SAUVEGARDE / CHARGEMENT ====================

def save_checkpoint(model, optimizer, epoch, best_dice, filepath):
    """
    Sauvegarde un checkpoint du modèle
    
    Args:
        model: Modèle PyTorch
        optimizer: Optimiseur
        epoch: Numéro d'époque actuel
        best_dice: Meilleur score Dice obtenu
        filepath: Chemin de sauvegarde
    """
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'best_dice': best_dice,
    }
    torch.save(checkpoint, filepath)
    print(f"Checkpoint sauvegardé: {filepath}")


def load_checkpoint(model, optimizer, filepath, device):
    """
    Charge un checkpoint du modèle
    
    Args:
        model: Modèle PyTorch
        optimizer: Optimiseur
        filepath: Chemin du checkpoint
        device: Device (cuda/cpu)
        
    Returns:
        epoch: Époque de reprise
        best_dice: Meilleur Dice sauvegardé
    """
    checkpoint = torch.load(filepath, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    epoch = checkpoint['epoch']
    best_dice = checkpoint['best_dice']
    
    print(f"Checkpoint chargé depuis: {filepath}")
    print(f"Reprise à l'époque {epoch}, meilleur Dice: {best_dice:.4f}")
    
    return epoch, best_dice


# ==================== SEED POUR REPRODUCTIBILITÉ ====================

def set_seed(seed=42):
    """
    Fixe les seeds pour reproductibilité
    
    Args:
        seed: Valeur du seed
    """
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    print(f"Seed fixé à {seed} pour reproductibilité")

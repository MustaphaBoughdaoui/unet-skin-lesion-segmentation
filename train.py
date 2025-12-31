"""
SCRIPT D'ENTRAÎNEMENT U-NET
============================
Segmentation de lésions cutanées avec U-Net
Dataset: ISIC 2017
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.cuda.amp import autocast, GradScaler
import torch.backends.cudnn as cudnn
from tqdm import tqdm
import os
import numpy as np

from models.unet import UNet
from datasets.dataset import get_loaders
from utils import (
    DiceLoss, 
    dice_coefficient, 
    iou_score,
    save_checkpoint,
    visualize_predictions,
    plot_training_history
)
import config

# Optimisations CUDA
torch.backends.cudnn.benchmark = True
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

print("\n" + "="*70)
print("🚀 ENTRAÎNEMENT U-NET")
print("="*70)


def train_one_epoch(model, loader, optimizer, loss_fn, device, scaler):
    """Entraîne le modèle pendant une époque"""
    model.train()
    epoch_loss = 0.0
    
    loop = tqdm(loader, desc="Training")
    
    for images, masks in loop:
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)
        
        optimizer.zero_grad(set_to_none=True)
        
        # Mixed Precision Training
        with autocast():
            predictions = model(images)
            loss = loss_fn(predictions, masks)
        
        # Backward pass
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        
        epoch_loss += loss.item()
        loop.set_postfix(loss=loss.item())
    
    return epoch_loss / len(loader)


@torch.no_grad()
def validate(model, loader, loss_fn, device):
    """Évalue le modèle sur le set de validation"""
    model.eval()
    epoch_loss = 0.0
    epoch_dice = 0.0
    epoch_iou = 0.0
    
    for images, masks in tqdm(loader, desc="Validation"):
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)
        
        with autocast():
            predictions = model(images)
            loss = loss_fn(predictions, masks)
        
        epoch_loss += loss.item()
        epoch_dice += dice_coefficient(predictions, masks)
        epoch_iou += iou_score(predictions, masks)
    
    num_batches = len(loader)
    return epoch_loss / num_batches, epoch_dice / num_batches, epoch_iou / num_batches


def train_model():
    """Fonction principale d'entraînement"""
    # Seed pour reproductibilité
    torch.manual_seed(42)
    np.random.seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(42)
    
    print("\n" + "="*70)
    print("CONFIGURATION")
    print("="*70)
    config.print_config()
    config.create_dirs()
    
    # ==================== DONNÉES ====================
    print("\n" + "="*70)
    print("CHARGEMENT DES DONNÉES")
    print("="*70)
    
    train_loader, val_loader = get_loaders(
        config.TRAIN_IMG_DIR,
        config.TRAIN_MASK_DIR,
        config.VAL_IMG_DIR,
        config.VAL_MASK_DIR,
        config.BATCH_SIZE,
        config.IMAGE_SIZE,
        num_workers=2,
        pin_memory=True
    )
    
    print(f"Train loader: {len(train_loader)} batches")
    print(f"Val loader: {len(val_loader)} batches")
    
    # ==================== MODÈLE ====================
    print("\n" + "="*70)
    print("CRÉATION DU MODÈLE")
    print("="*70)
    
    model = UNet(in_channels=3, out_channels=1).to(config.DEVICE)
    num_params = sum(p.numel() for p in model.parameters())
    print(f"Paramètres: {num_params:,}")
    
    # ==================== LOSS & OPTIMIZER ====================
    loss_fn = DiceLoss()
    optimizer = optim.Adam(model.parameters(), lr=config.LEARNING_RATE)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='max', factor=0.5, patience=5
    )
    scaler = GradScaler()
    
    # ==================== ENTRAÎNEMENT ====================
    print("\n" + "="*70)
    print("DÉBUT DE L'ENTRAÎNEMENT")
    print("="*70)
    
    best_dice = 0.0
    train_losses = []
    val_losses = []
    val_dices = []
    val_ious = []
    patience_counter = 0
    
    for epoch in range(config.NUM_EPOCHS):
        print(f"\n{'='*70}")
        print(f"ÉPOQUE {epoch + 1}/{config.NUM_EPOCHS}")
        print(f"{'='*70}")
        
        # Entraînement
        train_loss = train_one_epoch(
            model, train_loader, optimizer, loss_fn, config.DEVICE, scaler
        )
        
        # Validation
        val_loss, val_dice, val_iou = validate(
            model, val_loader, loss_fn, config.DEVICE
        )
        
        # Scheduler
        scheduler.step(val_dice)
        
        # Logs
        train_losses.append(train_loss)
        val_losses.append(val_loss)
        val_dices.append(val_dice)
        val_ious.append(val_iou)
        
        print(f"\n📊 Résultats Époque {epoch + 1}:")
        print(f"   Train Loss: {train_loss:.4f}")
        print(f"   Val Loss: {val_loss:.4f}")
        print(f"   Val Dice: {val_dice:.4f}")
        print(f"   Val IoU: {val_iou:.4f}")
        
        # Sauvegarder le meilleur modèle
        if val_dice > best_dice:
            best_dice = val_dice
            patience_counter = 0
            
            checkpoint = {
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'scaler_state_dict': scaler.state_dict(),
                'best_dice': best_dice,
                'train_losses': train_losses,
                'val_losses': val_losses,
                'val_dices': val_dices,
                'val_ious': val_ious
            }
            
            save_path = os.path.join(config.CHECKPOINT_DIR, "best_model.pth")
            save_checkpoint(checkpoint, save_path)
            print(f"✓ Nouveau meilleur modèle! Dice: {best_dice:.4f}")
        else:
            patience_counter += 1
            print(f"   Patience: {patience_counter}/{config.PATIENCE}")
        
        # Early stopping
        if patience_counter >= config.PATIENCE:
            print(f"\n⚠ Early stopping après {epoch + 1} époques")
            print(f"   Meilleur Dice: {best_dice:.4f}")
            break
    
    # ==================== RÉSULTATS FINAUX ====================
    print("\n" + "="*70)
    print("ENTRAÎNEMENT TERMINÉ")
    print("="*70)
    print(f"🏆 Meilleur Dice Score: {best_dice:.4f}")
    print(f"📁 Modèle sauvegardé: checkpoints/best_model.pth")
    
    # ==================== VISUALISATIONS ====================
    print("\n📊 Génération des visualisations...")
    
    # Courbes d'entraînement
    plot_path = os.path.join(config.RESULTS_DIR, "training_curves.png")
    plot_training_history(train_losses, val_losses, val_dices, plot_path)
    print(f"✓ Courbes: {plot_path}")
    
    # Prédictions sur validation
    model.eval()
    with torch.no_grad():
        images, masks = next(iter(val_loader))
        images = images.to(config.DEVICE)
        masks = masks.to(config.DEVICE)
        
        with autocast():
            predictions = model(images)
        
        viz_path = os.path.join(config.RESULTS_DIR, "predictions_val.png")
        visualize_predictions(images, masks, predictions, num_samples=4, save_path=viz_path)
        print(f"✓ Prédictions: {viz_path}")
    
    print("\n" + "="*70)
    print("✅ PROCESSUS TERMINÉ AVEC SUCCÈS!")
    print("="*70)
    
    return best_dice


if __name__ == "__main__":
    best_dice = train_model()
    print(f"\n🏆 Score Dice final: {best_dice:.4f}")

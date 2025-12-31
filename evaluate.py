"""
Script d'évaluation du modèle U-Net sur le test set
Calcule les métriques finales et génère des visualisations
"""

import torch
import numpy as np
from tqdm import tqdm
import os
import sys

# Imports locaux
from models.unet import UNet
from datasets.dataset import get_test_loader
from utils import (
    dice_coefficient,
    iou_score,
    visualize_predictions,
    set_seed
)
import config


def evaluate_model(model, test_loader, device):
    """
    Évalue le modèle sur le test set
    
    Args:
        model: Modèle U-Net entraîné
        test_loader: DataLoader de test
        device: Device (cuda/cpu)
        
    Returns:
        results: Dictionnaire contenant les métriques
    """
    model.eval()
    
    all_dices = []
    all_ious = []
    
    print("\nÉvaluation sur le test set...")
    
    with torch.no_grad():
        for images, masks in tqdm(test_loader, desc="Évaluation"):
            images = images.to(device)
            masks = masks.to(device)
            
            # Prédictions
            predictions = model(images)
            
            # Calculer les métriques pour chaque image du batch
            for i in range(images.size(0)):
                pred = predictions[i:i+1]
                mask = masks[i:i+1]
                
                dice = dice_coefficient(pred, mask)
                iou = iou_score(pred, mask)
                
                all_dices.append(dice)
                all_ious.append(iou)
    
    # Calculer les statistiques
    results = {
        'dice_mean': np.mean(all_dices),
        'dice_std': np.std(all_dices),
        'dice_min': np.min(all_dices),
        'dice_max': np.max(all_dices),
        'iou_mean': np.mean(all_ious),
        'iou_std': np.std(all_ious),
        'iou_min': np.min(all_ious),
        'iou_max': np.max(all_ious),
        'num_samples': len(all_dices)
    }
    
    return results, all_dices, all_ious


def visualize_test_predictions(model, test_loader, device, num_samples=8):
    """
    Génère des visualisations de prédictions sur le test set
    
    Args:
        model: Modèle entraîné
        test_loader: DataLoader de test
        device: Device
        num_samples: Nombre d'exemples à visualiser
    """
    model.eval()
    
    # Prendre un batch
    images, masks = next(iter(test_loader))
    images = images.to(device)
    masks = masks.to(device)
    
    with torch.no_grad():
        predictions = model(images)
    
    # Sauvegarder les visualisations
    viz_path = os.path.join(config.RESULTS_DIR, "predictions_test.png")
    visualize_predictions(
        images, masks, predictions, 
        num_samples=min(num_samples, images.size(0)),
        save_path=viz_path
    )


def print_results(results):
    """
    Affiche les résultats d'évaluation de manière formatée
    
    Args:
        results: Dictionnaire de résultats
    """
    print("\n" + "="*60)
    print("RÉSULTATS DE L'ÉVALUATION SUR LE TEST SET")
    print("="*60)
    print(f"Nombre d'images testées: {results['num_samples']}")
    print()
    print("DICE COEFFICIENT:")
    print(f"  Moyenne: {results['dice_mean']:.4f} ± {results['dice_std']:.4f}")
    print(f"  Min:     {results['dice_min']:.4f}")
    print(f"  Max:     {results['dice_max']:.4f}")
    print()
    print("IoU (JACCARD INDEX):")
    print(f"  Moyenne: {results['iou_mean']:.4f} ± {results['iou_std']:.4f}")
    print(f"  Min:     {results['iou_min']:.4f}")
    print(f"  Max:     {results['iou_max']:.4f}")
    print("="*60)


def save_results(results, filepath):
    """
    Sauvegarde les résultats dans un fichier texte
    
    Args:
        results: Dictionnaire de résultats
        filepath: Chemin du fichier de sortie
    """
    with open(filepath, 'w') as f:
        f.write("="*60 + "\n")
        f.write("RÉSULTATS DE L'ÉVALUATION SUR LE TEST SET\n")
        f.write("="*60 + "\n")
        f.write(f"Nombre d'images testées: {results['num_samples']}\n")
        f.write("\n")
        f.write("DICE COEFFICIENT:\n")
        f.write(f"  Moyenne: {results['dice_mean']:.4f} ± {results['dice_std']:.4f}\n")
        f.write(f"  Min:     {results['dice_min']:.4f}\n")
        f.write(f"  Max:     {results['dice_max']:.4f}\n")
        f.write("\n")
        f.write("IoU (JACCARD INDEX):\n")
        f.write(f"  Moyenne: {results['iou_mean']:.4f} ± {results['iou_std']:.4f}\n")
        f.write(f"  Min:     {results['iou_min']:.4f}\n")
        f.write(f"  Max:     {results['iou_max']:.4f}\n")
        f.write("="*60 + "\n")
    
    print(f"\nRésultats sauvegardés: {filepath}")


def main():
    """
    Fonction principale d'évaluation
    """
    # Afficher la configuration
    print("="*60)
    print("ÉVALUATION DU MODÈLE U-NET")
    print("="*60)
    print(f"Device: {config.DEVICE}")
    print(f"Test images: {config.TEST_IMG_DIR}")
    print(f"Test masks: {config.TEST_MASK_DIR}")
    
    # Fixer le seed
    set_seed(config.SEED)
    
    # ==================== CHARGEMENT DES DONNÉES ====================
    print("\n" + "="*60)
    print("CHARGEMENT DES DONNÉES DE TEST")
    print("="*60)
    
    test_loader = get_test_loader(
        test_img_dir=config.TEST_IMG_DIR,
        test_mask_dir=config.TEST_MASK_DIR,
        batch_size=config.BATCH_SIZE,
        num_workers=config.NUM_WORKERS,
        image_size=config.IMAGE_SIZE
    )
    
    # ==================== CHARGEMENT DU MODÈLE ====================
    print("\n" + "="*60)
    print("CHARGEMENT DU MODÈLE")
    print("="*60)
    
    # Chemin du modèle sauvegardé
    model_path = os.path.join(config.CHECKPOINT_DIR, "best_model.pth")
    
    if not os.path.exists(model_path):
        print(f"❌ Erreur: Le modèle n'existe pas à {model_path}")
        print("Veuillez d'abord entraîner le modèle avec train.py")
        sys.exit(1)
    
    # Créer le modèle
    model = UNet(
        in_channels=config.IN_CHANNELS,
        out_channels=config.OUT_CHANNELS
    ).to(config.DEVICE)
    
    # Charger les poids
    checkpoint = torch.load(model_path, map_location=config.DEVICE)
    model.load_state_dict(checkpoint['model_state_dict'])
    
    print(f"✓ Modèle chargé depuis: {model_path}")
    print(f"  Époque d'entraînement: {checkpoint['epoch']}")
    print(f"  Meilleur Dice (validation): {checkpoint['best_dice']:.4f}")
    
    # ==================== ÉVALUATION ====================
    print("\n" + "="*60)
    print("ÉVALUATION EN COURS")
    print("="*60)
    
    results, all_dices, all_ious = evaluate_model(model, test_loader, config.DEVICE)
    
    # Afficher les résultats
    print_results(results)
    
    # Sauvegarder les résultats
    results_file = os.path.join(config.RESULTS_DIR, "test_results.txt")
    save_results(results, results_file)
    
    # ==================== VISUALISATIONS ====================
    print("\n" + "="*60)
    print("GÉNÉRATION DES VISUALISATIONS")
    print("="*60)
    
    visualize_test_predictions(model, test_loader, config.DEVICE, num_samples=8)
    
    # ==================== ANALYSE DÉTAILLÉE ====================
    print("\n" + "="*60)
    print("ANALYSE DÉTAILLÉE")
    print("="*60)
    
    # Identifier les meilleurs et pires cas
    sorted_indices = np.argsort(all_dices)
    
    print("\nMEILLEURES PRÉDICTIONS (Dice le plus élevé):")
    for i in range(min(5, len(sorted_indices))):
        idx = sorted_indices[-(i+1)]
        print(f"  Image {idx}: Dice = {all_dices[idx]:.4f}, IoU = {all_ious[idx]:.4f}")
    
    print("\nPIRES PRÉDICTIONS (Dice le plus bas):")
    for i in range(min(5, len(sorted_indices))):
        idx = sorted_indices[i]
        print(f"  Image {idx}: Dice = {all_dices[idx]:.4f}, IoU = {all_ious[idx]:.4f}")
    
    # Compter les prédictions de bonne qualité
    good_predictions = sum(1 for d in all_dices if d >= 0.75)
    excellent_predictions = sum(1 for d in all_dices if d >= 0.85)
    
    print(f"\nSTATISTIQUES DE QUALITÉ:")
    print(f"  Prédictions Dice ≥ 0.75: {good_predictions}/{len(all_dices)} ({100*good_predictions/len(all_dices):.1f}%)")
    print(f"  Prédictions Dice ≥ 0.85: {excellent_predictions}/{len(all_dices)} ({100*excellent_predictions/len(all_dices):.1f}%)")
    
    print("\n" + "="*60)
    print("✓ ÉVALUATION TERMINÉE")
    print("="*60)
    print(f"Résultats sauvegardés dans: {config.RESULTS_DIR}/")


if __name__ == "__main__":
    main()

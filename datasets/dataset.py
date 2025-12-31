"""
Dataset et DataLoader pour la segmentation de lésions cutanées
Gère le chargement des images et masques avec augmentations
"""

import os
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
import torchvision.transforms.functional as TF
import random


class SkinLesionDataset(Dataset):
    """
    Dataset personnalisé pour charger les images de peau et leurs masques
    
    Args:
        image_dir: Dossier contenant les images
        mask_dir: Dossier contenant les masques
        transform: Transformations à appliquer (optionnel)
        augment: Si True, applique des augmentations (pour train uniquement)
    """
    def __init__(self, image_dir, mask_dir, image_size=256, augment=False):
        self.image_dir = image_dir
        self.mask_dir = mask_dir
        self.image_size = image_size
        self.augment = augment
        
        # Lister tous les fichiers images
        self.images = sorted([f for f in os.listdir(image_dir) if f.endswith(('.jpg', '.png', '.jpeg'))])
        
        # Normalisation (statistiques ImageNet)
        self.normalize = transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
        
        print(f"Dataset initialisé: {len(self.images)} images trouvées")
    
    def __len__(self):
        return len(self.images)
    
    def __getitem__(self, idx):
        """
        Charge une image et son masque
        
        Returns:
            image: Tensor (3, H, W) normalisé
            mask: Tensor (1, H, W) binaire
        """
        # Charger l'image
        img_name = self.images[idx]
        img_path = os.path.join(self.image_dir, img_name)
        image = Image.open(img_path).convert("RGB")
        
        # Charger le masque correspondant
        # Convention ISIC: les masques ont le même nom avec suffixe "_segmentation"
        mask_name = img_name.replace('.jpg', '_segmentation.png')
        mask_path = os.path.join(self.mask_dir, mask_name)
        
        # Vérifier si le masque existe, sinon essayer sans suffixe
        if not os.path.exists(mask_path):
            mask_name = img_name.replace('.jpg', '.png')
            mask_path = os.path.join(self.mask_dir, mask_name)
        
        mask = Image.open(mask_path).convert("L")  # Niveau de gris
        
        # Appliquer les transformations
        image, mask = self.transform(image, mask)
        
        return image, mask
    
    def transform(self, image, mask):
        """
        Applique les transformations (resize, augmentations, normalisation)
        
        Args:
            image: PIL Image (RGB)
            mask: PIL Image (grayscale)
            
        Returns:
            image: Tensor (3, H, W)
            mask: Tensor (1, H, W)
        """
        # Resize
        resize = transforms.Resize((self.image_size, self.image_size))
        image = resize(image)
        mask = resize(mask)
        
        # Augmentations (uniquement pour train)
        if self.augment:
            # Flip horizontal aléatoire (50% chance)
            if random.random() > 0.5:
                image = TF.hflip(image)
                mask = TF.hflip(mask)
            
            # Flip vertical aléatoire (50% chance)
            if random.random() > 0.5:
                image = TF.vflip(image)
                mask = TF.vflip(mask)
            
            # Rotation aléatoire plus agressive (-45° à +45°)
            if random.random() > 0.3:
                angle = random.uniform(-45, 45)
                image = TF.rotate(image, angle)
                mask = TF.rotate(mask, angle)
            
            # Ajustement de luminosité plus agressif
            if random.random() > 0.3:
                brightness_factor = random.uniform(0.7, 1.3)
                image = TF.adjust_brightness(image, brightness_factor)
            
            # Ajustement de contraste plus agressif
            if random.random() > 0.3:
                contrast_factor = random.uniform(0.7, 1.3)
                image = TF.adjust_contrast(image, contrast_factor)
            
            # Ajustement de saturation (nouveau)
            if random.random() > 0.3:
                saturation_factor = random.uniform(0.7, 1.3)
                image = TF.adjust_saturation(image, saturation_factor)
            
            # Ajustement de teinte (nouveau)
            if random.random() > 0.3:
                hue_factor = random.uniform(-0.1, 0.1)
                image = TF.adjust_hue(image, hue_factor)
            
            # Ajout de bruit gaussien (nouveau)
            if random.random() > 0.5:
                noise = torch.randn_like(TF.to_tensor(image)) * 0.05
                image_tensor = TF.to_tensor(image) + noise
                image = TF.to_pil_image(torch.clamp(image_tensor, 0, 1))
        
        # Convertir en Tensor
        image = TF.to_tensor(image)  # [0, 1], (3, H, W)
        mask = TF.to_tensor(mask)    # [0, 1], (1, H, W)
        
        # Normaliser l'image
        image = self.normalize(image)
        
        # Binariser le masque (seuil à 0.5)
        mask = (mask > 0.5).float()
        
        return image, mask


# ==================== FONCTIONS UTILITAIRES ====================

def get_loaders(
    train_img_dir,
    train_mask_dir,
    val_img_dir,
    val_mask_dir,
    batch_size=8,
    num_workers=4,
    image_size=256,
    pin_memory=True
):
    """
    Crée les DataLoaders pour train et validation
    
    Args:
        train_img_dir: Dossier des images d'entraînement
        train_mask_dir: Dossier des masques d'entraînement
        val_img_dir: Dossier des images de validation
        val_mask_dir: Dossier des masques de validation
        batch_size: Taille du batch
        num_workers: Nombre de workers pour le chargement
        image_size: Taille des images après resize
        pin_memory: Activer pin_memory pour GPU
        
    Returns:
        train_loader: DataLoader d'entraînement
        val_loader: DataLoader de validation
    """
    # Dataset d'entraînement (avec augmentations)
    train_dataset = SkinLesionDataset(
        image_dir=train_img_dir,
        mask_dir=train_mask_dir,
        image_size=image_size,
        augment=True  # Augmentations activées pour train
    )
    
    # Dataset de validation (sans augmentations)
    val_dataset = SkinLesionDataset(
        image_dir=val_img_dir,
        mask_dir=val_mask_dir,
        image_size=image_size,
        augment=False  # Pas d'augmentations pour validation
    )
    
    # DataLoaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,  # Mélanger pour train
        num_workers=num_workers,
        pin_memory=pin_memory
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,  # Ne pas mélanger pour validation
        num_workers=num_workers,
        pin_memory=pin_memory
    )
    
    print(f"Train loader: {len(train_loader)} batches")
    print(f"Val loader: {len(val_loader)} batches")
    
    return train_loader, val_loader


def get_test_loader(
    test_img_dir,
    test_mask_dir,
    batch_size=8,
    num_workers=4,
    image_size=256,
    pin_memory=True
):
    """
    Crée le DataLoader pour le test
    
    Args:
        test_img_dir: Dossier des images de test
        test_mask_dir: Dossier des masques de test
        batch_size: Taille du batch
        num_workers: Nombre de workers
        image_size: Taille des images
        pin_memory: Pin memory pour GPU
        
    Returns:
        test_loader: DataLoader de test
    """
    # Dataset de test (sans augmentations)
    test_dataset = SkinLesionDataset(
        image_dir=test_img_dir,
        mask_dir=test_mask_dir,
        image_size=image_size,
        augment=False  # Pas d'augmentations pour test
    )
    
    # DataLoader
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,  # Ne pas mélanger pour test
        num_workers=num_workers,
        pin_memory=pin_memory
    )
    
    print(f"Test loader: {len(test_loader)} batches")
    
    return test_loader


# ==================== TEST DU DATASET ====================
if __name__ == "__main__":
    """
    Test du dataset pour vérifier que tout fonctionne
    """
    import sys
    sys.path.append('..')
    from config import *
    
    print("Test du Dataset...")
    
    # Créer un dataset
    dataset = SkinLesionDataset(
        image_dir=TRAIN_IMG_DIR,
        mask_dir=TRAIN_MASK_DIR,
        image_size=IMAGE_SIZE,
        augment=True
    )
    
    # Charger un échantillon
    image, mask = dataset[0]
    
    print(f"\nÉchantillon chargé:")
    print(f"Image shape: {image.shape}")
    print(f"Mask shape: {mask.shape}")
    print(f"Image min/max: {image.min():.2f} / {image.max():.2f}")
    print(f"Mask min/max: {mask.min():.2f} / {mask.max():.2f}")
    print(f"Mask unique values: {torch.unique(mask).tolist()}")
    
    # Créer un DataLoader
    loader = DataLoader(dataset, batch_size=4, shuffle=True)
    
    # Charger un batch
    batch_images, batch_masks = next(iter(loader))
    print(f"\nBatch chargé:")
    print(f"Batch images shape: {batch_images.shape}")
    print(f"Batch masks shape: {batch_masks.shape}")
    
    print("\n✓ Test du dataset réussi!")

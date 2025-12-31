"""
Configuration centrale du projet
Tous les hyperparamètres et chemins sont définis ici
"""

import torch
import os

# ==================== CHEMINS DES DONNÉES ====================
DATA_ROOT = "data-isic"

# Dossiers train
TRAIN_IMG_DIR = os.path.join(DATA_ROOT, "train", "ISIC-2017_Training_Data")
TRAIN_MASK_DIR = os.path.join(DATA_ROOT, "train", "ISIC-2017_Training_Part1_GroundTruth")

# Dossiers validation
VAL_IMG_DIR = os.path.join(DATA_ROOT, "validation", "ISIC-2017_Validation_Data")
VAL_MASK_DIR = os.path.join(DATA_ROOT, "validation", "ISIC-2017_Validation_Part1_GroundTruth")

# Dossiers test
TEST_IMG_DIR = os.path.join(DATA_ROOT, "test", "ISIC-2017_Test_v2_Data")
TEST_MASK_DIR = os.path.join(DATA_ROOT, "test", "ISIC-2017_Test_v2_Part1_GroundTruth")

# Dossier pour sauvegarder les modèles
CHECKPOINT_DIR = "checkpoints"
RESULTS_DIR = "results"

# ==================== HYPERPARAMÈTRES ====================
# Taille des images
IMAGE_SIZE = 256

# Entraînement
BATCH_SIZE = 8
LEARNING_RATE = 1e-4
NUM_EPOCHS = 50
NUM_WORKERS = 4

# Modèle U-Net
IN_CHANNELS = 3  # RGB
OUT_CHANNELS = 1  # Masque binaire

# Reproductibilité
SEED = 42

# Device (GPU si disponible)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Early stopping
PATIENCE = 10  # Nombre d'époques sans amélioration avant arrêt

# ==================== NORMALISATION ====================
# Statistiques ImageNet (standard pour images médicales)
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]

# ==================== FONCTIONS UTILITAIRES ====================
def create_dirs():
    """Crée les dossiers nécessaires s'ils n'existent pas"""
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)

def print_config():
    """Affiche la configuration actuelle"""
    print("=" * 60)
    print("CONFIGURATION DU PROJET")
    print("=" * 60)
    print(f"Device: {DEVICE}")
    print(f"Image size: {IMAGE_SIZE}x{IMAGE_SIZE}")
    print(f"Batch size: {BATCH_SIZE}")
    print(f"Learning rate: {LEARNING_RATE}")
    print(f"Epochs: {NUM_EPOCHS}")
    print(f"Train images: {TRAIN_IMG_DIR}")
    print(f"Val images: {VAL_IMG_DIR}")
    print(f"Test images: {TEST_IMG_DIR}")
    print("=" * 60)

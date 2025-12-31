# Segmentation de Lésions Cutanées avec U-Net

![Python](https://img.shields.io/badge/python-3.8+-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red.svg)
![License](https://img.shields.io/badge/license-MIT-green.svg)

## 📋 Description du Projet

Ce projet implémente un système de **segmentation automatique de lésions cutanées** (grains de beauté, mélanomes) à partir d'images dermatologiques en utilisant l'architecture **U-Net**.

L'objectif est de détecter et délimiter précisément les zones de lésions cutanées dans des images médicales, ce qui peut aider au diagnostic précoce du cancer de la peau.

### 🎯 Objectifs

- **Entrée** : Image RGB de peau (256×256)
- **Sortie** : Masque binaire de segmentation (lésion = 1, fond = 0)
- **Modèle** : U-Net classique avec skip connections
- **Performance attendue** : Dice Coefficient ≈ 0.75 - 0.85

---

## 🗂️ Structure du Projet

```
skin_lesion_segmentation/
├── data-isic/                      # Dataset ISIC (à télécharger)
│   ├── train/
│   │   ├── ISIC-2017_Training_Data/
│   │   └── ISIC-2017_Training_Part1_GroundTruth/
│   ├── validation/
│   │   ├── ISIC-2017_Validation_Data/
│   │   └── ISIC-2017_Validation_Part1_GroundTruth/
│   └── test/
│       ├── ISIC-2017_Test_v2_Data/
│       └── ISIC-2017_Test_v2_Part1_GroundTruth/
│
├── models/
│   └── unet.py                     # Architecture U-Net
├── datasets/
│   └── dataset.py                  # DataLoader et augmentations
├── checkpoints/                    # Modèles sauvegardés
├── results/                        # Résultats et visualisations
│
├── config.py                       # Configuration centrale
├── utils.py                        # Métriques et utilitaires
├── train.py                        # Script d'entraînement
├── evaluate.py                     # Script d'évaluation
├── requirements.txt                # Dépendances Python
└── README.md                       # Ce fichier
```

---

## 📊 Dataset ISIC

Ce projet utilise le **ISIC 2017 Challenge Dataset** pour la segmentation de lésions cutanées.

### Composition du Dataset

- **Train** : ~2000 images avec masques
- **Validation** : ~150 images avec masques
- **Test** : ~600 images avec masques

Chaque image RGB est accompagnée d'un masque binaire indiquant la présence de lésion.

### Téléchargement

Téléchargez le dataset depuis [ISIC Archive](https://challenge.isic-archive.com/data/) et placez-le dans le dossier `data-isic/` comme indiqué dans la structure ci-dessus.

---

## 🏗️ Architecture U-Net

Le modèle U-Net est une architecture en forme de "U" composée de :

### Encoder (Contracting Path)
- 4 blocs de downsampling
- Convolutions 3×3 + ReLU + BatchNorm
- MaxPooling 2×2

### Bottleneck
- Couche la plus profonde
- Double convolution

### Decoder (Expanding Path)
- 4 blocs de upsampling
- Transpose convolutions 2×2
- Concaténation avec skip connections
- Double convolution

### Sortie
- Convolution 1×1
- Sigmoid pour probabilités [0, 1]

**Nombre de paramètres** : ~31M paramètres entraînables

---

## 🛠️ Installation

### Prérequis

- Python 3.8 ou supérieur
- GPU NVIDIA avec CUDA (optionnel mais recommandé)
- 8 GB RAM minimum
- 10 GB d'espace disque

### Étapes d'Installation

1. **Cloner le projet**
```bash
git clone <repo-url>
cd Unet-melanoma
```

2. **Créer un environnement virtuel (recommandé)**
```bash
python -m venv venv
source venv/bin/activate  # Linux/Mac
# ou
venv\Scripts\activate  # Windows
```

3. **Installer les dépendances**
```bash
pip install -r requirements.txt
```

4. **Vérifier l'installation de PyTorch**
```bash
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available())"
```

---

## 🚀 Utilisation

### 1️⃣ Entraînement du Modèle

Pour lancer l'entraînement :

```bash
python train.py
```

**Ce que fait le script :**
- Charge les données (train + validation)
- Initialise le modèle U-Net
- Entraîne pendant 50 époques (ou jusqu'à early stopping)
- Sauvegarde le meilleur modèle dans `checkpoints/best_model.pth`
- Génère des courbes d'apprentissage dans `results/`

**Paramètres modifiables** (dans `config.py`) :
- `BATCH_SIZE` : Taille du batch (défaut: 8)
- `LEARNING_RATE` : Taux d'apprentissage (défaut: 1e-4)
- `NUM_EPOCHS` : Nombre d'époques (défaut: 50)
- `IMAGE_SIZE` : Taille des images (défaut: 256)

### 2️⃣ Évaluation du Modèle

Pour évaluer sur le test set :

```bash
python evaluate.py
```

**Ce que fait le script :**
- Charge le meilleur modèle entraîné
- Évalue sur le test set
- Calcule les métriques (Dice, IoU)
- Génère des visualisations dans `results/`
- Sauvegarde les résultats dans `results/test_results.txt`

### 3️⃣ Tester l'Architecture

Pour vérifier que le modèle fonctionne :

```bash
python models/unet.py
```

---

## 📈 Métriques d'Évaluation

### Dice Coefficient (Score Principal)

$$
\text{Dice} = \frac{2 \times |A \cap B|}{|A| + |B|}
$$

- Mesure la similarité entre prédiction et vérité terrain
- Valeurs entre 0 (pire) et 1 (parfait)
- **Objectif** : Dice ≥ 0.75

### IoU (Intersection over Union / Jaccard Index)

$$
\text{IoU} = \frac{|A \cap B|}{|A \cup B|}
$$

- Mesure le recouvrement entre prédiction et vérité terrain
- Plus strict que le Dice
- **Objectif** : IoU ≥ 0.60

---

## 🎨 Augmentations de Données

Les augmentations suivantes sont appliquées **uniquement sur le train set** :

- ✅ Flip horizontal (probabilité 50%)
- ✅ Flip vertical (probabilité 50%)
- ✅ Rotation aléatoire (-30° à +30°)
- ✅ Ajustement de luminosité (0.8 à 1.2)
- ✅ Ajustement de contraste (0.8 à 1.2)

Les augmentations sont synchronisées entre image et masque.

---

## 📊 Résultats Attendus

### Performance Typique

Sur le dataset ISIC 2017 :

| Métrique | Score attendu |
|----------|---------------|
| **Dice Coefficient** | 0.75 - 0.85 |
| **IoU (Jaccard)** | 0.60 - 0.75 |
| **Accuracy** | ~95% |

### Exemple de Visualisation

Le projet génère des visualisations côte à côte :

```
[Image Originale] | [Masque Réel] | [Masque Prédit]
```

---

## ⚙️ Configuration

Tous les hyperparamètres sont centralisés dans `config.py` :

```python
# Taille des images
IMAGE_SIZE = 256

# Entraînement
BATCH_SIZE = 8
LEARNING_RATE = 1e-4
NUM_EPOCHS = 50

# Device
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Early stopping
PATIENCE = 10
```

Pour modifier ces paramètres, éditez directement `config.py`.

---

## 🧪 Loss Function

Le projet utilise **Dice Loss** :

$$
\text{Loss} = 1 - \text{Dice Coefficient}
$$

**Alternative disponible** : `DiceBCELoss` (combinaison de Dice Loss + Binary Cross-Entropy)

Pour utiliser DiceBCELoss, modifiez dans `train.py` :

```python
# Remplacer
loss_fn = DiceLoss()
# Par
loss_fn = DiceBCELoss()
```

---

## 📁 Fichiers Générés

Après entraînement et évaluation :

```
checkpoints/
└── best_model.pth              # Meilleur modèle sauvegardé

results/
├── training_curves.png         # Courbes Loss et Dice
├── predictions_val.png         # Prédictions sur validation
├── predictions_test.png        # Prédictions sur test
└── test_results.txt            # Résultats chiffrés
```

---

## 🐛 Dépannage

### Erreur CUDA Out of Memory

**Solution** : Réduire `BATCH_SIZE` dans `config.py` :

```python
BATCH_SIZE = 4  # ou 2 si nécessaire
```

### Dataset non trouvé

**Solution** : Vérifier que le dossier `data-isic/` existe et contient les sous-dossiers train/val/test avec les images.

### Performances faibles

**Solutions** :
1. Augmenter le nombre d'époques
2. Ajuster le learning rate
3. Vérifier que les augmentations sont activées pour train
4. S'assurer que le GPU est utilisé (`DEVICE = cuda`)

---

## 🔬 Extensions Possibles

Ce projet peut être étendu avec :

- ✨ **Attention U-Net** : Ajouter des mécanismes d'attention
- 🎯 **Focal Loss** : Gérer le déséquilibre de classes
- 📊 **Ensemble de modèles** : Combiner plusieurs U-Nets
- 🌐 **Inférence en temps réel** : API Flask/FastAPI
- 📱 **Application mobile** : Déploiement sur smartphone

---

## 📚 Références

### Paper Original U-Net
> Ronneberger, O., Fischer, P., & Brox, T. (2015). U-Net: Convolutional Networks for Biomedical Image Segmentation. *MICCAI 2015*.  
> [https://arxiv.org/abs/1505.04597](https://arxiv.org/abs/1505.04597)

### Dataset ISIC
> Codella et al. (2017). Skin Lesion Analysis Toward Melanoma Detection.  
> [https://challenge.isic-archive.com/](https://challenge.isic-archive.com/)

---

## 👨‍💻 Auteur

Projet académique de segmentation de lésions cutanées avec U-Net.

---

## 📄 Licence

Ce projet est sous licence MIT. Voir le fichier LICENSE pour plus de détails.

---

## 🙏 Remerciements

- **ISIC Archive** pour le dataset
- **PyTorch** pour le framework
- Communauté open-source pour les contributions

---

## 📞 Contact

Pour toute question ou amélioration, n'hésitez pas à ouvrir une issue sur le repository.

---

**⭐ Si ce projet vous est utile, n'oubliez pas de lui donner une étoile !**

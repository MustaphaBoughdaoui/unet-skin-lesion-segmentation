"""
Architecture U-Net classique pour la segmentation d'images
Paper original: https://arxiv.org/abs/1505.04597
"""

import torch
import torch.nn as nn


class DoubleConv(nn.Module):
    """
    Bloc de double convolution : Conv -> ReLU -> Conv -> ReLU
    Pattern utilisé dans U-Net
    """
    def __init__(self, in_channels, out_channels):
        super(DoubleConv, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
    
    def forward(self, x):
        return self.conv(x)


class UNet(nn.Module):
    """
    U-Net classique avec architecture symétrique
    
    Architecture:
        - Encoder (Contracting path): 4 blocs de downsampling
        - Bottleneck: Couche la plus profonde
        - Decoder (Expanding path): 4 blocs de upsampling
        - Skip connections entre encoder et decoder
    
    Args:
        in_channels: Nombre de canaux d'entrée (3 pour RGB)
        out_channels: Nombre de canaux de sortie (1 pour segmentation binaire)
        features: Liste des features pour chaque niveau (par défaut [64, 128, 256, 512])
    """
    def __init__(self, in_channels=3, out_channels=1, features=[64, 128, 256, 512]):
        super(UNet, self).__init__()
        
        self.encoder = nn.ModuleList()
        self.decoder = nn.ModuleList()
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        
        # ==================== ENCODER (Descente) ====================
        # Construction des blocs d'encodage
        for feature in features:
            self.encoder.append(DoubleConv(in_channels, feature))
            in_channels = feature
        
        # ==================== BOTTLENECK ====================
        # Couche la plus profonde (entre encoder et decoder)
        self.bottleneck = DoubleConv(features[-1], features[-1] * 2)
        
        # ==================== DECODER (Montée) ====================
        # Construction des blocs de décodage (ordre inverse)
        for feature in reversed(features):
            # Upsampling (transpose convolution)
            self.decoder.append(
                nn.ConvTranspose2d(
                    feature * 2,  # Double car on concatène avec skip connection
                    feature,
                    kernel_size=2,
                    stride=2
                )
            )
            # Double convolution après concaténation
            self.decoder.append(DoubleConv(feature * 2, feature))
        
        # ==================== COUCHE FINALE ====================
        # Convolution 1x1 pour obtenir le masque de segmentation
        self.final_conv = nn.Conv2d(features[0], out_channels, kernel_size=1)
        
        # Sigmoid pour obtenir des probabilités entre 0 et 1
        self.sigmoid = nn.Sigmoid()
    
    def forward(self, x):
        """
        Forward pass du U-Net
        
        Args:
            x: Image d'entrée (B, 3, H, W)
            
        Returns:
            out: Masque de segmentation (B, 1, H, W) avec valeurs entre 0 et 1
        """
        # Liste pour stocker les skip connections
        skip_connections = []
        
        # ==================== ENCODER ====================
        # Descente dans l'architecture
        for encode_block in self.encoder:
            x = encode_block(x)
            skip_connections.append(x)  # Sauvegarder pour skip connection
            x = self.pool(x)  # Downsampling
        
        # ==================== BOTTLENECK ====================
        x = self.bottleneck(x)
        
        # Inverser l'ordre des skip connections pour le decoder
        skip_connections = skip_connections[::-1]
        
        # ==================== DECODER ====================
        # Montée dans l'architecture
        for idx in range(0, len(self.decoder), 2):
            # Upsampling
            x = self.decoder[idx](x)
            
            # Récupérer la skip connection correspondante
            skip_connection = skip_connections[idx // 2]
            
            # Si les tailles ne correspondent pas (cas rare), redimensionner
            if x.shape != skip_connection.shape:
                x = nn.functional.interpolate(
                    x, 
                    size=skip_connection.shape[2:],
                    mode='bilinear',
                    align_corners=True
                )
            
            # Concaténer avec skip connection (sur la dimension des canaux)
            x = torch.cat([skip_connection, x], dim=1)
            
            # Double convolution
            x = self.decoder[idx + 1](x)
        
        # ==================== SORTIE ====================
        # Convolution finale 1x1
        out = self.final_conv(x)
        
        # Sigmoid pour obtenir des probabilités
        out = self.sigmoid(out)
        
        return out


# ==================== TEST DU MODÈLE ====================
def test_unet():
    """
    Fonction de test pour vérifier que le modèle fonctionne correctement
    """
    # Créer le modèle
    model = UNet(in_channels=3, out_channels=1)
    
    # Créer une entrée fictive (batch de 2 images 256x256 RGB)
    x = torch.randn(2, 3, 256, 256)
    
    # Forward pass
    with torch.no_grad():
        out = model(x)
    
    # Vérifications
    print("=" * 60)
    print("TEST DU MODÈLE U-NET")
    print("=" * 60)
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {out.shape}")
    print(f"Output min: {out.min().item():.4f}")
    print(f"Output max: {out.max().item():.4f}")
    print(f"Nombre de paramètres: {sum(p.numel() for p in model.parameters()):,}")
    print("=" * 60)
    
    # Vérifier que la sortie a la bonne forme
    assert out.shape == (2, 1, 256, 256), "Erreur de shape en sortie!"
    assert out.min() >= 0 and out.max() <= 1, "Les valeurs doivent être entre 0 et 1!"
    
    print("✓ Test réussi!")
    
    return model


if __name__ == "__main__":
    # Tester le modèle si ce fichier est exécuté directement
    test_unet()
